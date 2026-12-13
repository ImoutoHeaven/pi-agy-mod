#!/usr/bin/env node
import { execFileSync } from 'node:child_process'
import {
  chmodSync,
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmdirSync,
  rmSync,
  statSync,
} from 'node:fs'
import { homedir } from 'node:os'
import { dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { unsupportedAgyVersionMessage } from '../src/agy-version.mjs'

function assertSupportedAgyVersion(version, binary) {
  const message = unsupportedAgyVersionMessage(version, binary)
  if (message !== undefined) throw new Error(message)
}

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '..')

const USAGE = 'Usage: node scripts/pin-agy.mjs [--source <agy.exe>] [--dest <dir>]'

function parseArgs(argv) {
  const opts = { source: '', dest: '' }
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '--source') {
      if (i + 1 >= argv.length || argv[i + 1].length === 0 || argv[i + 1].startsWith('-')) {
        throw new Error(`Missing value for --source\n${USAGE}`)
      }
      opts.source = argv[++i]
    } else if (arg === '--dest') {
      if (i + 1 >= argv.length || argv[i + 1].length === 0 || argv[i + 1].startsWith('-')) {
        throw new Error(`Missing value for --dest\n${USAGE}`)
      }
      opts.dest = argv[++i]
    } else if (arg === '--help' || arg === '-h') {
      console.log(USAGE)
      process.exit(0)
    } else {
      throw new Error(`Unknown argument: ${arg}\n${USAGE}`)
    }
  }
  return opts
}

function assertRealDirOrMissing(targetPath, label) {
  const st = lstatSync(targetPath, { throwIfNoEntry: false })
  if (st === undefined) return
  if (st.isSymbolicLink() || !st.isDirectory()) {
    throw new Error(`Refusing to use symlink or non-directory ${label}: ${targetPath}`)
  }
}

function assertRealDir(targetPath, label) {
  const st = lstatSync(targetPath, { throwIfNoEntry: false })
  if (st === undefined || st.isSymbolicLink() || !st.isDirectory()) {
    throw new Error(`Refusing to use symlink or non-directory ${label}: ${targetPath}`)
  }
}

function isPathInside(parent, child) {
  const rel = relative(parent, child)
  return rel !== '' && !isAbsolute(rel) && rel.split(/[\\/]/)[0] !== '..'
}

function assertOwnedDestDirs(destDir, modsDestDir) {
  if (isPathInside(repoRoot, destDir)) {
    const rel = relative(repoRoot, dirname(destDir))
    if (rel && rel !== '.') {
      let cur = repoRoot
      for (const part of rel.split(/[\\/]/)) {
        cur = join(cur, part)
        assertRealDirOrMissing(cur, 'destination parent directory')
      }
    }
  }
  assertRealDirOrMissing(destDir, 'destination directory')
  assertRealDirOrMissing(modsDestDir, 'destination mods directory')
}

function findSourceAgy(explicit) {
  if (explicit) {
    const abs = resolve(explicit)
    if (!existsSync(abs)) throw new Error(`Source agy.exe not found: ${abs}`)
    return abs
  }
  const localAppData = process.env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local')
  const candidates = [
    join(localAppData, 'agy', 'bin', 'agy.exe'),
    join(homedir(), '.local', 'bin', 'agy.exe'),
  ]
  for (const c of candidates) {
    if (existsSync(c)) return c
  }
  throw new Error('Could not find agy.exe; pass --source <path-to-agy.exe>')
}

function readAgyVersion(binary) {
  const out = execFileSync(binary, ['--version'], {
    encoding: 'utf8',
    timeout: 30_000,
  }).trim()
  const firstLine = out.split(/\r?\n/)[0]?.trim() || ''
  if (!firstLine) throw new Error(`Empty --version output from ${binary}`)
  return firstLine
}

function assertNotSameFile(sourceAgy, agyDest) {
  if (!existsSync(agyDest)) return
  const srcReal = realpathSync(sourceAgy)
  const destReal = realpathSync(agyDest)
  const sameReal =
    process.platform === 'win32'
      ? srcReal.toLowerCase() === destReal.toLowerCase()
      : srcReal === destReal
  const srcStat = statSync(srcReal, { bigint: true })
  const destStat = statSync(destReal, { bigint: true })
  const sameInode =
    srcStat.ino !== 0n &&
    destStat.ino !== 0n &&
    srcStat.dev === destStat.dev &&
    srcStat.ino === destStat.ino
  if (sameReal || sameInode) {
    throw new Error(`Refusing to pin agy.exe onto itself: ${sourceAgy} -> ${agyDest}`)
  }
}

function isDoorstopStale(dllPath) {
  if (!existsSync(dllPath)) return true
  const dllMtime = statSync(dllPath).mtimeMs
  for (const dir of [
    join(repoRoot, 'agy-doorstop', 'src'),
    join(repoRoot, 'agy-doorstop', 'scripts'),
  ]) {
    for (const entry of readdirSync(dir)) {
      if (statSync(join(dir, entry)).mtimeMs > dllMtime) return true
    }
  }
  return false
}

function main() {
  const opts = parseArgs(process.argv.slice(2))
  const destDir = opts.dest
    ? resolve(opts.dest)
    : join(repoRoot, 'vendor', 'agy')
  const modsDestDir = join(destDir, 'agy-mods')
  const agyDest = join(destDir, 'agy.exe')

  assertOwnedDestDirs(destDir, modsDestDir)

  const sourceAgy = findSourceAgy(opts.source)
  assertNotSameFile(sourceAgy, agyDest)
  assertSupportedAgyVersion(readAgyVersion(sourceAgy), sourceAgy)

  const dllSrc = join(repoRoot, 'agy-doorstop', 'dist', 'dbghelp.dll')
  if (isDoorstopStale(dllSrc)) {
    execFileSync(process.execPath, [join(repoRoot, 'agy-doorstop', 'scripts', 'build.mjs')], {
      stdio: 'inherit',
    })
  }

  const modsSrcDir = join(repoRoot, 'agy-mods')

  assertOwnedDestDirs(destDir, modsDestDir)
  mkdirSync(dirname(destDir), { recursive: true })
  assertOwnedDestDirs(destDir, modsDestDir)
  const stageDir = mkdtempSync(join(dirname(destDir), '.pin-agy-stage-'))
  const stageAgy = join(stageDir, 'agy.exe')
  const stageDll = join(stageDir, 'dbghelp.dll')
  const stageModsDir = join(stageDir, 'agy-mods')
  const enabledModNames = []
  const sourceModFiles = new Set()
  let pinnedVersion = ''
  let logText = ''
  let preserveStageOnRollbackFailure = false

  try {
    mkdirSync(stageModsDir, { recursive: true })
    copyFileSync(sourceAgy, stageAgy)
    copyFileSync(dllSrc, stageDll)

    for (const entry of readdirSync(modsSrcDir).sort()) {
      if (!entry.endsWith('.json')) continue
      sourceModFiles.add(entry)
      const src = join(modsSrcDir, entry)
      copyFileSync(src, join(stageModsDir, entry))
      const parsed = JSON.parse(readFileSync(src, 'utf8'))
      if (parsed.enabled !== false && typeof parsed.name === 'string') {
        enabledModNames.push(parsed.name)
      }
    }

    // Smoke in a private sibling staging dir before touching deployed files.
    chmodSync(stageAgy, 0o444)

    const stageLogPath = join(stageModsDir, 'doorstop.log')
    pinnedVersion = execFileSync(stageAgy, ['--version'], {
      encoding: 'utf8',
      timeout: 30_000,
      env: { ...process.env, AGY_DOORSTOP_LOG: '1', AGY_DOORSTOP_DISABLE: '0' },
    }).trim()

    if (!pinnedVersion) {
      throw new Error('Pinned agy.exe --version returned empty output')
    }
    assertSupportedAgyVersion(pinnedVersion, stageAgy)
    if (!existsSync(stageLogPath)) {
      throw new Error(`Doorstop log was not created at ${stageLogPath}`)
    }

    logText = readFileSync(stageLogPath, 'utf8')
    const errorLines = logText
      .split(/\r?\n/)
      .filter((line) => line.includes('[ERROR]'))
    if (errorLines.length > 0) {
      throw new Error(`Doorstop reported errors:\n${errorLines.join('\n')}`)
    }

    for (const name of enabledModNames) {
      if (!logText.includes(`[OK] ${name} `)) {
        throw new Error(`Expected [OK] for mod "${name}" in ${stageLogPath}, got:\n${logText}`)
      }
    }

    assertOwnedDestDirs(destDir, modsDestDir)
    const createdDestDir = lstatSync(destDir, { throwIfNoEntry: false }) === undefined
    const createdModsDir = lstatSync(modsDestDir, { throwIfNoEntry: false }) === undefined
    mkdirSync(modsDestDir, { recursive: true })
    assertOwnedDestDirs(destDir, modsDestDir)
    assertRealDir(destDir, 'destination directory')
    assertRealDir(modsDestDir, 'destination mods directory')

    const backupDir = join(stageDir, '.backup')
    const backups = []
    const installed = []

    const backupTarget = (target, backup) => {
      const st = lstatSync(target, { throwIfNoEntry: false })
      if (st === undefined) return
      if (!st.isFile()) {
        throw new Error(`Refusing to overwrite non-regular target: ${target}`)
      }
      const mode = st.mode & 0o777
      if ((mode & 0o200) === 0) chmodSync(target, 0o644)
      try {
        mkdirSync(dirname(backup), { recursive: true })
        renameSync(target, backup)
      } catch (err) {
        if ((mode & 0o200) === 0) chmodSync(target, mode)
        throw err
      }
      backups.push({ target, backup, mode })
    }

    const commitFile = (src, target, backup, finalMode) => {
      backupTarget(target, backup)
      renameSync(src, target)
      installed.push(target)
      if (finalMode !== undefined) chmodSync(target, finalMode)
    }

    try {
      assertRealDir(destDir, 'destination directory')
      assertRealDir(modsDestDir, 'destination mods directory')
      commitFile(stageAgy, agyDest, join(backupDir, 'agy.exe'), 0o444)
      commitFile(stageDll, join(destDir, 'dbghelp.dll'), join(backupDir, 'dbghelp.dll'))
      for (const entry of readdirSync(stageModsDir)) {
        commitFile(
          join(stageModsDir, entry),
          join(modsDestDir, entry),
          join(backupDir, 'agy-mods', entry),
        )
      }
      assertRealDir(destDir, 'destination directory')
      assertRealDir(modsDestDir, 'destination mods directory')
      for (const entry of readdirSync(modsDestDir)) {
        if (entry.endsWith('.json') && !sourceModFiles.has(entry)) {
          const stalePath = join(modsDestDir, entry)
          const st = lstatSync(stalePath, { throwIfNoEntry: false })
          if (st !== undefined && !st.isSymbolicLink() && st.isFile()) {
            backupTarget(stalePath, join(backupDir, 'agy-mods', entry))
          }
        }
      }
    } catch (installErr) {
      const rollbackErrors = []
      const failedTargets = new Set()
      for (const target of installed.reverse()) {
        try {
          const st = lstatSync(target, { throwIfNoEntry: false })
          if (st?.isFile()) {
            if ((st.mode & 0o200) === 0) chmodSync(target, 0o644)
            rmSync(target, { force: true })
          }
        } catch (err) {
          failedTargets.add(target)
          rollbackErrors.push(`${target}: ${err instanceof Error ? err.message : String(err)}`)
        }
      }
      for (const { target, backup, mode } of backups.reverse()) {
        if (failedTargets.has(target)) continue
        try {
          renameSync(backup, target)
          chmodSync(target, mode)
        } catch (err) {
          rollbackErrors.push(
            `${target} (backup preserved at ${backup}): ${err instanceof Error ? err.message : String(err)}`,
          )
        }
      }
      if (rollbackErrors.length === 0) {
        if (
          createdModsDir &&
          lstatSync(modsDestDir, { throwIfNoEntry: false })?.isDirectory() &&
          readdirSync(modsDestDir).length === 0
        ) {
          rmdirSync(modsDestDir)
        }
        if (
          createdDestDir &&
          lstatSync(destDir, { throwIfNoEntry: false })?.isDirectory() &&
          readdirSync(destDir).length === 0
        ) {
          rmdirSync(destDir)
        }
        throw installErr
      }
      preserveStageOnRollbackFailure = true
      throw new Error(
        `Install failed (${installErr instanceof Error ? installErr.message : String(installErr)}) and rollback was incomplete; backups preserved in ${backupDir}:\n${rollbackErrors.join('\n')}`,
        { cause: installErr },
      )
    }
  } finally {
    if (!preserveStageOnRollbackFailure) {
      const st = lstatSync(stageAgy, { throwIfNoEntry: false })
      if (st?.isFile() && (st.mode & 0o200) === 0) {
        chmodSync(stageAgy, 0o644)
      }
      rmSync(stageDir, { recursive: true, force: true })
    }
  }

  console.log(`[pin-agy] Pinned agy ${pinnedVersion} -> ${agyDest}`)
  console.log(`[pin-agy] Verified ${enabledModNames.length} mods: ${enabledModNames.join(', ')}`)
  console.log(logText.trim())
}

main()
