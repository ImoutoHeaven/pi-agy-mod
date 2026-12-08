#!/usr/bin/env node
import { execFileSync } from 'node:child_process'
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
} from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '..')

function parseArgs(argv) {
  const opts = { source: '', dest: '' }
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '--source' && argv[i + 1]) opts.source = argv[++i]
    else if (arg === '--dest' && argv[i + 1]) opts.dest = argv[++i]
    else if (arg === '--help' || arg === '-h') {
      console.log('Usage: node scripts/pin-agy.mjs [--source <agy.exe>] [--dest <dir>]')
      process.exit(0)
    }
  }
  return opts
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
  const sourceAgy = findSourceAgy(opts.source)
  readAgyVersion(sourceAgy)

  const dllSrc = join(repoRoot, 'agy-doorstop', 'dist', 'dbghelp.dll')
  if (isDoorstopStale(dllSrc)) {
    execFileSync(process.execPath, [join(repoRoot, 'agy-doorstop', 'scripts', 'build.mjs')], {
      stdio: 'inherit',
    })
  }

  const destDir = opts.dest
    ? resolve(opts.dest)
    : join(repoRoot, 'vendor', 'agy')
  const modsSrcDir = join(repoRoot, 'agy-mods')
  const modsDestDir = join(destDir, 'agy-mods')

  mkdirSync(modsDestDir, { recursive: true })

  const agyDest = join(destDir, 'agy.exe')
  if (existsSync(agyDest)) {
    chmodSync(agyDest, 0o644)
  }
  copyFileSync(sourceAgy, agyDest)
  copyFileSync(dllSrc, join(destDir, 'dbghelp.dll'))

  const enabledModNames = []
  const sourceModFiles = new Set()
  for (const entry of readdirSync(modsSrcDir).sort()) {
    if (!entry.endsWith('.json')) continue
    sourceModFiles.add(entry)
    const src = join(modsSrcDir, entry)
    copyFileSync(src, join(modsDestDir, entry))
    const parsed = JSON.parse(readFileSync(src, 'utf8'))
    if (parsed.enabled !== false && typeof parsed.name === 'string') {
      enabledModNames.push(parsed.name)
    }
  }
  for (const entry of readdirSync(modsDestDir)) {
    if (entry.endsWith('.json') && !sourceModFiles.has(entry)) {
      rmSync(join(modsDestDir, entry), { force: true })
    }
  }

  // Mark pinned agy.exe read-only as defense-in-depth against self-update overwrites.
  chmodSync(agyDest, 0o444)

  const logPath = join(modsDestDir, 'doorstop.log')
  rmSync(logPath, { force: true })

  const pinnedVersion = execFileSync(agyDest, ['--version'], {
    encoding: 'utf8',
    timeout: 30_000,
    env: { ...process.env, AGY_DOORSTOP_LOG: '1', AGY_DOORSTOP_DISABLE: '0' },
  }).trim()

  if (!pinnedVersion) {
    throw new Error('Pinned agy.exe --version returned empty output')
  }
  if (!existsSync(logPath)) {
    throw new Error(`Doorstop log was not created at ${logPath}`)
  }

  const logText = readFileSync(logPath, 'utf8')
  const errorLines = logText
    .split(/\r?\n/)
    .filter((line) => line.includes('[ERROR]'))
  if (errorLines.length > 0) {
    throw new Error(`Doorstop reported errors:\n${errorLines.join('\n')}`)
  }

  for (const name of enabledModNames) {
    if (!logText.includes(`[OK] ${name} `)) {
      throw new Error(`Expected [OK] for mod "${name}" in ${logPath}, got:\n${logText}`)
    }
  }

  console.log(`[pin-agy] Pinned agy ${pinnedVersion} -> ${agyDest}`)
  console.log(`[pin-agy] Verified ${enabledModNames.length} mods: ${enabledModNames.join(', ')}`)
  console.log(logText.trim())
}

main()
