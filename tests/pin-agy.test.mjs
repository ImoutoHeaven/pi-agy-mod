import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import {
  chmodSync,
  copyFileSync,
  existsSync,
  linkSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..')
const scriptPath = join(repoRoot, 'scripts', 'pin-agy.mjs')

function runPinWithMock(
  args,
  versionOut,
  { smokeError = false, smokeOk = false, failCommitMatch = '', failRollbackMatch = '' } = {},
) {
  const code = `
import childProcess from 'node:child_process';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const origCopy = fs.copyFileSync;
const origExists = fs.existsSync;
const origRename = fs.renameSync;
const calls = [];
fs.copyFileSync = (src, dest) => {
  if (src.endsWith('dbghelp.dll') && !origExists(src)) {
    fs.writeFileSync(dest, 'FAKE_DLL');
    return;
  }
  return origCopy(src, dest);
};
if (${JSON.stringify(failCommitMatch)} || ${JSON.stringify(failRollbackMatch)}) {
  const destRoot = path.resolve(${JSON.stringify(args[args.indexOf('--dest') + 1] ?? '')});
  fs.renameSync = (from, dest) => {
    const base = path.basename(dest);
    if (${JSON.stringify(failCommitMatch)} && !from.includes('.backup') && path.resolve(dest).startsWith(destRoot) && base.includes(${JSON.stringify(failCommitMatch)})) {
      throw new Error('EBUSY: simulated locked target ' + dest);
    }
    if (${JSON.stringify(failRollbackMatch)} && from.includes('.backup') && path.resolve(dest).startsWith(destRoot) && base.includes(${JSON.stringify(failRollbackMatch)})) {
      throw new Error('EPERM: simulated rollback failure ' + dest);
    }
    return origRename(from, dest);
  };
}
childProcess.execFileSync = (cmd, argv) => {
  calls.push([cmd, argv]);
  if (argv[0]?.endsWith('build.mjs')) return '';
  if (argv.includes('--version')) {
    if (path.basename(path.dirname(cmd)).startsWith('.pin-agy-stage-')) {
      const modsDir = path.join(path.dirname(cmd), 'agy-mods');
      if (${JSON.stringify(smokeError)}) {
        fs.writeFileSync(path.join(modsDir, 'doorstop.log'), '[ERROR] staged smoke failed\\n');
      } else if (${JSON.stringify(smokeOk)}) {
        const lines = fs.readdirSync(modsDir)
          .filter((e) => e.endsWith('.json'))
          .map((e) => JSON.parse(fs.readFileSync(path.join(modsDir, e), 'utf8')))
          .filter((m) => m.enabled !== false && typeof m.name === 'string')
          .map((m) => '[OK] ' + m.name + ' ok');
        fs.writeFileSync(path.join(modsDir, 'doorstop.log'), lines.join('\\n') + '\\n');
      }
    }
    return ${JSON.stringify(versionOut)};
  }
  throw new Error('Unexpected execFileSync: ' + cmd);
};
syncBuiltinESMExports();
process.argv = [process.execPath, ${JSON.stringify(scriptPath)}, ...${JSON.stringify(args)}];
try {
  await import(pathToFileURL(${JSON.stringify(scriptPath)}).href);
} finally {
  process.stderr.write('\\nCALLS=' + JSON.stringify(calls) + '\\n');
}
`
  return spawnSync(process.execPath, ['--input-type=module', '--eval', code], {
    encoding: 'utf8',
    timeout: 15_000,
  })
}

test('installed pin-agy under node_modules runs --help offline without TS stripping failure', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-nm-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))

  const pkgDir = join(root, 'node_modules', 'pi-agy-mod')
  mkdirSync(join(pkgDir, 'scripts'), { recursive: true })
  mkdirSync(join(pkgDir, 'src'), { recursive: true })
  writeFileSync(join(pkgDir, 'package.json'), JSON.stringify({ name: 'pi-agy-mod', type: 'module' }))
  copyFileSync(scriptPath, join(pkgDir, 'scripts', 'pin-agy.mjs'))
  copyFileSync(join(repoRoot, 'src', 'agy-version.mjs'), join(pkgDir, 'src', 'agy-version.mjs'))

  const res = spawnSync(process.execPath, [join(pkgDir, 'scripts', 'pin-agy.mjs'), '--help'], {
    encoding: 'utf8',
    timeout: 15_000,
  })
  assert.equal(res.status, 0, res.stderr)
  assert.match(res.stdout, /Usage: node scripts\/pin-agy\.mjs/)
})

test('pin-agy rejects known older source version before build or destination mutation', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-old-'))
  const src = join(root, 'src', 'agy.exe')
  const destDir = join(root, 'dest')
  const destExe = join(destDir, 'agy.exe')
  t.after(() => {
    if (existsSync(destExe)) chmodSync(destExe, 0o644)
    rmSync(root, { recursive: true, force: true })
  })

  mkdirSync(dirname(src), { recursive: true })
  mkdirSync(destDir, { recursive: true })
  writeFileSync(src, 'OLD_CLI')
  writeFileSync(destExe, 'WORKING_1_5_29')
  chmodSync(destExe, 0o444)

  const res = runPinWithMock(['--source', src, '--dest', destDir], '1.5.28\n')
  assert.notEqual(res.status, 0)
  assert.match(res.stderr, /requires >= 1\.5\.29/)
  assert.match(res.stderr, new RegExp(`CALLS=${JSON.stringify([[src, ['--version']]]).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`))
  assert.equal(readFileSync(destExe, 'utf8'), 'WORKING_1_5_29')
  assert.equal(existsSync(join(destDir, 'agy-mods')), false)
})

test('pin-agy rejects explicit or hard-linked self-copy before reading version or mutating file', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-self-'))
  const localDir = join(root, 'local')
  const linkDir = join(root, 'hardlink')
  const src = join(localDir, 'agy.exe')
  t.after(() => rmSync(root, { recursive: true, force: true }))

  mkdirSync(localDir, { recursive: true })
  mkdirSync(linkDir, { recursive: true })
  writeFileSync(src, 'LOCAL_SOURCE')
  linkSync(src, join(linkDir, 'agy.exe'))

  for (const args of [
    ['--source', src, '--dest', localDir],
    ['--source', src, '--dest', linkDir],
  ]) {
    const res = runPinWithMock(args, '1.5.29\n')
    assert.notEqual(res.status, 0)
    assert.match(res.stderr, /Refusing to pin agy\.exe onto itself/)
    assert.match(res.stderr, /CALLS=\[\]/)
    assert.equal(readFileSync(src, 'utf8'), 'LOCAL_SOURCE')
    assert.equal(existsSync(join(localDir, 'agy-mods')), false)
  }
})

test('pin-agy smokes in sibling stage dir so failed smoke preserves prior pin and unrelated dest files', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-stage-'))
  const src = join(root, 'src', 'agy.exe')
  const destDir = join(root, 'dest')
  const destExe = join(destDir, 'agy.exe')
  const destDll = join(destDir, 'dbghelp.dll')
  const destMods = join(destDir, 'agy-mods')
  const priorMod = join(destMods, '01-prior.json')
  const priorLog = join(destMods, 'doorstop.log')
  const unrelated = join(destDir, 'custom-keep.txt')
  t.after(() => {
    if (existsSync(destExe)) chmodSync(destExe, 0o644)
    rmSync(root, { recursive: true, force: true })
  })

  mkdirSync(dirname(src), { recursive: true })
  mkdirSync(destMods, { recursive: true })
  writeFileSync(src, 'NEW_1_5_29')
  writeFileSync(destExe, 'WORKING_1_5_29')
  chmodSync(destExe, 0o444)
  writeFileSync(destDll, 'WORKING_DLL')
  writeFileSync(priorMod, 'PRIOR_MOD')
  writeFileSync(priorLog, 'PRIOR_LOG')
  writeFileSync(unrelated, 'KEEP_ME')

  const res = runPinWithMock(['--source', src, '--dest', destDir], '1.5.29\n', { smokeError: true })
  assert.notEqual(res.status, 0)
  assert.match(res.stderr, /Doorstop reported errors:\r?\n\[ERROR\] staged smoke failed/)
  assert.match(res.stderr, /\.pin-agy-stage-/)
  assert.equal(readFileSync(destExe, 'utf8'), 'WORKING_1_5_29')
  assert.equal((statSync(destExe).mode & 0o222) === 0, true)
  assert.equal(readFileSync(destDll, 'utf8'), 'WORKING_DLL')
  assert.equal(readFileSync(priorMod, 'utf8'), 'PRIOR_MOD')
  assert.equal(readFileSync(priorLog, 'utf8'), 'PRIOR_LOG')
  assert.equal(readFileSync(unrelated, 'utf8'), 'KEEP_ME')
  assert.equal(readdirSync(root).some((e) => e.startsWith('.pin-agy-stage-')), false)
})

test('pin-agy rolls back managed files and modes on post-smoke commit failure and commits cleanly on success', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-commit-'))
  const src = join(root, 'src', 'agy.exe')
  const destDir = join(root, 'dest')
  const destExe = join(destDir, 'agy.exe')
  const destDll = join(destDir, 'dbghelp.dll')
  const destMods = join(destDir, 'agy-mods')
  const priorMod = join(destMods, '01-prior.json')
  const priorLog = join(destMods, 'doorstop.log')
  const unrelated = join(destDir, 'custom-keep.txt')
  t.after(() => {
    if (existsSync(destExe)) chmodSync(destExe, 0o644)
    rmSync(root, { recursive: true, force: true })
  })

  mkdirSync(dirname(src), { recursive: true })
  mkdirSync(destMods, { recursive: true })
  writeFileSync(src, 'NEW_1_5_29')
  writeFileSync(destExe, 'WORKING_1_5_29')
  chmodSync(destExe, 0o444)
  writeFileSync(destDll, 'WORKING_DLL')
  writeFileSync(priorMod, 'PRIOR_MOD')
  writeFileSync(priorLog, 'PRIOR_LOG')
  writeFileSync(unrelated, 'KEEP_ME')

  // Failing commit mid-way (after agy.exe replaced, failing on dbghelp.dll) rolls back completely.
  const failed = runPinWithMock(['--source', src, '--dest', destDir], '1.5.29\n', {
    smokeOk: true,
    failCommitMatch: 'dbghelp.dll',
  })
  assert.notEqual(failed.status, 0)
  assert.match(failed.stderr, /EBUSY: simulated locked target/)
  assert.equal(readFileSync(destExe, 'utf8'), 'WORKING_1_5_29')
  assert.equal((statSync(destExe).mode & 0o222) === 0, true)
  assert.equal(readFileSync(destDll, 'utf8'), 'WORKING_DLL')
  assert.deepEqual(readdirSync(destMods).sort(), ['01-prior.json', 'doorstop.log'])
  assert.equal(readFileSync(priorMod, 'utf8'), 'PRIOR_MOD')
  assert.equal(readFileSync(priorLog, 'utf8'), 'PRIOR_LOG')
  assert.equal(readFileSync(unrelated, 'utf8'), 'KEEP_ME')
  assert.equal(readdirSync(root).some((e) => e.startsWith('.pin-agy-stage-')), false)

  // Clean commit replaces binary/dll/mods, removes stale prior json file, preserves stale *.json dir and unrelated file.
  const staleJsonDir = join(destMods, 'stale-dir.json')
  mkdirSync(staleJsonDir, { recursive: true })
  writeFileSync(join(staleJsonDir, 'keep.txt'), 'DIR_KEEP')
  const ok = runPinWithMock(['--source', src, '--dest', destDir], '1.5.29\n', { smokeOk: true })
  assert.equal(ok.status, 0, ok.stderr)
  assert.equal(readFileSync(destExe, 'utf8'), 'NEW_1_5_29')
  assert.equal((statSync(destExe).mode & 0o222) === 0, true)
  assert.equal(existsSync(destDll), true)
  assert.equal(existsSync(priorMod), false)
  assert.equal(readFileSync(join(staleJsonDir, 'keep.txt'), 'utf8'), 'DIR_KEEP')
  assert.equal(readFileSync(unrelated, 'utf8'), 'KEEP_ME')
  assert.equal(readdirSync(root).some((e) => e.startsWith('.pin-agy-stage-')), false)
})

test('pin-agy refuses non-regular managed target and preserves remaining backups if rollback fails', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-nonreg-'))
  const src = join(root, 'src', 'agy.exe')
  const dirDest = join(root, 'dir-dest')
  const exeAsDir = join(dirDest, 'agy.exe')
  const rbDest = join(root, 'rb-dest')
  const rbExe = join(rbDest, 'agy.exe')
  const rbDll = join(rbDest, 'dbghelp.dll')
  t.after(() => {
    if (existsSync(rbExe)) chmodSync(rbExe, 0o644)
    for (const s of readdirSync(root).filter((e) => e.startsWith('.pin-agy-stage-'))) {
      const sa = join(root, s, 'agy.exe')
      if (existsSync(sa)) chmodSync(sa, 0o644)
    }
    rmSync(root, { recursive: true, force: true })
  })

  mkdirSync(dirname(src), { recursive: true })
  mkdirSync(exeAsDir, { recursive: true })
  writeFileSync(src, 'NEW_1_5_29')
  writeFileSync(join(exeAsDir, 'inside.txt'), 'KEEP_DIR')

  const nonReg = runPinWithMock(['--source', src, '--dest', dirDest], '1.5.29\n', { smokeOk: true })
  assert.notEqual(nonReg.status, 0)
  assert.match(nonReg.stderr, /Refusing to overwrite non-regular target/)
  assert.equal(readFileSync(join(exeAsDir, 'inside.txt'), 'utf8'), 'KEEP_DIR')
  assert.equal(readdirSync(root).some((e) => e.startsWith('.pin-agy-stage-')), false)

  mkdirSync(join(rbDest, 'agy-mods'), { recursive: true })
  writeFileSync(rbExe, 'WORKING_1_5_29')
  chmodSync(rbExe, 0o444)
  writeFileSync(rbDll, 'WORKING_DLL')

  const partialRb = runPinWithMock(['--source', src, '--dest', rbDest], '1.5.29\n', {
    smokeOk: true,
    failCommitMatch: 'dbghelp.dll',
    failRollbackMatch: 'dbghelp.dll',
  })
  assert.notEqual(partialRb.status, 0)
  assert.match(partialRb.stderr, /backups preserved in .*\.pin-agy-stage-.*\.backup/)
  assert.match(partialRb.stderr, /dbghelp\.dll \(backup preserved at /)
  assert.equal(readFileSync(rbExe, 'utf8'), 'WORKING_1_5_29')
  assert.equal((statSync(rbExe).mode & 0o222) === 0, true)
  const stageDirs = readdirSync(root).filter((e) => e.startsWith('.pin-agy-stage-'))
  assert.equal(stageDirs.length, 1)
  assert.equal(readFileSync(join(root, stageDirs[0], '.backup', 'dbghelp.dll'), 'utf8'), 'WORKING_DLL')
})

test('pin-agy rejects malformed argv and unknown flags before touching filesystem', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-argv-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))

  const defaultVendorAgy = join(repoRoot, 'vendor', 'agy')
  const vendorAgyExistedBefore = existsSync(defaultVendorAgy)
  const untouchedTarget = join(root, 'target')

  const cases = [
    { args: ['--dest'], pattern: /Missing value for --dest/ },
    { args: ['--dest', ''], pattern: /Missing value for --dest/ },
    { args: ['--dest', '--source', 'x'], pattern: /Missing value for --dest/ },
    { args: ['--source'], pattern: /Missing value for --source/ },
    { args: ['--source', ''], pattern: /Missing value for --source/ },
    { args: ['--source', '--dest', untouchedTarget], pattern: /Missing value for --source/ },
    { args: ['--bogus'], pattern: /Unknown argument: --bogus/ },
    { args: ['positional-arg'], pattern: /Unknown argument: positional-arg/ },
  ]

  for (const { args, pattern } of cases) {
    const res = runPinWithMock(args, '1.5.29\n')
    assert.notEqual(res.status, 0)
    assert.match(res.stderr, pattern)
    assert.match(res.stderr, /CALLS=\[\]/)
  }

  assert.equal(existsSync(untouchedTarget), false)
  assert.equal(existsSync(defaultVendorAgy), vendorAgyExistedBefore)
  assert.deepEqual(readdirSync(root), [])
})

test('pin-agy refuses redirected destDir symlink or junction before touching external files', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-link-dest-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))

  const externalDir = join(root, 'external')
  const externalUnrelated = join(externalDir, 'unrelated.json')
  const externalExe = join(externalDir, 'agy.exe')
  const destDir = join(root, 'linked-dest')
  const src = join(root, 'agy.exe')

  mkdirSync(externalDir, { recursive: true })
  writeFileSync(externalUnrelated, 'KEEP_EXTERNAL_JSON')
  writeFileSync(externalExe, 'EXTERNAL_EXE')
  writeFileSync(src, 'TEMP_FAKE_AGY')
  symlinkSync(externalDir, destDir, process.platform === 'win32' ? 'junction' : 'dir')

  for (const sourceArg of [src, externalExe]) {
    assert.throws(
      () =>
        execFileSync(process.execPath, [scriptPath, '--source', sourceArg, '--dest', destDir], {
          encoding: 'utf8',
          stdio: 'pipe',
          timeout: 15_000,
        }),
      (err) => {
        assert.notEqual(err.status, 0)
        assert.match(String(err.stderr), /Refusing to use symlink or non-directory destination directory/)
        return true
      },
    )
  }

  assert.equal(readFileSync(externalUnrelated, 'utf8'), 'KEEP_EXTERNAL_JSON')
  assert.deepEqual(readdirSync(externalDir).sort(), ['agy.exe', 'unrelated.json'])
  assert.equal(readdirSync(root).some((e) => e.startsWith('.pin-agy-stage-')), false)
})

test('pin-agy refuses redirected destDir/agy-mods symlink or junction before touching external files', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-pin-link-mods-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))

  const externalMods = join(root, 'external-mods')
  const externalUnrelated = join(externalMods, 'unrelated.json')
  const destDir = join(root, 'dest')
  const modsLink = join(destDir, 'agy-mods')
  const src = join(root, 'agy.exe')

  mkdirSync(externalMods, { recursive: true })
  mkdirSync(destDir, { recursive: true })
  writeFileSync(externalUnrelated, 'KEEP_MODS_EXTERNAL_JSON')
  writeFileSync(src, 'TEMP_FAKE_AGY')
  symlinkSync(externalMods, modsLink, process.platform === 'win32' ? 'junction' : 'dir')

  assert.throws(
    () =>
      execFileSync(process.execPath, [scriptPath, '--source', src, '--dest', destDir], {
        encoding: 'utf8',
        stdio: 'pipe',
        timeout: 15_000,
      }),
    (err) => {
      assert.notEqual(err.status, 0)
      assert.match(String(err.stderr), /Refusing to use symlink or non-directory destination mods directory/)
      return true
    },
  )

  assert.equal(readFileSync(externalUnrelated, 'utf8'), 'KEEP_MODS_EXTERNAL_JSON')
  assert.deepEqual(readdirSync(externalMods), ['unrelated.json'])
  assert.equal(readdirSync(root).some((e) => e.startsWith('.pin-agy-stage-')), false)
})
