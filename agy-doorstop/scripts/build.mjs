#!/usr/bin/env node
import { execFileSync } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const root = resolve(__dirname, '..')
const srcDir = join(root, 'src')
const distDir = join(root, 'dist')
const defPath = join(distDir, 'dbghelp_fwd.def')
const outDll = join(distDir, 'dbghelp.dll')

mkdirSync(distDir, { recursive: true })

if (process.argv.includes('--test')) {
  const testExe = join(distDir, 'test_doorstop.exe')
  execFileSync(
    'x86_64-w64-mingw32-gcc',
    [
      '-std=c11',
      '-O2',
      '-Wall',
      '-Wextra',
      '-Werror',
      '-I',
      srcDir,
      join(root, 'tests', 'test_doorstop.c'),
      join(srcDir, 'pclntab.c'),
      join(srcDir, 'mod_loader.c'),
      '-o',
      testExe,
    ],
    { stdio: 'inherit' },
  )
  execFileSync(testExe, [], { stdio: 'inherit' })
  process.exit(0)
}

function resolvePython() {
  const candidates = process.platform === 'win32' ? ['python', 'python3'] : ['python3', 'python']
  for (const cmd of candidates) {
    try {
      execFileSync(cmd, ['--version'], { stdio: 'ignore' })
      return cmd
    } catch {
      // Try next candidate.
    }
  }
  throw new Error('Could not find Python 3 (tried python3, python)')
}

console.log('[build:doorstop] Generating export forwarders...')
execFileSync(resolvePython(), [join(__dirname, 'gen_def.py'), defPath], {
  stdio: 'inherit',
})

console.log('[build:doorstop] Compiling dbghelp.dll...')
execFileSync(
  'x86_64-w64-mingw32-gcc',
  [
    '-std=c11',
    '-shared',
    '-O2',
    '-Wall',
    '-Wextra',
    '-Werror',
    '-I',
    srcDir,
    join(srcDir, 'dllmain.c'),
    join(srcDir, 'pclntab.c'),
    join(srcDir, 'mod_loader.c'),
    defPath,
    '-o',
    outDll,
    '-Wl,--enable-stdcall-fixup',
  ],
  { stdio: 'inherit' },
)

console.log(`[build:doorstop] Built ${outDll}`)
