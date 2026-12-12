import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const cleanupStacks = new WeakMap()

export function addCleanup(t, fn) {
  let stack = cleanupStacks.get(t)
  if (!stack) {
    stack = []
    cleanupStacks.set(t, stack)
    t.after(async () => {
      let firstError
      while (stack.length > 0) {
        const next = stack.pop()
        try {
          await next()
        } catch (err) {
          if (firstError === undefined) firstError = err
        }
      }
      if (firstError !== undefined) throw firstError
    })
  }
  stack.push(fn)
  return fn
}

export function makeTempDir(t, prefix = 'pi-agy-test-') {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  addCleanup(t, () =>
    rmSync(dir, { recursive: true, force: true, maxRetries: 15, retryDelay: 100 }),
  )
  return dir
}

export function restoreEnv(key, value) {
  delete process.env[key]
  if (value !== undefined) process.env[key] = value
}

export function isolateEnv(t, overrides) {
  const previous = new Map()
  for (const [key, value] of Object.entries(overrides)) {
    previous.set(key, process.env[key])
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
  addCleanup(t, () => {
    for (const [key, value] of previous) restoreEnv(key, value)
  })
}
