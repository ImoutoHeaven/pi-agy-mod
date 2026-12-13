/**
 * Small async primitives shared by the adapter: deferred values, an
 * unbounded event queue with abortable waits, and a keyed mutex.
 * @module pi-agy-acp/util
 */

import { createHash, randomBytes } from 'node:crypto'
import {
  chmodSync,
  closeSync,
  constants as fsConstants,
  fstatSync,
  lstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
  type BigIntStats,
  type Stats,
} from 'node:fs'
import { basename, dirname, isAbsolute, join, relative } from 'node:path'

export function isValidSessionId(sessionId: string): boolean {
  return (
    typeof sessionId === 'string' &&
    sessionId.length > 0 &&
    !/[^A-Za-z0-9._-]/.test(sessionId) &&
    sessionId !== '.' &&
    !sessionId.includes('..')
  )
}

export function isCaseInsensitiveSessionPlatform(
  platform: NodeJS.Platform = process.platform,
): boolean {
  return platform === 'win32' || platform === 'darwin'
}

export function sessionNameKey(
  id: string,
  platform: NodeJS.Platform = process.platform,
): string {
  return isCaseInsensitiveSessionPlatform(platform) ? id.toLowerCase() : id
}

export function sameSessionName(
  a: string,
  b: string,
  platform: NodeJS.Platform = process.platform,
): boolean {
  return sessionNameKey(a, platform) === sessionNameKey(b, platform)
}

/** Whether `value` is a non-null, non-array object. */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** A promise with externally exposed settlement. */
export interface Deferred<T> {
  promise: Promise<T>
  resolve(value: T): void
  reject(error: Error): void
  settled: boolean
}

/**
 * Create a deferred value.
 * @returns the deferred handle.
 */
export function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  // A rejection nobody awaits is expected when a parked call is abandoned.
  promise.catch(() => undefined)
  const handle: Deferred<T> = {
    promise,
    settled: false,
    resolve: (value) => {
      if (!handle.settled) {
        handle.settled = true
        resolve(value)
      }
    },
    reject: (error) => {
      if (!handle.settled) {
        handle.settled = true
        reject(error)
      }
    },
  }
  return handle
}

/** Unbounded FIFO with one consumer that can wait with a deadline or abort signal. */
export class AsyncQueue<T> {
  private readonly items: T[] = []
  private waiter: (() => void) | undefined

  /**
   * Append one item.
   * @param item - the queued value.
   */
  push(item: T): void {
    this.items.push(item)
    const waiter = this.waiter
    this.waiter = undefined
    waiter?.()
  }

  /** Number of queued items. */
  get size(): number {
    return this.items.length
  }

  /**
   * Inspect the head without removing it.
   * @returns the head item.
   */
  peek(): T | undefined {
    return this.items[0]
  }

  /**
   * Remove the head item.
   * @returns the head item.
   */
  shift(): T | undefined {
    return this.items.shift()
  }

  /**
   * Wait until an item is available.
   * @param signal - aborts the wait.
   * @param timeoutMs - resolve false after this delay.
   * @returns whether an item is available.
   */
  async wait(signal?: AbortSignal, timeoutMs?: number): Promise<boolean> {
    if (signal?.aborted === true) return false
    if (this.items.length > 0) return true
    return new Promise<boolean>((resolve) => {
      let timer: ReturnType<typeof setTimeout> | undefined
      const finish = (value: boolean): void => {
        if (timer !== undefined) clearTimeout(timer)
        signal?.removeEventListener('abort', onAbort)
        if (this.waiter === wake) this.waiter = undefined
        resolve(value)
      }
      const wake = (): void => finish(true)
      const onAbort = (): void => finish(false)
      this.waiter = wake
      signal?.addEventListener('abort', onAbort, { once: true })
      if (timeoutMs !== undefined)
        timer = setTimeout(() => finish(this.items.length > 0), timeoutMs)
    })
  }
}

/** Serializes async sections per key. */
export class KeyedMutex {
  private readonly tails = new Map<string, Promise<void>>()

  /**
   * Acquire the lock for one key.
   * @param key - lock key.
   * @param signal - cancels waiting without bypassing earlier lock holders.
   * @returns the release function.
   */
  async acquire(key: string, signal?: AbortSignal): Promise<() => void> {
    signal?.throwIfAborted()
    const previous = this.tails.get(key) ?? Promise.resolve()
    let release!: () => void
    const current = new Promise<void>((resolve) => {
      release = resolve
    })
    const tail = previous.then(() => current)
    this.tails.set(key, tail)
    void tail.then(() => {
      if (this.tails.get(key) === tail) this.tails.delete(key)
    })
    try {
      await abortable(previous, signal)
      signal?.throwIfAborted()
      return release
    } catch (error) {
      release()
      throw error
    }
  }

  /**
   * Acquire the lock immediately if uncontended, or return `undefined` without waiting.
   * @param key - lock key.
   */
  tryAcquire(key: string): (() => void) | undefined {
    if (this.tails.has(key)) return undefined
    let release!: () => void
    const current = new Promise<void>((resolve) => {
      release = resolve
    })
    this.tails.set(key, current)
    void current.then(() => {
      if (this.tails.get(key) === current) this.tails.delete(key)
    })
    return release
  }
}

function canonicalize(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalize)
  if (value !== null && typeof value === 'object') {
    const out = Object.create(null) as Record<string, unknown>
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      const v = (value as Record<string, unknown>)[key]
      if (v !== undefined) out[key] = canonicalize(v)
    }
    return out
  }
  return value
}

/**
 * Stable short digest of a JSON-serializable value with canonical key ordering.
 * @param value - hashed value.
 * @returns hex digest prefix.
 */
export function digest(value: unknown): string {
  return createHash('sha256')
    .update(JSON.stringify(canonicalize(value)))
    .digest('hex')
    .slice(0, 24)
}

/** Whether a process ID is currently alive. */
export function isProcessAlive(pid: number): boolean {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false
  try {
    process.kill(pid, 0)
    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException)?.code === 'EPERM'
  }
}

/**
 * Ensure `root` and every segment under it exist as non-symlinked directories.
 * Throws if `root` or any intermediate segment is a symlink or non-directory.
 */
export function ensureRealDirectory(
  root: string,
  segments: readonly string[],
): string {
  const rootStat = lstatOrMissing(root)
  if (rootStat === undefined) {
    try {
      mkdirSync(root, { recursive: true })
    } catch (error) {
      if ((error as NodeJS.ErrnoException)?.code !== 'EEXIST') throw error
    }
    const postRoot = lstatOrMissing(root)
    if (
      postRoot === undefined ||
      postRoot.isSymbolicLink() ||
      !postRoot.isDirectory()
    ) {
      throw new Error(`Refusing to use symlink or non-directory path: ${root}`)
    }
  } else if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) {
    throw new Error(`Refusing to use symlink or non-directory path: ${root}`)
  }
  let current = root
  for (const segment of segments) {
    current = join(current, segment)
    const st = lstatOrMissing(current)
    if (st === undefined) {
      try {
        mkdirSync(current)
      } catch (error) {
        if ((error as NodeJS.ErrnoException)?.code !== 'EEXIST') throw error
      }
      const postSeg = lstatOrMissing(current)
      if (
        postSeg === undefined ||
        postSeg.isSymbolicLink() ||
        !postSeg.isDirectory()
      ) {
        throw new Error(
          `Refusing to use symlink or non-directory path: ${current}`,
        )
      }
    } else if (st.isSymbolicLink() || !st.isDirectory()) {
      throw new Error(
        `Refusing to use symlink or non-directory path: ${current}`,
      )
    }
  }
  return current
}

/** Whether `target` is strictly contained inside `root`. */
export function isPathContained(root: string, target: string): boolean {
  const rel = relative(root, target)
  return (
    rel.length > 0 &&
    rel !== '..' &&
    !rel.startsWith('../') &&
    !rel.startsWith('..\\') &&
    !isAbsolute(rel)
  )
}

/** `lstatSync` returning `undefined` for `ENOENT` and rethrowing other errors. */
export function lstatOrMissing(path: string): Stats | undefined {
  try {
    return lstatSync(path)
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return undefined
    throw error
  }
}

/** BigInt `lstatSync` returning `undefined` for `ENOENT` and rethrowing other errors. */
export function lstatBigIntOrMissing(path: string): BigIntStats | undefined {
  try {
    return lstatSync(path, { bigint: true })
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return undefined
    throw error
  }
}

/**
 * Atomically write a regular file in the target directory while rejecting
 * symlinked or non-regular destination paths.
 */
export function atomicWriteFile(
  path: string,
  content: string | Uint8Array,
  options?: { mode?: number; ifChanged?: boolean },
): void {
  const existing = lstatOrMissing(path)
  if (existing !== undefined) {
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error(
        `Refusing to write to symlink or non-regular file: ${path}`,
      )
    }
    if (options?.ifChanged === true) {
      const expectedBytes =
        typeof content === 'string'
          ? Buffer.byteLength(content, 'utf8')
          : content.byteLength
      if (existing.size === expectedBytes) {
        let readFd: number | undefined
        try {
          readFd = openSync(
            path,
            fsConstants.O_RDONLY |
              (fsConstants.O_NOFOLLOW ?? 0) |
              (fsConstants.O_NONBLOCK ?? 0),
          )
          const fdStat = fstatSync(readFd)
          if (fdStat.isFile() && fdStat.size === expectedBytes) {
            const existingBuf = readFileSync(readFd)
            if (existingBuf.byteLength === expectedBytes) {
              if (typeof content === 'string') {
                if (existingBuf.toString('utf8') === content) return
              } else if (Buffer.compare(existingBuf, content) === 0) {
                return
              }
            }
          }
        } catch {
          // Fall through to atomic write on any read/open/stat failure.
        } finally {
          if (readFd !== undefined) {
            try {
              closeSync(readFd)
            } catch {
              // Ignore close errors.
            }
          }
        }
      }
    }
  }
  const tmpPath = join(
    dirname(path),
    `.${basename(path)}.${process.pid}.${randomBytes(6).toString('hex')}.tmp`,
  )
  const mode = options?.mode
  let fd: number | undefined
  let created = false
  try {
    fd = openSync(
      tmpPath,
      fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL,
      mode ?? 0o666,
    )
    created = true
    writeFileSync(fd, content)
    closeSync(fd)
    fd = undefined
    if (mode !== undefined) {
      try {
        chmodSync(tmpPath, mode)
      } catch {
        // Mode bits are advisory on Windows.
      }
    }
    renameSync(tmpPath, path)
  } catch (error) {
    if (fd !== undefined) {
      try {
        closeSync(fd)
      } catch {
        // Ignore close errors during cleanup.
      }
    }
    if (created) {
      try {
        unlinkSync(tmpPath)
      } catch {
        // Best-effort temp file cleanup.
      }
    }
    throw error
  }
}

/** Cancel one caller's wait without cancelling work shared with other callers. */
export function abortable<T>(
  promise: Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  if (!signal) return promise
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason)
    if (signal.aborted) abort()
    else signal.addEventListener('abort', abort, { once: true })
    promise.then(
      (value) => {
        signal.removeEventListener('abort', abort)
        resolve(value)
      },
      (error) => {
        signal.removeEventListener('abort', abort)
        reject(error)
      },
    )
  })
}
