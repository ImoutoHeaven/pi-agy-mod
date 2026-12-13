import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { DEFAULT_CONFIG } from '../../src/config.ts'
import { AntigravityRuntime } from '../../src/runtime.ts'
import { isSessionLiveInOtherOwner } from '../../src/session-db.ts'
import { addCleanup, makeTempDir } from './temp.mjs'

const here = dirname(fileURLToPath(import.meta.url))
export const fakeAgy = join(here, '..', 'fake-agy.mjs')

export function makeRuntime(t, overrides = {}) {
  const ownsHome = overrides.home === undefined
  const home = overrides.home ?? makeTempDir(t, 'pi-agy-rt-')
  const runtime = new AntigravityRuntime({
    config: {
      ...DEFAULT_CONFIG,
      command: fakeAgy,
      home,
      requireDoorstop: false,
      parkSettleMs: 30,
      keepAliveMs: 500,
      ...overrides.config,
    },
    spawnAcp:
      overrides.spawnAcp ??
      ((argv, cwd) => {
        const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
          cwd,
          env: { ...process.env, ...overrides.env },
          stdio: ['pipe', 'pipe', 'pipe'],
        })
        let stderr = ''
        child.stderr.on('data', (d) => {
          stderr += d
        })
        return {
          stdin: child.stdin,
          stdout: child.stdout,
          exited: new Promise((resolve) =>
            child.on('exit', (code, signal) => resolve({ code, signal })),
          ),
          terminate: () => child.kill(),
          stderrTail: () => stderr,
        }
      }),
    runCommand:
      overrides.runCommand ??
      (async (argv) => ({
        code: 0,
        stdout: argv.includes('--version') ? '1.5.29\n' : '{}',
        stderr: '',
      })),
    log: overrides.log ?? { info: () => {}, warn: () => {} },
    onModelsChanged: overrides.onModelsChanged ?? (() => {}),
    ...(overrides.monotonicNow ? { monotonicNow: overrides.monotonicNow } : {}),
  })
  if (ownsHome || overrides.autoDispose) {
    addCleanup(t, () => runtime.dispose())
  }
  return { runtime, home }
}

export function makeDirectRuntime(t, home, overrides = {}) {
  return makeRuntime(t, {
    home,
    autoDispose: true,
    spawnAcp: () => {
      throw new Error('unexpected spawnAcp')
    },
    ...overrides,
  }).runtime
}

export async function collect(iter) {
  const chunks = []
  for await (const chunk of iter) chunks.push(chunk)
  return chunks
}

export function textFromChunks(chunks) {
  return chunks
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('')
}

export function makeOwnAssistant(id, chunks, model = 'gemini-4-argon') {
  return {
    id,
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model },
    content: [{ type: 'text', text: textFromChunks(chunks) }],
  }
}

export function readJsonlLog(logFile) {
  return readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((l) => JSON.parse(l))
}

export function captureAnchoredCheckpoint(
  runtime,
  sessionId,
  anchorId,
  anchorMsg,
  opts = {},
) {
  const answerText = anchorMsg.content
    .filter((b) => b.type === 'text')
    .map((b) => b.text)
    .join('')
  const cp = runtime.captureCheckpoint(sessionId, {
    anchorEntryId: anchorId,
    leafId: opts.leafId ?? anchorId,
    answerText,
    answerHasImage: anchorMsg.content.some((b) => b.type === 'image'),
  })
  if (cp !== undefined && opts.confirm !== false) {
    runtime.confirmCheckpointPublished(sessionId, cp)
  }
  return cp
}

export function stageCheckpoints(runtime, sessionId, checkpoints) {
  if (!sessionId) return
  const existing = runtime.branchStates.get(sessionId)
  runtime.syncBranchState(sessionId, {
    sessionId,
    leafId: existing?.leafId ?? null,
    branchEntryIds: existing?.branchEntryIds ?? [],
    ...(existing?.compactionId !== undefined
      ? { compactionId: existing.compactionId }
      : {}),
    committedToolCallIds: existing?.committedToolCallIds ?? new Set(),
    completedToolCallIds: existing?.completedToolCallIds ?? new Set(),
    pendingToolCallIds: existing?.pendingToolCallIds ?? new Set(),
    projectedToolCallIds: existing?.projectedToolCallIds ?? new Set(),
    projectedToolResultIds: existing?.projectedToolResultIds ?? new Set(),
    candidates: checkpoints,
    ...(existing?.recoveryRefs !== undefined
      ? { recoveryRefs: existing.recoveryRefs }
      : {}),
  })
}

export function stageCheckpoint(runtime, sessionId, checkpoint) {
  stageCheckpoints(
    runtime,
    sessionId,
    checkpoint === undefined ? [] : [checkpoint],
  )
}

export function hasAnyLiveSessionOwner(home, sessionId) {
  return isSessionLiveInOtherOwner(home, sessionId, 'ffffffffffffffff')
}
