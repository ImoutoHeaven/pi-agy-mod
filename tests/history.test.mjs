import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  EMPTY_INPUT_CONTINUATION,
  endsWithCompleteToolGroup,
  inputPrompt,
  matchParkedToolDelivery,
  renderTranscript,
  replayPrompt,
  splitSystem,
} from '../src/history.ts'

const img = (data, mimeType = 'image/png') => ({
  type: 'image',
  data,
  mimeType,
})

test('renderTranscript interleaves role tags, text, and real image blocks without [image]', () => {
  const blocks = renderTranscript([
    {
      role: 'user',
      content: [
        { type: 'text', text: 'check this' },
        img('VVVV', 'image/png'),
        { type: 'text', text: 'please' },
      ],
    },
    {
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [
        { type: 'reasoning', text: 'hidden thinking' },
        { type: 'text', text: 'running tool' },
        { type: 'tool-call', id: 'c1', name: 'inspect', arguments: '{"x":1}' },
      ],
    },
    {
      role: 'tool',
      toolCallId: 'c1',
      isError: true,
      content: [
        { type: 'text', text: 'stderr' },
        img('VE9PTA==', 'image/jpeg'),
      ],
    },
    {
      role: 'system',
      content: [{ type: 'text', text: 'policy updated' }],
    },
  ])

  assert.deepEqual(blocks, [
    { type: 'text', text: '<user>\ncheck this\n' },
    { type: 'image', data: 'VVVV', mimeType: 'image/png' },
    {
      type: 'text',
      text: '\nplease\n</user>\n\n<assistant>\nrunning tool\n</assistant>\n\n<tool_call id="c1" name="inspect">\n{"x":1}\n</tool_call>\n\n<tool_result id="c1" error="true">\nstderr\n',
    },
    { type: 'image', data: 'VE9PTA==', mimeType: 'image/jpeg' },
    {
      type: 'text',
      text: '\n</tool_result>\n\n<system_update>\npolicy updated\n</system_update>',
    },
  ])
  assert.equal(
    blocks.some((b) => b.type === 'text' && b.text.includes('[image]')),
    false,
  )

  const interleaved = renderTranscript([
    {
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [
        { type: 'text', text: 'first' },
        { type: 'tool-call', id: 'c1', name: 'a', arguments: '{}' },
        { type: 'text', text: 'middle' },
        { type: 'tool-call', id: 'c2', name: 'b', arguments: '{}' },
        img('QUJD'),
        { type: 'text', text: 'last' },
      ],
    },
  ])
  assert.deepEqual(interleaved, [
    {
      type: 'text',
      text: '<assistant>\nfirst\n</assistant>\n\n<tool_call id="c1" name="a">\n{}\n</tool_call>\n\n<assistant>\nmiddle\n</assistant>\n\n<tool_call id="c2" name="b">\n{}\n</tool_call>\n\n<assistant>\n',
    },
    { type: 'image', data: 'QUJD', mimeType: 'image/png' },
    { type: 'text', text: '\nlast\n</assistant>' },
  ])
})

test('splitSystem rejects image blocks in leading system messages', () => {
  assert.throws(
    () =>
      splitSystem({
        model: 'gemini-4-argon',
        messages: [
          {
            role: 'system',
            content: [{ type: 'text', text: 'sys' }, img('QUJD')],
          },
          { role: 'user', content: [{ type: 'text', text: 'hi' }] },
        ],
      }),
    (err) =>
      err?.code === 'INVALID_REQUEST' &&
      err?.kind === 'invalid_image' &&
      err?.disposition === 'permanent' &&
      /system/i.test(err.message),
  )
})

test('inputPrompt returns empty array instead of inventing Continue.', () => {
  assert.deepEqual(inputPrompt([]), [])
  assert.deepEqual(inputPrompt([{ role: 'user', content: [] }]), [])
  assert.deepEqual(
    inputPrompt([{ role: 'user', content: [{ type: 'text', text: '' }] }]),
    [],
  )
  assert.deepEqual(
    inputPrompt([{ role: 'system', content: [{ type: 'text', text: '   ' }] }]),
    [],
  )
  assert.deepEqual(
    inputPrompt([
      { role: 'user', content: [{ type: 'text', text: 'hi' }, img('QUJD')] },
      { role: 'system', content: [{ type: 'text', text: 'note' }] },
    ]),
    [
      { type: 'text', text: 'hi' },
      { type: 'image', data: 'QUJD', mimeType: 'image/png' },
      { type: 'text', text: '<system_update>\nnote\n</system_update>' },
    ],
  )
})

test('endsWithCompleteToolGroup checks 1:1 batch completion and rejects half-batches or partials', () => {
  const tc1 = { type: 'tool-call', id: 'c1', name: 'a', arguments: '{}' }
  const tc2 = { type: 'tool-call', id: 'c2', name: 'b', arguments: '{}' }
  const a12 = {
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp' },
    content: [tc1, tc2],
  }
  const tr1 = { role: 'tool', toolCallId: 'c1', content: [{ type: 'text', text: '1' }] }
  const tr2 = { role: 'tool', toolCallId: 'c2', content: [{ type: 'text', text: '2' }] }

  assert.equal(endsWithCompleteToolGroup([]), false)
  assert.equal(endsWithCompleteToolGroup([a12, tr1, tr2]), true)
  assert.equal(endsWithCompleteToolGroup([a12, tr2, tr1]), false)
  assert.equal(
    endsWithCompleteToolGroup([
      {
        role: 'assistant',
        source: { kind: 'model', provider: 'antigravity-acp' },
        content: [tc1, tc1],
      },
      tr1,
    ]),
    false,
  )
  assert.equal(
    endsWithCompleteToolGroup([
      {
        role: 'assistant',
        source: { kind: 'model', provider: 'antigravity-acp' },
        content: [tc1, tc1],
      },
      tr1,
      tr1,
    ]),
    false,
  )
  assert.equal(endsWithCompleteToolGroup([a12, tr1]), false)
  assert.equal(endsWithCompleteToolGroup([a12, tr1, tr1]), false)
  assert.equal(endsWithCompleteToolGroup([tr1]), false)
  assert.equal(
    endsWithCompleteToolGroup([
      a12,
      tr1,
      tr2,
      { role: 'system', content: [{ type: 'text', text: 'notice' }] },
    ]),
    false,
  )
  assert.equal(
    endsWithCompleteToolGroup([
      a12,
      tr1,
      tr2,
      {
        role: 'assistant',
        source: { kind: 'model', provider: 'antigravity-acp' },
        content: [{ type: 'text', text: 'partial' }],
      },
    ]),
    false,
  )
})

test('replayPrompt appends EMPTY_INPUT_CONTINUATION only for complete trailing tool groups and preserves multimodal history', () => {
  const userImg = {
    role: 'user',
    content: [{ type: 'text', text: 'see' }, img('VVVV')],
  }
  const assistantTool = {
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp' },
    content: [{ type: 'tool-call', id: 'c1', name: 'shot', arguments: '{}' }],
  }
  const toolImg = {
    role: 'tool',
    toolCallId: 'c1',
    content: [img('VE9PTA==', 'image/webp')],
  }

  const withToolEnd = replayPrompt([userImg, assistantTool, toolImg], [])
  assert.deepEqual(withToolEnd, [
    { type: 'text', text: '<conversation_history>\n<user>\nsee\n' },
    { type: 'image', data: 'VVVV', mimeType: 'image/png' },
    {
      type: 'text',
      text: '\n</user>\n\n<tool_call id="c1" name="shot">\n{}\n</tool_call>\n\n<tool_result id="c1">\n',
    },
    { type: 'image', data: 'VE9PTA==', mimeType: 'image/webp' },
    {
      type: 'text',
      text: '\n</tool_result>\n</conversation_history>\n\n',
    },
    { type: 'text', text: EMPTY_INPUT_CONTINUATION },
  ])

  const withPartial = replayPrompt(
    [
      userImg,
      {
        role: 'assistant',
        source: { kind: 'model', provider: 'antigravity-acp' },
        content: [{ type: 'text', text: 'half answer' }],
      },
    ],
    [],
  )
  assert.equal(withPartial.length, 3)
  assert.equal(withPartial[1].type, 'image')
  assert.equal(
    withPartial.some(
      (b) =>
        b.type === 'text' &&
        (b.text.includes(EMPTY_INPUT_CONTINUATION) || b.text.includes('Continue.')),
    ),
    false,
  )

  const withTrailingSystem = replayPrompt(
    [
      userImg,
      assistantTool,
      toolImg,
      { role: 'system', content: [{ type: 'text', text: 'updated rules' }] },
    ],
    [],
  )
  assert.equal(
    withTrailingSystem.some(
      (b) =>
        b.type === 'text' &&
        (b.text.includes(EMPTY_INPUT_CONTINUATION) || b.text.includes('Continue.')),
    ),
    false,
  )

  assert.deepEqual(replayPrompt([], []), [])
  assert.deepEqual(
    replayPrompt([], [{ role: 'user', content: [{ type: 'text', text: '' }] }]),
    [],
  )
})

test('matchParkedToolDelivery validates call IDs, names, canonical arguments, ordered full pairing, and trailing roles', () => {
  const provider = 'antigravity-acp'
  const u1 = { role: 'user', content: [{ type: 'text', text: 'run' }] }
  const expected = [
    { id: 'c1', name: 'read', arguments: { a: 1, b: 2 } },
    { id: 'c2', name: 'write', arguments: { path: 'x.txt' } },
  ]
  const a1 = {
    role: 'assistant',
    source: { kind: 'model', provider },
    content: [
      { type: 'tool-call', id: 'c1', name: 'read', arguments: '{"b":2,"a":1}' },
      { type: 'tool-call', id: 'c2', name: 'write', arguments: '{"path":"x.txt"}' },
    ],
  }
  const tr1 = { role: 'tool', toolCallId: 'c1', content: [{ type: 'text', text: 'r1' }] }
  const tr2 = { role: 'tool', toolCallId: 'c2', content: [{ type: 'text', text: 'r2' }] }
  const u2 = { role: 'user', content: [{ type: 'text', text: 'steer' }] }

  const ok = matchParkedToolDelivery([u1, a1, tr1, tr2, u2], 1, expected, provider)
  assert.ok(ok)
  assert.equal(ok.toolResults.length, 2)
  assert.equal(ok.trailing.length, 1)

  // Rejects mismatched name, mismatched args, invalid JSON args, duplicate IDs, wrong order, missing/extra tool results.
  assert.equal(
    matchParkedToolDelivery(
      [
        u1,
        {
          ...a1,
          content: [
            { type: 'tool-call', id: 'c1', name: 'bash', arguments: '{"a":1,"b":2}' },
            a1.content[1],
          ],
        },
        tr1,
        tr2,
      ],
      1,
      expected,
      provider,
    ),
    undefined,
  )
  assert.equal(
    matchParkedToolDelivery(
      [
        u1,
        {
          ...a1,
          content: [
            { type: 'tool-call', id: 'c1', name: 'read', arguments: '{"a":1,"b":999}' },
            a1.content[1],
          ],
        },
        tr1,
        tr2,
      ],
      1,
      expected,
      provider,
    ),
    undefined,
  )
  assert.equal(
    matchParkedToolDelivery(
      [
        u1,
        {
          ...a1,
          content: [
            { type: 'tool-call', id: 'c1', name: 'read', arguments: '{not-json' },
            a1.content[1],
          ],
        },
        tr1,
        tr2,
      ],
      1,
      expected,
      provider,
    ),
    undefined,
  )
  assert.equal(
    matchParkedToolDelivery([u1, a1, tr2, tr1], 1, expected, provider),
    undefined,
  )
  assert.equal(
    matchParkedToolDelivery([u1, a1, tr1], 1, expected, provider),
    undefined,
  )
  assert.equal(
    matchParkedToolDelivery([u1, a1, tr1, tr2, tr2], 1, expected, provider),
    undefined,
  )
})
