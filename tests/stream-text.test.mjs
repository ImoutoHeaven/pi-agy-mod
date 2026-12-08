import assert from 'node:assert/strict'
import { test } from 'node:test'
import { StreamTextFilter } from '../src/stream-text.ts'

test('StreamTextFilter passes normal deltas through without buffering latency', () => {
  const f = new StreamTextFilter()
  assert.equal(f.push('Hello, '), 'Hello, ')
  assert.equal(f.push('world!'), 'world!')
  assert.equal(f.flush(), '')
})

test('StreamTextFilter strips leading and mid-stream <SYSTEM_MESSAGE> blocks across chunk boundaries', () => {
  const f = new StreamTextFilter()
  const chunks = [
    'The following is a ',
    '<SYSTEM_MESSAGE>\n[Message] sender=bg content=done\n</SYS',
    'TEM_MESSAGE>\n\nReal answer.',
  ]
  const out = chunks.map((c) => f.push(c)).join('') + f.flush()
  assert.equal(out, 'Real answer.')

  const mid = new StreamTextFilter()
  const midOut =
    mid.push('Before.\nThe following is a <SYSTEM_') +
    mid.push('MESSAGE>\nnoise\n</SYSTEM_MESSAGE>\n\nAfter.') +
    mid.flush()
  assert.equal(midOut, 'Before.\nAfter.')

  const single = new StreamTextFilter()
  const singleOut =
    single.push(
      'Before.\nThe following is a <SYSTEM_MESSAGE>\nnoise\n</SYSTEM_MESSAGE>\n\nAfter.',
    ) + single.flush()
  assert.equal(singleOut, 'Before.\nAfter.')
  assert.equal(singleOut, midOut)
})

test('StreamTextFilter flushes unclosed marker prefixes so normal text is never lost', () => {
  const f = new StreamTextFilter()
  assert.equal(f.push('Result: The '), 'Result: ')
  assert.equal(f.flush(), 'The ')

  const unclosed = new StreamTextFilter()
  assert.equal(
    unclosed.push('The following is a <SYSTEM_MESSAGE>\npartial without end'),
    '',
  )
  assert.equal(
    unclosed.flush(),
    'The following is a <SYSTEM_MESSAGE>\npartial without end',
  )
})

test('StreamTextFilter deduplicates cumulative resends (>= 32 chars) and falls back on misflip', () => {
  const f = new StreamTextFilter()
  const prefix = 'A'.repeat(40)
  assert.equal(f.push(prefix), prefix)
  // Cumulative resend with new suffix
  assert.equal(f.push(`${prefix} second`), ' second')
  // Duplicate frame
  assert.equal(f.push(`${prefix} second`), '')
  // Normal delta after misflip reverts cleanly
  assert.equal(f.push(' third'), ' third')
  assert.equal(f.flush(), '')
})

test('StreamTextFilter reset clears state between segments', () => {
  const f = new StreamTextFilter()
  const p = 'B'.repeat(40)
  assert.equal(f.push(p), p)
  f.reset()
  assert.equal(f.push(`${p} again`), `${p} again`)
})

test('StreamTextFilter handles cross-chunk trailing newlines, exact-length resend, and unclosed cap', () => {
  const f1 = new StreamTextFilter()
  assert.equal(f1.push('Intro.\nThe following is a <SYSTEM_MESSAGE>hidden</SYSTEM_MESSAGE>'), 'Intro.\n')
  assert.equal(f1.push('\n\nNext.'), 'Next.')
  assert.equal(f1.flush(), '')

  const f1b = new StreamTextFilter()
  assert.equal(f1b.push('A\nThe following is a <SYSTEM_MESSAGE>h</SYSTEM_MESSAGE>\r\n\r'), 'A\n')
  assert.equal(f1b.push('\nB'), 'B')
  assert.equal(f1b.flush(), '')

  const f2 = new StreamTextFilter()
  const exact = 'C'.repeat(40)
  assert.equal(f2.push(exact), exact)
  assert.equal(f2.push(exact), '')
  assert.equal(f2.push(`${exact}!`), '!')

  const f3 = new StreamTextFilter()
  const big = `The following is a <SYSTEM_MESSAGE>${'x'.repeat(33_000)}`
  const out = f3.push(big)
  assert.equal(out, big)
  assert.equal(f3.push('tail'), 'tail')
})
