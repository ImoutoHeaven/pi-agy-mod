import assert from 'node:assert/strict'
import { test } from 'node:test'
import { SegmentTextObserver, StreamTextFilter } from '../src/stream-text.ts'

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

  // >32KiB closed <SYSTEM_MESSAGE> is chunk-invariant across single-chunk vs arbitrary splits.
  const hugeClosed = `Before.\nThe following is a <SYSTEM_MESSAGE>${'y'.repeat(33_000)}</SYSTEM_MESSAGE>\n\nAfter.`
  const runFilterSplit = (input, size) => {
    const f = new StreamTextFilter()
    let acc = ''
    for (let i = 0; i < input.length; i += size) {
      acc += f.push(input.slice(i, i + size))
    }
    return acc + f.flush()
  }
  const oneChunkHuge = runFilterSplit(hugeClosed, hugeClosed.length)
  for (const size of [17, 1024, 32_768, 33_010]) {
    assert.equal(runFilterSplit(hugeClosed, size), oneChunkHuge, `mismatch for size=${size}`)
  }

  // <=32KiB closed <SYSTEM_MESSAGE> split right inside </SYSTEM_MESSAGE> still suppresses identically.
  const maxClosed = `The following is a <SYSTEM_MESSAGE>${'z'.repeat(32_733)}</SYSTEM_MESSAGE>\n\nDone.`
  assert.equal(runFilterSplit(maxClosed, maxClosed.length), 'Done.')
  assert.equal(runFilterSplit(maxClosed, 32_738), 'Done.')
  assert.equal(runFilterSplit(maxClosed, 1024), 'Done.')
})

test('StreamTextFilter preserves bare CR and consumes CRLF identically across chunk boundaries after </SYSTEM_MESSAGE>', () => {
  const cases = [
    {
      prefix: 'A\nThe following is a <SYSTEM_MESSAGE>h</SYSTEM_MESSAGE>\r',
      suffix: 'World',
      expected: 'A\n\rWorld',
    },
    {
      prefix: 'A\nThe following is a <SYSTEM_MESSAGE>h</SYSTEM_MESSAGE>\r',
      suffix: '',
      expected: 'A\n\r',
    },
    {
      prefix: 'A\nThe following is a <SYSTEM_MESSAGE>h</SYSTEM_MESSAGE>\r',
      suffix: '\nWorld',
      expected: 'A\nWorld',
    },
  ]
  for (const { prefix, suffix, expected } of cases) {
    const full = prefix + suffix
    const splitFilter = new StreamTextFilter()
    const splitOut =
      splitFilter.push(prefix) + splitFilter.push(suffix) + splitFilter.flush()
    assert.equal(splitOut, expected, `boundary split: ${JSON.stringify(full)}`)

    const wholeFilter = new StreamTextFilter()
    assert.equal(
      wholeFilter.push(full) + wholeFilter.flush(),
      expected,
      `single chunk: ${JSON.stringify(full)}`,
    )

    const charFilter = new StreamTextFilter()
    let charOut = ''
    for (const ch of full) charOut += charFilter.push(ch)
    charOut += charFilter.flush()
    assert.equal(charOut, expected, `1-char split: ${JSON.stringify(full)}`)
  }
})

test('SegmentTextObserver distinguishes whitespace and >2KB agy banners from legitimate ⚠ text across all chunk splits', () => {
  const runSplit = (text, chunkSize) => {
    const f = new StreamTextFilter()
    const obs = new SegmentTextObserver()
    for (let i = 0; i < text.length; i += chunkSize) {
      const clean = f.push(text.slice(i, i + chunkSize))
      if (clean.length > 0) obs.push(clean)
    }
    const tail = f.flush()
    if (tail.length > 0) obs.push(tail)
    obs.flush()
    return {
      hasSubstantiveText: obs.hasSubstantiveText,
      hasBannerText: obs.hasBannerText,
    }
  }

  for (const empty of ['', ' ', '   \n\t\r\n  ', '\u3000\u00A0\n\u3000']) {
    assert.deepEqual(runSplit(empty, 1), {
      hasSubstantiveText: false,
      hasBannerText: false,
    })
  }

  const banners = [
    `\n⚠ API error (attempt 1): ${'E'.repeat(2_500)}\n`,
    '\n⚠ A response attempt was discarded because its combined reasoning and output exceeded the output token limit.\nPlease keep your reasoning and response shorter.\nRetries remaining: 3\n',
    '\n⚠ Our servers are experiencing high traffic right now\nPlease try again in a minute. (UNAVAILABLE (code 503))',
    `\u3000\u00A0⚠ Our servers are experiencing high traffic right now (${'D'.repeat(1_200)} (nested))\nPlease try again in a minute. (${'R'.repeat(1_200)})\u3000`,
    '⚠ Our servers are experiencing high traffic right now',
    `⚠ Our servers are experiencing high traffic right now${' '.repeat(600)}`,
    `⚠ Our servers are experiencing high traffic right now${' '.repeat(600)}\nPlease try again in a minute.${' '.repeat(600)}`,
    `⚠ Our servers are experiencing high traffic right now${' '.repeat(600)}(detail)`,
  ]
  for (const banner of banners) {
    for (const size of [1, 2, 7, 31, banner.length]) {
      assert.deepEqual(
        runSplit(banner, size),
        { hasSubstantiveText: false, hasBannerText: true },
        `expected banner-only for size=${size}: ${banner.slice(0, 60)}`,
      )
    }
  }

  const legitimate = [
    '⚠ Careful: verify before deleting.',
    '⚠',
    '⚠ API error is documented in section 4.',
    '⚠ Our servers are experiencing high traffic right now in staging.',
    '⚠ Our servers are experiencing high traffic right now (503) actual text',
    '⚠ Our servers are experiencing high traffic right now (unclosed',
    'Please try again in a minute.',
    'Retries remaining: 3',
    '\n⚠ API error (attempt 1): eof\nActual answer.',
    `⚠ Our servers${' '.repeat(600)}are experiencing high traffic right now`,
    `⚠ Our servers are experiencing high traffic right now${' '.repeat(600)}extra`,
  ]
  for (const text of legitimate) {
    for (const size of [1, 3, 13, text.length]) {
      assert.equal(
        runSplit(text, size).hasSubstantiveText,
        true,
        `expected substantive text for size=${size}: ${text}`,
      )
    }
  }
})
