/**
 * Model-to-quota-group matching for `agy usage` snapshots, handling explicit
 * member lists, effort/thinking qualifiers, broader variants, and fail-closed
 * ambiguity rejection.
 * @module pi-agy-acp/quota-match
 */

import { asEffort, EFFORTS, type Effort } from './config.ts'
import {
  clampFraction,
  type QuotaBucket,
  type QuotaGroup,
  type QuotaSnapshot,
} from './quota.ts'

/** Active model identity from Pi (`id` plus optional display `name` for `agy usage` labels such as `Orchestrator (Carbon)`). */
export interface QuotaModelRef {
  readonly id: string
  readonly name?: string
}

// `agy usage` prefixes closed, exhaustive member lists with "Models within this group:";
// unprefixed descriptions are free-form prose notes.
export const EXPLICIT_MEMBERS_PREFIX = /^\s*models within this group:\s*/i
const CLAUSE_SPLIT = /[,;\n/|&+]+|\b(?:and|or)\b/i
const ID_DATE_SUFFIX = /[-_](?:20\d{2}[-_]\d{2}[-_]\d{2}|20\d{6})$/i
type EffortQualifier = Effort | 'extra-low'

// Keep longest qualifiers first (`extra[-_]low` before `low`) so compound suffixes match whole.
const EFFORT_QUALIFIER_PATTERN = [
  'extra[-_]low',
  ...[...EFFORTS].sort((a, b) => b.length - a.length),
].join('|')
// Effort or thinking-mode suffixes in model IDs (`-thinking`) and `agy usage` labels (`(Thinking)`).
const ID_QUALIFIER_SUFFIX = new RegExp(
  `[-_](?:(${EFFORT_QUALIFIER_PATTERN})(?:[-_]effort)?|(thinking))$`,
  'i',
)
const GROUP_QUALIFIER_SUFFIX = new RegExp(
  `\\s*\\((${EFFORT_QUALIFIER_PATTERN}|thinking)\\)(?=\\s*(?:models?|groups?)?[\\s.!?)]*$)`,
  'i',
)

function parseEffortQualifier(raw: string): EffortQualifier | undefined {
  const normalized = raw.toLowerCase().replace(/_/g, '-')
  if (normalized === 'extra-low') return 'extra-low'
  return asEffort(normalized)
}

const SPECIFIER = /^\d+(?:\.\d+)*b?$/
const VENDOR_TOKENS = new Set(['google', 'anthropic', 'openai'])
const FAMILY_TOKENS = new Set(['gemini', 'claude', 'gpt'])
const GROUP_NOISE_TOKENS = new Set(['model', 'models', 'group', 'groups'])
const GENERIC_GROUP_TOKENS = new Set([
  ...VENDOR_TOKENS,
  ...FAMILY_TOKENS,
  ...GROUP_NOISE_TOKENS,
  'all',
  'other',
  'default',
  'general',
])

/**
 * Tokenize into lowercase words, dotted versions, and `<n>b` parameter sizes.
 * Hyphens between digits become dots only for 1-2 digit version segments (`5-5` -> `5.5`),
 * preserving parameter sizes (`3-8b`, `120b`) and dates stripped beforehand.
 */
function normalizeTokens(text: string): string[] {
  return (
    text
      .toLowerCase()
      .replace(/(?<=\d)-(?=\d{1,2}(?![a-z0-9.]))/g, '.')
      .match(/[a-z0-9]+(?:\.[0-9]+)*(?:b(?![a-z0-9]))?/g) ?? []
  )
}

interface ParsedPhrase {
  readonly head: string | undefined
  readonly words: readonly string[]
  readonly specs: readonly string[]
  readonly effort: EffortQualifier | undefined
  readonly thinking: boolean
  readonly effortConflict: boolean
  readonly tokenCount: number
  readonly canonical: string
}

function buildPhrase(
  tokens: readonly string[],
  effort?: EffortQualifier,
  thinking = false,
  effortConflict = false,
): ParsedPhrase {
  const words: string[] = []
  const specs: string[] = []
  for (const token of tokens) {
    if (SPECIFIER.test(token)) specs.push(token)
    else words.push(token)
  }
  return {
    head: tokens[0],
    words,
    specs,
    effort,
    thinking,
    effortConflict,
    tokenCount: tokens.length,
    canonical: `${words.join(' ')}|${specs.join(' ')}`,
  }
}

function parseClause(raw: string, stripNoise = false): ParsedPhrase {
  let text = raw.trim().replace(/[.!?]+$/, '')
  let effort: EffortQualifier | undefined
  let thinking = false
  let effortConflict = false
  const applyQualifier = (rawQualifier: string) => {
    const token = rawQualifier.toLowerCase()
    if (token === 'thinking') {
      thinking = true
      return
    }
    const nextEffort = parseEffortQualifier(token)
    if (nextEffort) {
      if (effort && effort !== nextEffort) effortConflict = true
      effort = nextEffort
    }
  }
  while (text.length > 0) {
    const withoutDate = text.replace(ID_DATE_SUFFIX, '')
    if (withoutDate !== text) {
      text = withoutDate
      continue
    }
    const groupQual = GROUP_QUALIFIER_SUFFIX.exec(text)
    if (groupQual) {
      applyQualifier(groupQual[1]!)
      text =
        text.slice(0, groupQual.index) +
        text.slice(groupQual.index + groupQual[0].length)
      continue
    }
    const idQual = ID_QUALIFIER_SUFFIX.exec(text)
    if (idQual) {
      applyQualifier((idQual[1] ?? idQual[2])!)
      text = text.slice(0, idQual.index)
      continue
    }
    break
  }
  const baseTokens = normalizeTokens(text)
  const fallback = baseTokens.length === 0
  const tokens = [...(fallback ? normalizeTokens(raw) : baseTokens)]
  while (tokens.length >= 2 && VENDOR_TOKENS.has(tokens[0]!)) tokens.shift()
  const cleaned = stripNoise
    ? (() => {
        const stripped = tokens.filter((t) => !GROUP_NOISE_TOKENS.has(t))
        return stripped.length >= 2 ? stripped : tokens
      })()
    : tokens
  return buildPhrase(
    cleaned,
    fallback ? undefined : effort,
    fallback ? false : thinking,
    !fallback && effortConflict,
  )
}

function parseGroupPhrases(
  text: string,
  excludeGeneric: boolean,
): ParsedPhrase[] {
  const phrases: ParsedPhrase[] = []
  for (const part of text.split(CLAUSE_SPLIT)) {
    if (
      excludeGeneric &&
      normalizeTokens(part).every((token) => GENERIC_GROUP_TOKENS.has(token))
    )
      continue
    const phrase = parseClause(part, true)
    if (phrase.tokenCount > 0 && !phrase.effortConflict) phrases.push(phrase)
  }
  return phrases
}

function buildModelCandidates(id: string, name?: string): ParsedPhrase[] {
  const idPhrase = parseClause(id)
  const namePhrase = name ? parseClause(name) : undefined
  if (
    idPhrase.effortConflict ||
    namePhrase?.effortConflict ||
    (idPhrase.effort &&
      namePhrase?.effort &&
      idPhrase.effort !== namePhrase.effort)
  )
    return []
  const effort = idPhrase.effort ?? namePhrase?.effort
  const thinking = idPhrase.thinking || Boolean(namePhrase?.thinking)
  const seen = new Set<string>()
  const out: ParsedPhrase[] = []
  for (const candidate of [idPhrase, namePhrase]) {
    if (!candidate || candidate.tokenCount === 0) continue
    const phrase = { ...candidate, effort, thinking }
    const key = `${phrase.canonical}#${phrase.effort ?? ''}#${phrase.thinking ? 't' : ''}`
    if (!seen.has(key)) {
      seen.add(key)
      out.push(phrase)
    }
  }
  return out
}

const isExactPhrase = (groupPhrase: ParsedPhrase, modelPhrase: ParsedPhrase) =>
  groupPhrase.canonical === modelPhrase.canonical

/**
 * True for a subfamily without version/size (`GPT-OSS`, `Gemini Flash`) or a
 * single-version generation line (`Gemini 4`, `Gemini 3.8`) matching the model.
 */
function isBroaderVariant(
  groupPhrase: ParsedPhrase,
  modelPhrase: ParsedPhrase,
): boolean {
  if (
    groupPhrase.tokenCount < 2 ||
    !groupPhrase.head ||
    groupPhrase.head !== modelPhrase.head
  )
    return false
  if (groupPhrase.words.length >= 2 && groupPhrase.specs.length === 0)
    return groupPhrase.words.join(' ') === modelPhrase.words.join(' ')
  const modelVersions = modelPhrase.specs.filter((s) => !s.endsWith('b'))
  return (
    groupPhrase.words.length === 1 &&
    groupPhrase.specs.length === 1 &&
    !groupPhrase.specs[0]!.endsWith('b') &&
    modelVersions.length === 1 &&
    modelVersions[0] === groupPhrase.specs[0]
  )
}

function extractFamily(text?: string): string | undefined {
  const head = text
    ? normalizeTokens(text).find((token) => !VENDOR_TOKENS.has(token))
    : undefined
  return head && FAMILY_TOKENS.has(head) ? head : undefined
}

function isGenericFamilyGroup(group: QuotaGroup, family: string): boolean {
  if (EXPLICIT_MEMBERS_PREFIX.test(group.description)) return false
  return group.name.split(CLAUSE_SPLIT).some((clause) => {
    const tokens = normalizeTokens(clause)
    return (
      tokens.includes(family) &&
      tokens.every((token) => GENERIC_GROUP_TOKENS.has(token))
    )
  })
}

const matchGroup = (
  phrases: readonly ParsedPhrase[],
  candidates: readonly ParsedPhrase[],
  relation: (g: ParsedPhrase, m: ParsedPhrase) => boolean,
  qualOk: (g: ParsedPhrase, m: ParsedPhrase) => boolean,
) => phrases.some((p) => candidates.some((c) => qualOk(p, c) && relation(p, c)))

function selectQuotaGroups(
  snapshot: QuotaSnapshot,
  model?: QuotaModelRef,
): QuotaGroup[] {
  if (!model) return []
  const candidates = buildModelCandidates(model.id, model.name)
  if (candidates.length === 0) return []

  const indexed = snapshot.groups.map((group) => {
    const explicit = EXPLICIT_MEMBERS_PREFIX.test(group.description)
    const raw = explicit
      ? group.description.replace(EXPLICIT_MEMBERS_PREFIX, '')
      : group.name
    return { group, explicit, phrases: parseGroupPhrases(raw, !explicit) }
  })

  // Without an effort qualifier (`low`/`medium`/`high`) on the model reference, any matching
  // effort-capped pool makes group ownership depend on unknown active effort; return unknown.
  const omittedEffort = (g: ParsedPhrase, m: ParsedPhrase) =>
    g.effort !== undefined && m.effort === undefined
  if (
    indexed.some(
      (entry) =>
        matchGroup(entry.phrases, candidates, isExactPhrase, omittedEffort) ||
        matchGroup(entry.phrases, candidates, isBroaderVariant, omittedEffort),
    )
  )
    return []

  const compatQual = (g: ParsedPhrase, m: ParsedPhrase) =>
    (g.effort === undefined || g.effort === m.effort) &&
    (!g.thinking || m.thinking || m.effort !== undefined)

  const authoritative: (typeof indexed)[number][] = []
  const variantOnly: (typeof indexed)[number][] = []
  for (const entry of indexed) {
    const exact = matchGroup(entry.phrases, candidates, isExactPhrase, compatQual)
    const variant = matchGroup(
      entry.phrases,
      candidates,
      isBroaderVariant,
      compatQual,
    )
    if (exact || (entry.explicit && variant)) authoritative.push(entry)
    else if (variant) variantOnly.push(entry)
  }
  if (authoritative.length > 0) {
    return [
      ...authoritative,
      ...(variantOnly.length === 1 ? variantOnly : []),
    ].map((e) => e.group)
  }
  if (variantOnly.length === 1) return [variantOnly[0]!.group]
  if (variantOnly.length > 1) return []

  const thinkingQual = (g: ParsedPhrase, m: ParsedPhrase) =>
    g.thinking && !m.thinking && g.effort === undefined && m.effort === undefined
  const thinkingMatches = indexed.filter(
    (entry) =>
      matchGroup(entry.phrases, candidates, isExactPhrase, thinkingQual) ||
      matchGroup(entry.phrases, candidates, isBroaderVariant, thinkingQual),
  )
  if (thinkingMatches.length === 1) return [thinkingMatches[0]!.group]
  if (thinkingMatches.length > 1) return []

  const family = extractFamily(model.id) ?? extractFamily(model.name)
  if (!family) return []
  const generic = indexed.filter(
    (entry) => !entry.explicit && isGenericFamilyGroup(entry.group, family),
  )
  return generic.length === 1 ? [generic[0]!.group] : []
}

/** Lowest known window across the model's governing quota group(s); returns undefined when unknown or ambiguous. */
export function quotaForModel(
  snapshot: QuotaSnapshot,
  model?: QuotaModelRef,
): { group: QuotaGroup; bucket: QuotaBucket; fraction: number } | undefined {
  if (snapshot.status !== 'ok') return undefined
  const groups = selectQuotaGroups(snapshot, model)
  let lowest: ReturnType<typeof quotaForModel>
  for (const group of groups) {
    for (const bucket of group.buckets) {
      const fraction = clampFraction(bucket.remainingFraction)
      if (fraction === undefined) continue
      if (!lowest || fraction < lowest.fraction)
        lowest = { group, bucket, fraction }
    }
  }
  return lowest
}
