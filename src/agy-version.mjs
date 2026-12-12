export const MIN_AGY_VERSION = Object.freeze([1, 5, 29])

export function unsupportedAgyVersionMessage(version, binary) {
  const trimmed = version.trim()
  const match = /^(?:antigravity(?:\s+cli)?\s+)?v?(\d+)\.(\d+)\.(\d+)\b/i.exec(
    trimmed,
  )
  if (match === null) return undefined
  const major = Number(match[1])
  const minor = Number(match[2])
  const patch = Number(match[3])
  const [minMajor, minMinor, minPatch] = MIN_AGY_VERSION
  const supported =
    major > minMajor ||
    (major === minMajor &&
      (minor > minMinor || (minor === minMinor && patch >= minPatch)))
  if (supported) return undefined
  return `antigravity-acp: Antigravity CLI ${trimmed} at ${binary} is too old (requires >= ${MIN_AGY_VERSION.join('.')}); run \`agy update\` to upgrade`
}
