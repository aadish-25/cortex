// Same rules as backend/services/retrieval/citation_markers.py. New answers arrive already in
// the canonical [n] form; this keeps answers saved before that fix ("【1】", "［１］", "[^1]")
// rendering as source chips and counting toward the Sources list.
const BRACKETS: Record<string, string> = {
  '[': ']',
  '【': '】',
  '［': '］',
  '〔': '〕',
  '〖': '〗',
  '〚': '〛',
  '⟦': '⟧',
}
const escape = (chars: string) => chars.replace(/[\]\\^-]/g, '\\$&')
const OPENERS = escape(Object.keys(BRACKETS).join(''))
const CLOSERS = escape(Object.values(BRACKETS).join(''))
const DIGIT = '[0-9\\uff10-\\uff19]'
const SEP = '[ \\t]*[,\\uff0c\\u3001;\\uff1b][ \\t]*'
const MARKER_RE = new RegExp(
  `([${OPENERS}])[ \\t]*\\^?[ \\t]*(${DIGIT}+(?:${SEP}\\^?${DIGIT}+)*)[ \\t]*(?:\\u2020[^${CLOSERS}\\n]*)?([${CLOSERS}])`,
  'g',
)

export function normalizeCitationMarkers(text: string): string {
  if (!text) return text
  return text.replace(MARKER_RE, (whole: string, opener: string, numbers: string, closer: string, offset: number, all: string) => {
    if (BRACKETS[opener] !== closer) return whole
    // A markdown footnote definition "[^1]: text" is not a citation.
    if (whole.slice(1).trimStart().startsWith('^') && all.charAt(offset + whole.length) === ':') return whole
    const nums = numbers
      .replace(/[０-９]/g, (d) => String.fromCharCode(d.charCodeAt(0) - 0xfee0))
      .split(/[,，、;；]/)
      .map((part) => part.trim().replace(/^\^\s*/, ''))
      .filter((part) => /^\d+$/.test(part))
    return nums.length ? nums.map((n) => `[${Number(n)}]`).join('') : whole
  })
}
