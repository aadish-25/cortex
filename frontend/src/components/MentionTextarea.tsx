import { useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'

export interface MentionTool {
  name: string
  label: string
}

interface Props {
  value: string
  onChange: (value: string) => void
  onKeyDown?: (event: KeyboardEvent<HTMLTextAreaElement>) => void
  placeholder?: string
  rows?: number
  // Only connectors that are set up and allowed for this user. Anything else typed after @ stays plain text.
  tools: MentionTool[]
}

const MENTION_RE = /(^|\s)@([\w-]+)/g
// The "@partial" right before the caret, if the caret is in a mention being typed.
const ACTIVE_RE = /(^|\s)@([\w-]*)$/

/** Splits the text so known @tool mentions can be drawn as chips in the layer behind the textarea. */
function renderHighlighted(text: string, known: Set<string>): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  for (const match of text.matchAll(MENTION_RE)) {
    const name = match[2].toLowerCase()
    const start = (match.index ?? 0) + match[1].length
    const end = start + 1 + match[2].length
    // Only an exact, available tool name is highlighted: "@cat" or "@drivex" stay plain.
    const next = text.charAt(end)
    if (!known.has(name) || (next && /[\w-]/.test(next))) continue
    if (start > last) out.push(text.slice(last, start))
    out.push(<mark key={start} className="mention-chip">{text.slice(start, end)}</mark>)
    last = end
  }
  out.push(text.slice(last))
  // A trailing newline needs a character after it, or the layer is one line shorter than the textarea.
  out.push('​')
  return out
}

/**
 * The chat box with @mentions: typing "@" opens a menu of the connected tools (filtered as you type,
 * arrow keys + Enter/Tab or click to pick), and a typed name that matches an available tool is
 * highlighted. The message itself stays plain text ("@drive find the SRS"), which is what the
 * router reads.
 */
export default function MentionTextarea({ value, onChange, onKeyDown, placeholder, rows = 2, tools }: Props) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const layerRef = useRef<HTMLDivElement>(null)
  const [caret, setCaret] = useState(0)
  const [active, setActive] = useState(0)
  const [dismissedAt, setDismissedAt] = useState<number | null>(null)

  const known = useMemo(() => new Set(tools.map((tool) => tool.name.toLowerCase())), [tools])

  const query = useMemo(() => {
    const match = ACTIVE_RE.exec(value.slice(0, caret))
    return match ? { text: match[2].toLowerCase(), start: caret - match[2].length - 1 } : null
  }, [value, caret])

  const options = useMemo(() => {
    if (!query) return []
    return tools.filter((tool) => tool.name.toLowerCase().startsWith(query.text) || tool.label.toLowerCase().startsWith(query.text))
  }, [query, tools])

  const open = Boolean(query) && options.length > 0 && dismissedAt !== query?.start

  function syncCaret() {
    const el = textareaRef.current
    if (el) setCaret(el.selectionStart ?? el.value.length)
  }

  function pick(tool: MentionTool) {
    if (!query) return
    const before = value.slice(0, query.start)
    const after = value.slice(caret).replace(/^[\w-]*/, '')
    const insert = `@${tool.name}${after.startsWith(' ') ? '' : ' '}`
    const next = before + insert + after
    const pos = before.length + insert.length
    onChange(next)
    setActive(0)
    requestAnimationFrame(() => {
      const el = textareaRef.current
      if (!el) return
      el.focus()
      el.setSelectionRange(pos, pos)
      setCaret(pos)
    })
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (open) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault()
        const step = event.key === 'ArrowDown' ? 1 : -1
        setActive((current) => (current + step + options.length) % options.length)
        return
      }
      if ((event.key === 'Enter' && !event.shiftKey) || event.key === 'Tab') {
        event.preventDefault()
        pick(options[Math.min(active, options.length - 1)])
        return
      }
      if (event.key === 'Escape') {
        event.preventDefault()
        setDismissedAt(query?.start ?? null)
        return
      }
    }
    onKeyDown?.(event)
  }

  return (
    <div className="mention-input">
      <div ref={layerRef} className="mention-layer" aria-hidden="true">{renderHighlighted(value, known)}</div>
      <textarea
        ref={textareaRef}
        value={value}
        rows={rows}
        placeholder={placeholder}
        onChange={(event) => { onChange(event.target.value); setCaret(event.target.selectionStart ?? event.target.value.length); setActive(0) }}
        onKeyDown={handleKeyDown}
        onKeyUp={(event) => { if (!['ArrowDown', 'ArrowUp', 'Enter', 'Tab', 'Escape'].includes(event.key)) syncCaret() }}
        onClick={syncCaret}
        onSelect={syncCaret}
        onBlur={() => setDismissedAt(query?.start ?? null)}
        onFocus={() => setDismissedAt(null)}
        onScroll={(event) => { if (layerRef.current) layerRef.current.scrollTop = event.currentTarget.scrollTop }}
        role="combobox"
        aria-expanded={open}
        aria-controls="mention-menu"
        aria-autocomplete="list"
      />
      {open && (
        <div className="mention-menu" id="mention-menu" role="listbox" aria-label="Connected tools">
          <div className="mention-menu-title">Connected tools</div>
          {options.map((tool, index) => (
            <button
              type="button"
              key={tool.name}
              role="option"
              aria-selected={index === active}
              className={index === active ? 'active' : ''}
              // mousedown, not click: the textarea would lose focus (and close the menu) first.
              onMouseDown={(event) => { event.preventDefault(); pick(tool) }}
              onMouseEnter={() => setActive(index)}
            >
              <strong>@{tool.name}</strong>
              <small>{tool.label}</small>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
