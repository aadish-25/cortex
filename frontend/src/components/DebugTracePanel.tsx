// Per-turn debug trace, shown under an answer only when the backend has DEBUG_TRACE on.
// Every stage (router, executors, retrieval, CRAG, replan, synthesis) is one row; all errors and
// warnings are listed, not just the first.
import { useState } from 'react'
import { AlertTriangle, Bug, CheckCircle2, ChevronDown, ChevronRight, XCircle } from 'lucide-react'

export interface TurnDebugEntry {
  stage: string
  status: 'ok' | 'warn' | 'error'
  message: string
  at_ms: number
  reason?: string
  details?: Record<string, unknown>
}

export interface TurnDebugData {
  total_ms: number
  errors: number
  warnings: number
  entries: TurnDebugEntry[]
}

// "4.2s" from 1 s up, "480ms" below.
function formatDuration(ms: number): string {
  if (ms >= 1000) {
    const s = ms / 1000
    return `${s >= 10 ? Math.round(s) : s.toFixed(1).replace(/\.0$/, '')}s`
  }
  return `${Math.max(0, Math.round(ms))}ms`
}

const STATUS_ICON = {
  ok: <CheckCircle2 size={13} color="var(--success, #2f9e44)" />,
  warn: <AlertTriangle size={13} color="var(--warning, #e8a33d)" />,
  error: <XCircle size={13} color="var(--danger, #e03131)" />,
}

// Each row is stamped when its stage ends, so a stage took the time since the previous row.
function DebugRow({ entry, stepMs }: { entry: TurnDebugEntry; stepMs: number }) {
  const [open, setOpen] = useState(entry.status !== 'ok')
  const hasDetails = Boolean(entry.details && Object.keys(entry.details).length)
  return <li className={`debug-row debug-${entry.status}`}>
    <button type="button" className="debug-row-head" onClick={() => hasDetails && setOpen((v) => !v)} aria-expanded={open}>
      {hasDetails ? (open ? <ChevronDown size={12} /> : <ChevronRight size={12} />) : <span style={{ width: 12 }} />}
      {STATUS_ICON[entry.status]}
      <code className="debug-stage">{entry.stage}</code>
      <span className="debug-message">{entry.message}</span>
      {entry.reason && <span className="debug-reason">{entry.reason}</span>}
      <span className="debug-time" title={`ended at ${formatDuration(entry.at_ms)} into the turn`}>{formatDuration(stepMs)}</span>
    </button>
    {open && hasDetails && <pre className="debug-details">{JSON.stringify(entry.details, null, 2)}</pre>}
  </li>
}

export function DebugTracePanel({ trace }: { trace: TurnDebugData }) {
  const [open, setOpen] = useState(trace.errors > 0)
  return <div className="debug-trace">
    <button type="button" className="debug-trace-toggle" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
      {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
      <Bug size={13} />
      <span>Debug trace</span>
      <span className="debug-summary">
        {trace.entries.length} steps · {formatDuration(trace.total_ms)}
        {trace.errors > 0 && <> · <span className="debug-count-error">{trace.errors} error{trace.errors > 1 ? 's' : ''}</span></>}
        {trace.warnings > 0 && <> · <span className="debug-count-warn">{trace.warnings} warning{trace.warnings > 1 ? 's' : ''}</span></>}
      </span>
    </button>
    {open && <ul className="debug-list">{trace.entries.map((entry, i) => (
      <DebugRow key={i} entry={entry} stepMs={entry.at_ms - (i > 0 ? trace.entries[i - 1].at_ms : 0)} />
    ))}</ul>}
  </div>
}
