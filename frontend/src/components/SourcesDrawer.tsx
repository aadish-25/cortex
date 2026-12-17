import { useEffect, useMemo, useRef, useState } from 'react'
import { BookOpen, ChevronRight, FileText, LoaderCircle, X } from 'lucide-react'
import { api } from '../api/client'
import type { CitationData, EvidenceRef } from '../api/types'
import { normalizeCitationMarkers } from './citationMarkers'

interface EvidenceTargetChunk {
  text: string
  citation: string
  section: string
  filename?: string | null
  title?: string | null
  department?: string | null
  version?: number | null
}

interface EvidenceContext {
  target: EvidenceTargetChunk
  preceding?: EvidenceTargetChunk | null
  succeeding?: EvidenceTargetChunk | null
}

function cleanDocTitle(citation?: string): string {
  if (!citation) return 'Document Source'
  return citation.replace(/^\[(.*?)\]$/, '$1').replace(/\s*—\s*https?:\/\/.*$/, '').trim() || 'Document Source'
}

function normalizeCitationData(value?: CitationData | string[] | null): CitationData {
  if (!value) return { citations: [], citation_map: {}, evidence_chunks: [] }
  if (Array.isArray(value)) return { citations: value, citation_map: Object.fromEntries(value.map((item, index) => [String(index + 1), item])), evidence_chunks: [] }
  const map = value.citation_map || {}
  const citations = value.citations?.length ? value.citations : Object.values(map)
  return {
    citations,
    citation_map: map,
    evidence_chunks: value.evidence_chunks || [],
  }
}

// Source numbers the answer actually cites ("[2]", "[1, 3]"). null when there is no answer text,
// so callers without one keep showing every source.
export function citedNumbers(answerText?: string | null): Set<number> | null {
  if (answerText == null) return null
  const numbers = new Set<number>()
  for (const match of normalizeCitationMarkers(answerText).matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    for (const part of match[1].split(',')) numbers.add(Number(part.trim()))
  }
  return numbers
}

const MAX_EVIDENCE_CACHE_ENTRIES = 300
const evidenceCache = new Map<string, EvidenceContext>()
const inFlightEvidence = new Map<string, Promise<EvidenceContext>>()

function getEvidenceCacheKey(evidenceId?: string | null): string {
  if (!evidenceId) return ''
  const encoded = evidenceId.split('.', 1)[0]
  if (!encoded) return evidenceId
  try {
    const normalized = encoded.replace(/-/g, '+').replace(/_/g, '/')
    const padded = normalized + '='.repeat((4 - (normalized.length % 4)) % 4)
    const parsed = JSON.parse(atob(padded)) as { u?: string; p?: string }
    if (parsed?.u && parsed?.p) return `${parsed.u}:${parsed.p}`
  } catch {
    // Non-standard token format falls back to raw identifier
  }
  return evidenceId
}

export function getCachedEvidence(evidenceId?: string | null): EvidenceContext | undefined {
  const key = getEvidenceCacheKey(evidenceId)
  if (!key) return undefined
  const hit = evidenceCache.get(key)
  if (hit !== undefined) {
    evidenceCache.delete(key)
    evidenceCache.set(key, hit)
  }
  return hit
}

function setCachedEvidence(evidenceId: string, context: EvidenceContext): void {
  const key = getEvidenceCacheKey(evidenceId)
  if (!key) return
  if (evidenceCache.has(key)) evidenceCache.delete(key)
  evidenceCache.set(key, context)
  while (evidenceCache.size > MAX_EVIDENCE_CACHE_ENTRIES) {
    const oldestKey = evidenceCache.keys().next().value
    if (oldestKey === undefined) break
    evidenceCache.delete(oldestKey)
  }
}

export function clearEvidenceCache(): void {
  evidenceCache.clear()
  inFlightEvidence.clear()
}

async function fetchEvidenceOnce(evidenceId: string): Promise<EvidenceContext> {
  const cached = getCachedEvidence(evidenceId)
  if (cached) return cached

  const key = getEvidenceCacheKey(evidenceId)
  const pending = key ? inFlightEvidence.get(key) : undefined
  if (pending) return pending

  const req = api<EvidenceContext>(
    `/api/v1/chat/evidence/${encodeURIComponent(evidenceId)}`,
  )
    .then((result) => {
      setCachedEvidence(evidenceId, result)
      return result
    })
    .finally(() => {
      if (key) inFlightEvidence.delete(key)
    })

  if (key) inFlightEvidence.set(key, req)
  return req
}

export async function prefetchEvidenceChunks(chunks?: EvidenceRef[] | null): Promise<void> {
  if (!chunks?.length) return
  const seenKeys = new Set<string>()
  const tasks: Promise<unknown>[] = []
  for (const chunk of chunks) {
    const eid = chunk?.evidence_id
    if (!eid) continue
    const key = getEvidenceCacheKey(eid)
    if (!key || seenKeys.has(key) || evidenceCache.has(key) || inFlightEvidence.has(key)) continue
    seenKeys.add(key)
    tasks.push(fetchEvidenceOnce(eid))
  }
  if (tasks.length > 0) {
    await Promise.allSettled(tasks)
  }
}

export function SourcesDrawer({ open, onClose, citationValue, focusNumber, answerText }: { open: boolean; onClose: () => void; citationValue?: CitationData | string[] | null; focusNumber?: number | null; answerText?: string | null }) {
  const data = useMemo(() => normalizeCitationData(citationValue), [citationValue])
  // Only sources the final answer cites are listed; the full evidence list stays saved with the message.
  const cited = useMemo(() => citedNumbers(answerText), [answerText])
  const isCited = (number?: number | null) => number != null && (cited === null || cited.has(number))
  const [selected, setSelected] = useState<EvidenceRef | null>(null)
  const [context, setContext] = useState<EvidenceContext | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const requestSeqRef = useRef(0)

  useEffect(() => {
    if (!open) {
      requestSeqRef.current += 1
      setSelected(null); setContext(null); setError(''); setLoading(false)
      return
    }
    void prefetchEvidenceChunks(data.evidence_chunks)
    const match = focusNumber
      ? data.evidence_chunks.find((item) => item.anchor === focusNumber)
      : data.evidence_chunks.find((item) => isCited(item.anchor))
    if (match) void selectEvidence(match)
    return () => {
      requestSeqRef.current += 1
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, focusNumber, data, cited])

  async function selectEvidence(item: EvidenceRef) {
    const seq = ++requestSeqRef.current
    setSelected(item)
    setError('')

    const cached = getCachedEvidence(item.evidence_id)
    if (cached) {
      setContext(cached)
      setLoading(false)
      return
    }

    if (!item.evidence_id) {
      setContext(null)
      setLoading(false)
      return
    }

    setContext(null)
    setLoading(true)
    try {
      const result = await fetchEvidenceOnce(item.evidence_id)
      if (seq !== requestSeqRef.current) return
      setContext(result)
    } catch (err) {
      if (seq !== requestSeqRef.current) return
      setError(err instanceof Error ? err.message : 'Could not load source context.')
    } finally {
      if (seq === requestSeqRef.current) {
        setLoading(false)
      }
    }
  }

  if (!open) return null
  const entries = data.citations.map((citation, index) => {
    const label = data.citation_map[String(index + 1)] || citation
    const urlMatch = label.match(/https?:\/\/[^\s]+/)
    return { number: index + 1, citation: label, evidence: data.evidence_chunks.find((item) => item.anchor === index + 1), url: urlMatch?.[0].replace(/[),.;]+$/, '') }
  }).filter((entry) => isCited(entry.number))

  return <>
    <button className="drawer-scrim" onClick={onClose} aria-label="Close sources panel" />
    <aside className="sources-drawer" aria-label="Sources">
      <header className="drawer-header"><div><p className="eyebrow">ANSWER REFERENCES</p><h3>Sources</h3></div><button className="icon-button" onClick={onClose} aria-label="Close"><X size={18} /></button></header>
      <div className="drawer-body">
        {entries.length === 0 && <div className="empty-state compact"><BookOpen size={22} /><p>No source references were attached to this answer.</p></div>}
        <div className="source-list">{entries.map((entry) => entry.url && !entry.evidence ? <a key={entry.number} className="source-entry" href={entry.url} target="_blank" rel="noreferrer">
          <span className="source-number">{entry.number}</span><span className="source-entry-copy"><strong>{entry.citation || `Source ${entry.number}`}</strong><small>External reference · Opens in a new tab</small></span><ChevronRight size={16} />
        </a> : <button key={entry.number} className={`source-entry ${selected?.anchor === entry.number ? 'selected' : ''}`} onClick={() => {
          if (entry.evidence) void selectEvidence(entry.evidence)
          else {
            requestSeqRef.current += 1
            setContext(null); setError(''); setLoading(false)
            setSelected({ anchor: entry.number, evidence_id: '', citation: entry.citation, section: 'Reference cited in conversation' })
          }
        }}>
          <span className="source-number">{entry.number}</span><span className="source-entry-copy"><strong>{entry.citation || `Source ${entry.number}`}</strong><small>{entry.evidence?.section || 'Reference cited in conversation'}</small></span><ChevronRight size={16} />
        </button>)}</div>
        {selected && <section className="evidence-panel">
          <div className="evidence-panel-header">
            <div className="evidence-panel-title">
              <FileText size={16} />
              <span>{context?.target.title || cleanDocTitle(selected.citation)}</span>
            </div>
            <div className="evidence-meta-badges">
              {context?.target.filename && (
                <div className="evidence-file-pill" title={context.target.filename}>
                  <span className="section-label">File</span>
                  <code>{context.target.filename}</code>
                </div>
              )}
              {(context?.target.section || (selected.section && selected.section !== cleanDocTitle(selected.citation))) && (
                <div className="evidence-section-subtitle">
                  <span className="section-label">Section</span>
                  <span>{context?.target.section || selected.section}</span>
                </div>
              )}
              {(context?.target.department || context?.target.version != null) && (
                <div className="evidence-section-subtitle">
                  <span>
                    {[context.target.department, context.target.version != null ? `v${context.target.version}` : null]
                      .filter(Boolean)
                      .join(' · ')}
                  </span>
                </div>
              )}
            </div>
          </div>
          {loading && <div className="loading-row"><LoaderCircle className="spin" size={17} /> Loading cited passage…</div>}
          {error && <p className="inline-error">{error}</p>}
          {context && <div className="evidence-stack">
            <div className="evidence-target"><small>PASSAGE CITED IN THE ANSWER</small><p>{context.target.text}</p></div>
          </div>}
          {!loading && !context && !error && (
            <div className="evidence-stack">
              <div className="evidence-target">
                <small>REFERENCED CITATION</small>
                <p>{selected.citation || selected.section || 'Source citation referenced in conversation.'}</p>
              </div>
            </div>
          )}
        </section>}
      </div>
      <footer className="drawer-footer">Showing only the verified passage cited in this answer. Access is checked again when opened.</footer>
    </aside>
  </>
}
