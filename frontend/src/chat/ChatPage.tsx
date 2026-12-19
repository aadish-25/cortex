import { memo, useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { announceConversationUpdated, cacheConversation, freshCachedConversation, parseServerTime } from './conversationCache'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ArrowUp, BookOpen, Brain, Check, CheckCircle2, ChevronDown, ChevronLeft, ChevronRight, Clock, Copy, ExternalLink, FileSearch, FileText, LoaderCircle, Mic, MoreHorizontal, Pencil, Plus, RefreshCw, Search, ShieldAlert, Square, ThumbsDown, ThumbsUp, X } from 'lucide-react'
import { joinTranscriptSegments, useSpeechRecognition } from '../hooks/useSpeechRecognition'
import { api, streamChat, type StreamEvent } from '../api/client'
import type { ChatMessage, CitationData, Conversation, Page } from '../api/types'
import { useAuth } from '../auth/AuthContext'
import { CitationMarkdown } from '../components/CitationMarkdown'
import CortexLogo from '../components/CortexLogo'
import { Modal } from '../components/Modal'
import { SourcesDrawer, prefetchEvidenceChunks } from '../components/SourcesDrawer'
import { DebugTracePanel, type TurnDebugData } from '../components/DebugTracePanel'
import { ThemeButton, useTheme } from '../components/ThemeToggle'
import { AdminNotificationBell } from '../admin/AdminNotificationBell'
import { safeRandomUUID } from '../lib/uuid'
import MentionTextarea, { type MentionTool } from '../components/MentionTextarea'

interface MemoryEventData {
  actions: string[]
  saved?: Array<{ memory_id: string; text: string; category: string }>
  updated?: Array<{ memory_id: string; text: string; category: string }>
  deleted_count?: number
  retrieved_count?: number
  rejected?: Array<{ content: string; reason: string }>
}

interface UIMessage extends ChatMessage {
  streaming?: boolean
  error?: string
  interrupted?: boolean
  steps?: Array<{ stage: string; message: string }>
  actionDraft?: any
  corpusGap?: any
  memoryEvent?: MemoryEventData
  debugTrace?: TurnDebugData
}

function greeting() {
  const hour = new Date().getHours()
  return hour < 12 ? 'Good morning' : hour < 17 ? 'Good afternoon' : 'Good evening'
}

function formatResponseDuration(ms?: number | null): string | null {
  if (ms == null || !Number.isFinite(ms) || ms < 0) return null
  if (ms < 1000) return `${Math.round(ms)}ms`
  if (ms < 10000) return `${(ms / 1000).toFixed(2)}s`
  return `${(ms / 1000).toFixed(1)}s`
}

function formatTimingBreakdown(totalMs?: number | null): string {
  const totalLabel = formatResponseDuration(totalMs)
  return totalLabel ? `Total: ${totalLabel}` : 'Response generation time'
}

function citationData(value?: CitationData | string[] | null): CitationData | null {
  if (!value) return null
  if (Array.isArray(value)) return { citations: value, citation_map: Object.fromEntries(value.map((item, index) => [String(index + 1), item])), evidence_chunks: [] }
  return value
}

function resolveMessageCitations(target: UIMessage, allMessages: UIMessage[]): CitationData | null {
  const direct = citationData(target.citations)
  if (direct && (direct.citations?.length || direct.evidence_chunks?.length || Object.keys(direct.citation_map || {}).length)) {
    return direct
  }
  // Only look at immediate parent if this is an explicit variant; do NOT bleed citations across unrelated turns
  if (target.parent_message_id) {
    const parent = allMessages.find((m) => m.id === target.parent_message_id)
    if (parent) {
      const parentData = citationData(parent.citations)
      if (parentData && (parentData.citations?.length || parentData.evidence_chunks?.length || Object.keys(parentData.citation_map || {}).length)) {
        return parentData
      }
    }
  }
  return direct
}

interface BranchNode {
  user: UIMessage
  userParentKey: string
  userEffectiveParentId: string | null
  userVariants: UIMessage[]
  userVariantPos: number
  assistants: UIMessage[]
  activeAssistant?: UIMessage
}

function buildActiveBranch(
  messages: UIMessage[],
  branchChoices: Record<string, string>,
): { nodes: BranchNode[]; standalone: UIMessage[]; leafMessageId: string | null } {
  const ordered = messages
    .map((msg, idx) => ({ msg, idx }))
    .sort((a, b) => {
      const ta = new Date(a.msg.created_at).getTime()
      const tb = new Date(b.msg.created_at).getTime()
      if (!Number.isNaN(ta) && !Number.isNaN(tb) && ta !== tb) return ta - tb
      return a.idx - b.idx
    })

  const effectiveParentByMsgId = new Map<string, string | null>()
  let rootFirstUserSeen = false
  let lastMainlineAssistantId: string | null = null

  for (const { msg } of ordered) {
    if (msg.sender === 'user') {
      let effParent: string | null = msg.parent_message_id ?? null
      if (!msg.parent_message_id) {
        if (!rootFirstUserSeen || (msg.variant_index || 1) > 1) {
          rootFirstUserSeen = true
          effParent = null
        } else {
          effParent = lastMainlineAssistantId
        }
      }
      effectiveParentByMsgId.set(msg.id, effParent)
    } else {
      effectiveParentByMsgId.set(msg.id, msg.parent_message_id ?? null)
      if ((msg.variant_index || 1) === 1 || lastMainlineAssistantId === null) {
        lastMainlineAssistantId = msg.id
      }
    }
  }

  const userChildren = new Map<string, UIMessage[]>()
  const assistantChildren = new Map<string, UIMessage[]>()
  const standaloneAssistants: UIMessage[] = []

  for (const { msg } of ordered) {
    if (msg.sender === 'user') {
      const pKey = effectiveParentByMsgId.get(msg.id) ?? '__ROOT__'
      const list = userChildren.get(pKey) || []
      list.push(msg)
      userChildren.set(pKey, list)
    } else if (msg.parent_message_id) {
      const list = assistantChildren.get(msg.parent_message_id) || []
      list.push(msg)
      assistantChildren.set(msg.parent_message_id, list)
    } else {
      standaloneAssistants.push(msg)
    }
  }

  const sortByVariant = (list: UIMessage[]) => {
    list.sort((a, b) => {
      const va = a.variant_index || 1
      const vb = b.variant_index || 1
      if (va !== vb) return va - vb
      return new Date(a.created_at).getTime() - new Date(b.created_at).getTime()
    })
  }
  userChildren.forEach(sortByVariant)
  assistantChildren.forEach(sortByVariant)

  const nodes: BranchNode[] = []
  const visited = new Set<string>()
  let cursorKey = '__ROOT__'
  let leafMessageId: string | null = null

  while (true) {
    const userVars = userChildren.get(cursorKey)
    if (!userVars || userVars.length === 0) break

    const chosenUserId = branchChoices[cursorKey]
    let userPos = chosenUserId ? userVars.findIndex((u) => u.id === chosenUserId) : -1
    if (userPos < 0) userPos = userVars.length - 1
    const activeUser = userVars[userPos]
    if (!activeUser || visited.has(activeUser.id)) break
    visited.add(activeUser.id)

    const asstVars = assistantChildren.get(activeUser.id) || []
    let activeAsst: UIMessage | undefined
    if (asstVars.length > 0) {
      const chosenAsstId = branchChoices[activeUser.id]
      let asstPos = chosenAsstId ? asstVars.findIndex((a) => a.id === chosenAsstId) : -1
      if (asstPos < 0) asstPos = asstVars.length - 1
      activeAsst = asstVars[asstPos]
    }

    nodes.push({
      user: activeUser,
      userParentKey: cursorKey,
      userEffectiveParentId: effectiveParentByMsgId.get(activeUser.id) ?? null,
      userVariants: userVars,
      userVariantPos: userPos,
      assistants: asstVars,
      activeAssistant: activeAsst,
    })

    if (!activeAsst || visited.has(activeAsst.id)) {
      leafMessageId = activeUser.id
      break
    }
    visited.add(activeAsst.id)
    leafMessageId = activeAsst.id
    cursorKey = activeAsst.id
  }

  return {
    nodes,
    standalone: nodes.length === 0 ? standaloneAssistants : [],
    leafMessageId,
  }
}

function formatElapsed(seconds: number) {
  if (seconds < 60) return `${seconds}s`
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${mins}m ${secs}s`
}

function CompactingTrace() {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const startedAt = Date.now()
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - startedAt) / 1000))
    }, 1000)
    return () => window.clearInterval(timer)
  }, [])
  return (
    <div className="execution-trace compacting-trace" role="status" aria-live="polite">
      <span className="compacting-shimmer">Compacting</span>
      <span className="compacting-sep">·</span>
      <span className="compacting-elapsed">{formatElapsed(elapsed)}</span>
    </div>
  )
}

const FEEDBACK_CATEGORIES = [
  { id: 'VISUAL_BROKEN', label: 'Visual is unhelpful or broken' },
  { id: 'INCORRECT_INCOMPLETE', label: 'Incorrect or incomplete' },
  { id: 'NOT_WHAT_ASKED', label: 'Not what I asked for' },
  { id: 'SLOW_BUGGY', label: 'Slow or buggy' },
  { id: 'STYLE_TONE', label: 'Style or tone' },
  { id: 'SAFETY_LEGAL', label: 'Safety or legal concern' },
  { id: 'OTHER', label: 'Other' },
]

function formatMessageTime(createdAt?: string | Date): string {
  if (!createdAt) return 'Today'
  const date = new Date(createdAt)
  const isToday = new Date().toDateString() === date.toDateString()
  const timeStr = date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
  return isToday ? `Today, ${timeStr}` : `${date.toLocaleDateString([], { month: 'short', day: 'numeric' })}, ${timeStr}`
}

/** The backend's fixed reply when the documents hold nothing usable (retrieval_service.FALLBACK_STRING). */
const NOT_FOUND_REPLY = "I couldn't find verified information in the documents you have access to."

const AssistantMessage = memo(function AssistantMessage({ message, variants, allMessages, onOpenSources, onRegenerate, onFeedback, onSelectVariant, onSearchWeb, feedbackState, busy }: {
  message: UIMessage
  variants: UIMessage[]
  allMessages: UIMessage[]
  onOpenSources: (message: UIMessage, number?: number, customData?: CitationData | null) => void
  onRegenerate: (message: UIMessage, customInstruction?: string) => void
  onFeedback: (message: UIMessage, positive: boolean) => void
  onSelectVariant?: (variantId: string) => void
  /** Only on the latest answer: offers a web search when the documents found nothing. */
  onSearchWeb?: () => void
  feedbackState?: Record<string, { positive: boolean; category?: string; comment?: string }>
  busy: boolean
}) {
  const { user } = useAuth()
  const [menuOpen, setMenuOpen] = useState(false)
  const [submenuOpen, setSubmenuOpen] = useState(false)
  const [customInstruction, setCustomInstruction] = useState('')
  const allVariants = variants.length ? variants : [message]
  const resolvedVariantIndex = Math.max(0, allVariants.findIndex((item) => item.id === message.id))
  const active = allVariants[resolvedVariantIndex] || message
  const sources = resolveMessageCitations(active, allMessages)
  const currentFeedback = feedbackState?.[active.id]
  const hasSources = Boolean(sources?.citations?.length || sources?.evidence_chunks?.length || Object.keys(sources?.citation_map || {}).length)
  const latestStep = active.steps && active.steps.length > 0 ? active.steps[active.steps.length - 1] : null
  const isCompacting = Boolean(active.streaming && latestStep?.stage === 'compacting')
  const durationLabel = formatResponseDuration(active.latency_ms)
  const durationTooltip = formatTimingBreakdown(active.latency_ms)

  return <article className="assistant-message">
    <div className="assistant-avatar"><CortexLogo size={27} /></div>
    <div className="assistant-message-content">
      <div className="assistant-author-row"><strong>Cortex</strong><span className="assistant-meta">{isCompacting ? 'Compacting' : active.streaming ? 'Working' : active.interrupted ? 'Partial response' : 'Answer'}</span></div>
      {latestStep && active.streaming && (
        isCompacting
          ? <CompactingTrace />
          : <div className="execution-trace"><span className="trace-pulse" />{latestStep.message}</div>
      )}
      {active.content ? <CitationMarkdown content={active.content} onOpenSource={(number) => onOpenSources(active, number, sources)} /> : active.streaming ? <div className="typing-indicator"><i /><i /><i /></div> : null}
      {active.memoryEvent && <MemoryEventCard event={active.memoryEvent} />}
      {active.corpusGap && <div className="corpus-gap-card"><ShieldAlert size={17} /><div><strong>Knowledge gap detected</strong><p>{active.corpusGap.message}</p><small>Confidence: {active.corpusGap.confidence} · Score: {active.corpusGap.top_reranker_score ?? '—'}</small></div></div>}
      {active.actionDraft && <ActionDraftCard draft={active.actionDraft} />}
      {active.error && <div className="inline-error">{active.error}</div>}
      {onSearchWeb && !active.streaming && active.content.startsWith(NOT_FOUND_REPLY) && (
        <button type="button" className="search-web-offer" disabled={busy} onClick={onSearchWeb}><Search size={14} /> Search the web</button>
      )}
      {active.interrupted && <div className="partial-note">This response was interrupted. The partial answer has been saved.</div>}
      {active.debugTrace && <DebugTracePanel trace={active.debugTrace} />}
      {!active.streaming && <div className="message-toolbar">
        <div className="message-toolbar-left">
          <button className={`message-action like-btn ${currentFeedback?.positive === true ? 'active' : ''}`} onClick={() => onFeedback(active, true)} title={currentFeedback?.positive === true ? 'Undo helpful' : 'Helpful'} aria-label="Helpful"><ThumbsUp size={14} /></button>
          <button className={`message-action dislike-btn ${currentFeedback?.positive === false ? 'active' : ''}`} onClick={() => onFeedback(active, false)} title={currentFeedback?.positive === false ? 'Edit feedback' : 'Not helpful'} aria-label="Not helpful"><ThumbsDown size={14} /></button>
          <button className="message-action" onClick={() => void navigator.clipboard?.writeText(active.content)} title="Copy answer"><Copy size={14} /></button>
          <div className="message-menu-wrap">
            <button className="message-action" onClick={() => { setMenuOpen((value) => !value); setSubmenuOpen(false) }} aria-label="More answer actions"><MoreHorizontal size={17} /></button>
            {menuOpen && <><button className="menu-dismiss" onClick={() => { setMenuOpen(false); setSubmenuOpen(false) }} aria-label="Close actions" /><div className="message-menu chatgpt-popover">
              <div className="message-menu-time">{formatMessageTime(active.created_at)}</div>
              <div className="menu-item-with-submenu" onMouseEnter={() => setSubmenuOpen(true)}>
                <button
                  type="button"
                  className={`menu-item has-arrow ${submenuOpen ? 'active' : ''}`}
                  onClick={() => setSubmenuOpen((v) => !v)}
                >
                  <span className="menu-item-left"><RefreshCw size={14} /> Regenerate response</span>
                  <ChevronRight size={14} className="menu-chevron" />
                </button>
                {submenuOpen && (
                  <div className="message-submenu">
                    <div className="regenerate-input-wrap">
                      <input
                        type="text"
                        className="regenerate-input"
                        placeholder="Ask to change response"
                        value={customInstruction}
                        onChange={(e) => setCustomInstruction(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && !e.shiftKey) {
                            e.preventDefault()
                            if (customInstruction.trim() && !busy) {
                              onRegenerate(active, customInstruction.trim())
                              setMenuOpen(false)
                              setSubmenuOpen(false)
                              setCustomInstruction('')
                            }
                          }
                        }}
                        autoFocus
                      />
                      <button
                        type="button"
                        className="regenerate-submit-btn"
                        disabled={!customInstruction.trim() || busy}
                        onClick={() => {
                          if (customInstruction.trim() && !busy) {
                            onRegenerate(active, customInstruction.trim())
                            setMenuOpen(false)
                            setSubmenuOpen(false)
                            setCustomInstruction('')
                          }
                        }}
                        title="Submit change request"
                      >
                        <ArrowUp size={12} />
                      </button>
                    </div>
                    <hr className="menu-divider" />
                    <button
                      type="button"
                      className="menu-item"
                      disabled={busy}
                      onClick={() => {
                        onRegenerate(active)
                        setMenuOpen(false)
                        setSubmenuOpen(false)
                      }}
                    >
                      <span className="menu-item-left"><RefreshCw size={14} /> Try again</span>
                    </button>
                  </div>
                )}
              </div>
              <button
                type="button"
                className="menu-item"
                disabled={!hasSources}
                onClick={() => {
                  onOpenSources(active, undefined, sources)
                  setMenuOpen(false)
                  setSubmenuOpen(false)
                }}
              >
                <span className="menu-item-left"><FileSearch size={14} /> View sources</span>
              </button>
            </div></>}
          </div>
          {allVariants.length > 1 && (
            <div className="variant-switcher">
              <button
                type="button"
                className="message-action"
                disabled={resolvedVariantIndex <= 0 || busy}
                onClick={() => {
                  const prevVariant = allVariants[resolvedVariantIndex - 1]
                  if (prevVariant) onSelectVariant?.(prevVariant.id)
                }}
                aria-label="Previous response version"
              >
                <ChevronLeft size={14} />
              </button>
              <span>{resolvedVariantIndex + 1} / {allVariants.length}</span>
              <button
                type="button"
                className="message-action"
                disabled={resolvedVariantIndex >= allVariants.length - 1 || busy}
                onClick={() => {
                  const nextVariant = allVariants[resolvedVariantIndex + 1]
                  if (nextVariant) onSelectVariant?.(nextVariant.id)
                }}
                aria-label="Next response version"
              >
                <ChevronRight size={14} />
              </button>
            </div>
          )}
        </div>
        {durationLabel && (
          <span className="response-timing" title={durationTooltip} aria-label={`Response time ${durationLabel}`}>
            <Clock size={11} />
            <span>{durationLabel}</span>
          </span>
        )}
      </div>}
    </div>
  </article>
})

function MemoryEventCard({ event }: { event: MemoryEventData }) {
  const parts: string[] = []
  if (event.saved?.length) parts.push(`Saved ${event.saved.length}`)
  if (event.updated?.length) parts.push(`Updated ${event.updated.length}`)
  if (event.deleted_count) parts.push(`Deleted ${event.deleted_count}`)
  if (event.rejected?.length) parts.push(`Blocked ${event.rejected.length} (privacy policy)`)
  if (!parts.length && event.retrieved_count !== undefined) parts.push(`Retrieved ${event.retrieved_count}`)
  if (!parts.length) return null

  return (
    <div className="memory-event-card">
      <Brain size={15} />
      <div className="memory-event-copy">
        <strong>Memory updated</strong>
        <span>{parts.join(' · ')}</span>
      </div>
      <Link className="text-link" to="/memories">Manage</Link>
    </div>
  )
}

function ActionDraftCard({ draft }: { draft: any }) {
  const { user } = useAuth()
  const [currentDraft, setCurrentDraft] = useState(draft)
  const [status, setStatus] = useState<string>(draft.status || 'PENDING')
  const [confirmedData, setConfirmedData] = useState<{ ticket_id?: string; status?: string; jira_key?: string | null; jira_url?: string | null } | null>(
    draft.jira_key || draft.status === 'CONFIRMED'
      ? { jira_key: draft.jira_key || null, jira_url: draft.jira_url || null, status: draft.status }
      : null
  )

  // Countdown timer hook (15-min TTL)
  const [secondsLeft, setSecondsLeft] = useState<number>(() => {
    if (currentDraft.expires_at) {
      const exp = new Date(currentDraft.expires_at).getTime()
      const now = Date.now()
      return Math.max(0, Math.floor((exp - now) / 1000))
    }
    return currentDraft.ttl_seconds_remaining ?? 900
  })

  const isConfirmed = status === 'CONFIRMED' || status === 'COMMITTED' || status === 'CREATED' || Boolean(confirmedData?.jira_key)

  useEffect(() => {
    if (isConfirmed || status === 'DISCARDED' || status === 'SUBMITTING' || secondsLeft <= 0) return
    const interval = setInterval(() => {
      setSecondsLeft((prev) => {
        if (prev <= 1) {
          clearInterval(interval)
          setStatus('EXPIRED')
          return 0
        }
        return prev - 1
      })
    }, 1000)
    return () => clearInterval(interval)
  }, [isConfirmed, status, secondsLeft])

  const formatTimer = (sec: number) => {
    const m = Math.floor(sec / 60)
    const s = sec % 60
    return `${m}:${s < 10 ? '0' : ''}${s}`
  }

  // Modals: Review/Edit Modal & View Confirmed Ticket Modal
  const [isReviewOpen, setIsReviewOpen] = useState(false)
  const [isViewOpen, setIsViewOpen] = useState(false)

  // Editable fields in Review Modal
  const [editTitle, setEditTitle] = useState(currentDraft.title || '')
  const [editDescription, setEditDescription] = useState(currentDraft.description || '')
  const [editPriority, setEditPriority] = useState(currentDraft.priority || 'MEDIUM')
  const [editNotes, setEditNotes] = useState(currentDraft.domain_fields?.notes || '')
  // Set when Cortex couldn't tell the department's Jira space: the user picks one of Jira's real spaces.
  const spaceChoices: Array<{ key: string; name: string }> = currentDraft.space_choices || []
  const [editSpace, setEditSpace] = useState(currentDraft.project_key || '')
  const [submitting, setSubmitting] = useState(false)
  const [reviewError, setReviewError] = useState('')

  function openReviewModal() {
    setEditTitle(currentDraft.title || '')
    setEditDescription(currentDraft.description || '')
    setEditPriority(currentDraft.priority || 'MEDIUM')
    setEditNotes(currentDraft.domain_fields?.notes || '')
    setEditSpace(currentDraft.project_key || '')
    setReviewError('')
    setIsReviewOpen(true)
  }

  function closeReviewModal() {
    setIsReviewOpen(false)
    setEditTitle(currentDraft.title || '')
    setEditDescription(currentDraft.description || '')
    setEditPriority(currentDraft.priority || 'MEDIUM')
    setEditNotes(currentDraft.domain_fields?.notes || '')
    setReviewError('')
  }

  async function handleConfirmSubmit(e?: FormEvent) {
    if (e) e.preventDefault()
    const nextTitle = editTitle.trim()
    const nextDescription = editDescription.trim()
    const nextPriority = editPriority
    const nextNotes = editNotes.trim()
    const nextSpace = editSpace.trim()
    if (!nextTitle || !nextDescription) return
    if (spaceChoices.length > 0 && !nextSpace) {
      setReviewError('Pick the Jira space for this ticket.')
      return
    }

    setIsReviewOpen(false)
    setStatus('SUBMITTING')
    setSubmitting(true)
    setReviewError('')
    try {
      // 1. If fields were edited, update draft first
      if (
        nextTitle !== (currentDraft.title || '') ||
        nextDescription !== (currentDraft.description || '') ||
        nextPriority !== (currentDraft.priority || 'MEDIUM') ||
        nextNotes !== (currentDraft.domain_fields?.notes || '') ||
        nextSpace !== (currentDraft.project_key || '')
      ) {
        const updated = await api<any>(`/api/v1/actions/${currentDraft.draft_id}`, {
          method: 'PATCH',
          body: JSON.stringify({
            title: nextTitle,
            description: nextDescription,
            priority: nextPriority,
            domain_fields: nextNotes ? { notes: nextNotes } : {},
            ...(nextSpace && nextSpace !== (currentDraft.project_key || '') ? { project_key: nextSpace } : {}),
          }),
        })
        setCurrentDraft((prev: any) => ({ ...prev, ...updated }))
      }

      // 2. Confirm and dispatch to Jira
      const result = await api<any>(`/api/v1/actions/${currentDraft.draft_id}/confirm`, { method: 'POST' })
      setStatus('CONFIRMED')
      setConfirmedData({
        ticket_id: result.ticket_id,
        status: result.status,
        jira_key: result.jira_key || null,
        jira_url: result.jira_url || null,
      })
    } catch (err) {
      setStatus('PENDING')
      setReviewError(err instanceof Error ? err.message : 'Could not submit Jira ticket.')
    } finally {
      setSubmitting(false)
    }
  }

  async function handleDiscardDraft() {
    setSubmitting(true)
    setReviewError('')
    try {
      await api<any>(`/api/v1/actions/${currentDraft.draft_id}/discard`, { method: 'POST' })
      setStatus('DISCARDED')
      setIsReviewOpen(false)
    } catch (err) {
      setReviewError(err instanceof Error ? err.message : 'Could not discard draft.')
    } finally {
      setSubmitting(false)
    }
  }

  const assignedKey = confirmedData?.jira_key || currentDraft.jira_key || null
  const isOutboxQueued = confirmedData?.status === 'OUTBOX_PENDING' || (isConfirmed && !assignedKey)

  return (
    <div className="action-draft-card">
      <div className="action-draft-heading">
        <div className="action-draft-badge-row">
          <span className="action-draft-icon">
            <FileText size={15} />
          </span>
          <div className="action-draft-meta-tags">
            <span className="workflow-tag">PROPOSED JIRA WORKFLOW</span>
            <span className="project-key-tag">[{currentDraft.project_key || 'space to pick'}]</span>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span className={`priority-tag ${String(currentDraft.priority || 'MEDIUM').toLowerCase()}`}>
            {currentDraft.priority || 'MEDIUM'}
          </span>
          <span className={`status-pill ${isConfirmed ? 'active' : status === 'SUBMITTING' ? 'submitting' : status === 'DISCARDED' ? 'inactive' : status === 'EXPIRED' ? 'inactive' : 'pending'}`}>
            {isConfirmed ? 'CONFIRMED' : status === 'SUBMITTING' ? 'SUBMITTING' : status}
          </span>
        </div>
      </div>

      <div className="action-draft-content">
        <h4 className="ticket-title">{currentDraft.title || 'Official Ticket Request'}</h4>
        <div className="ticket-meta-pills">
          <span><strong>Department:</strong> {currentDraft.department || 'Engineering'}</span>
          <span><strong>Category:</strong> {currentDraft.taxonomy_tier || 'Service Request'}</span>
          <span><strong>Requester:</strong> {user?.name || 'Employee'}</span>
        </div>
        <p className="ticket-description">{currentDraft.description || 'No description provided.'}</p>
        {Boolean(currentDraft.routing_note) && <p className="ticket-routing-note">{currentDraft.routing_note}</p>}
        {Boolean(currentDraft.domain_fields?.notes) && (
          <div className="ticket-notes-box">
            <small>ATTACHED NOTES / DETAILS:</small>
            <p>{currentDraft.domain_fields.notes}</p>
          </div>
        )}
        {reviewError && !isReviewOpen && <div className="inline-error" style={{ marginTop: 8 }}>{reviewError}</div>}
      </div>

      {isConfirmed ? (
        <div className="ticket-confirmed-box">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <CheckCircle2 size={22} color={isOutboxQueued ? 'var(--warning)' : 'var(--success)'} style={{ flexShrink: 0 }} />
            <div>
              <strong style={{ fontSize: 13, color: 'var(--text)' }}>
                {assignedKey ? 'Ticket Created Successfully' : 'Ticket Queued in Outbox'}
              </strong>
              <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 2 }}>
                {assignedKey ? (
                  <>Your ticket has been successfully raised. Please note that your ticket ID is <strong className="jira-key-badge">{assignedKey}</strong>.</>
                ) : (
                  <>Your ticket request has been persisted and queued for automatic Jira Cloud dispatch.</>
                )}
              </div>
            </div>
          </div>
          <button
            type="button"
            className="primary-button compact-button"
            style={{ fontSize: 11, height: 28, padding: '0 12px', flexShrink: 0 }}
            onClick={() => setIsViewOpen(true)}
          >
            View ticket
          </button>
        </div>
      ) : status === 'SUBMITTING' ? (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            padding: '12px 14px',
            background: 'var(--primary-soft)',
            border: '1px solid var(--primary-line)',
            borderRadius: 8,
            marginTop: 10,
          }}
          role="status"
          aria-live="polite"
        >
          <LoaderCircle size={18} className="spin" style={{ color: 'var(--primary)', flexShrink: 0 }} />
          <div>
            <strong style={{ fontSize: 13, color: 'var(--text)' }}>Raising Jira ticket…</strong>
            <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 2 }}>
              Submitting your ticket request. This will update automatically once complete.
            </div>
          </div>
        </div>
      ) : status === 'DISCARDED' ? (
        <div className="ticket-discarded-box">
          <small>This draft was discarded and not submitted to Jira.</small>
        </div>
      ) : status === 'EXPIRED' ? (
        <div className="ticket-discarded-box">
          <small>This draft has expired (15-minute TTL exceeded). Please request a new ticket.</small>
        </div>
      ) : (
        <div className="action-draft-actions">
          <div className="action-draft-timer">
            <Clock size={12} />
            <span>Expires in {formatTimer(secondsLeft)}</span>
          </div>
          <button
            type="button"
            className="primary-button compact-button"
            disabled={secondsLeft <= 0 || submitting}
            onClick={openReviewModal}
          >
            <FileText size={12} /> Review draft
          </button>
        </div>
      )}

      {/* 1. Review & Submit Modal */}
      {isReviewOpen && (
        <Modal title="Review & Submit Jira Ticket" onClose={closeReviewModal} wide>
          <form className="stack-form" onSubmit={handleConfirmSubmit}>
            <div style={{ padding: '10px 14px', background: 'var(--surface-soft)', border: '1px solid var(--border)', borderRadius: 8, display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 10, fontSize: 11 }}>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>TARGET KEY</small><strong>Jira-[{editSpace || '?'}]-PENDING</strong></div>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>PROJECT SPACE</small><strong>[{editSpace || '?'}]</strong></div>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>DEPARTMENT</small><strong>{currentDraft.department || 'Engineering'}</strong></div>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>REQUESTER</small><strong>{user?.name}</strong></div>
            </div>

            {spaceChoices.length > 0 && (
              <label style={{ marginTop: 10 }}>
                Jira space *
                <select value={editSpace} onChange={(e) => setEditSpace(e.target.value)} required>
                  <option value="">Pick the space this ticket belongs in</option>
                  {spaceChoices.map((space) => (
                    <option key={space.key} value={space.key}>{space.name ? `${space.name} (${space.key})` : space.key}</option>
                  ))}
                </select>
              </label>
            )}

            <label style={{ marginTop: 10 }}>
              Summary / Title *
              <input
                value={editTitle}
                onChange={(e) => setEditTitle(e.target.value)}
                placeholder="Brief summary of the issue or request"
                required
              />
            </label>

            <label>
              Priority
              <select value={editPriority} onChange={(e) => setEditPriority(e.target.value)}>
                <option value="LOW">Low</option>
                <option value="MEDIUM">Medium</option>
                <option value="HIGH">High</option>
                <option value="CRITICAL">Critical</option>
              </select>
            </label>

            <label>
              Detailed Description *
              <textarea
                value={editDescription}
                onChange={(e) => setEditDescription(e.target.value)}
                rows={5}
                placeholder="Detailed explanation, impact, steps to reproduce, or justification"
                required
              />
            </label>

            <label>
              Additional Information / Attachment Notes (Optional)
              <input
                value={editNotes}
                onChange={(e) => setEditNotes(e.target.value)}
                placeholder="e.g. Receipt image link, serial number, cost center"
              />
            </label>

            {reviewError && <div className="inline-error">{reviewError}</div>}

            <div className="modal-actions" style={{ marginTop: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <button
                type="button"
                className="secondary-button"
                style={{ color: 'var(--danger)', borderColor: 'var(--danger-soft)' }}
                onClick={() => void handleDiscardDraft()}
                disabled={submitting}
              >
                Discard Draft
              </button>
              <div style={{ display: 'flex', gap: 8 }}>
                <button type="button" className="secondary-button" onClick={closeReviewModal} disabled={submitting}>
                  Cancel
                </button>
                <button type="submit" className="primary-button" disabled={submitting || !editTitle.trim() || !editDescription.trim()}>
                  {submitting ? 'Submitting to Jira…' : 'Confirm & Submit Ticket'}
                </button>
              </div>
            </div>
          </form>
        </Modal>
      )}

      {/* 2. View Confirmed Ticket Modal */}
      {isViewOpen && (
        <Modal title={`Ticket Details — ${assignedKey || 'Queued (Outbox Pending)'}`} onClose={() => setIsViewOpen(false)} wide>
          <div className="stack-form">
            <div style={{ padding: '12px 14px', background: 'var(--surface-soft)', border: '1px solid var(--border)', borderRadius: 8, display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 10, fontSize: 11 }}>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>TICKET ID</small><strong className="jira-key-badge">{assignedKey || 'Pending Jira'}</strong></div>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>STATUS</small><strong style={{ color: assignedKey ? 'var(--success)' : 'var(--warning)' }}>{assignedKey ? 'CREATED (Active)' : 'OUTBOX_PENDING'}</strong></div>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>PRIORITY</small><strong>{currentDraft.priority || 'MEDIUM'}</strong></div>
              <div><small style={{ color: 'var(--muted)', display: 'block' }}>DEPARTMENT</small><strong>{currentDraft.department || 'Engineering'}</strong></div>
            </div>

            <div style={{ marginTop: 10 }}>
              <small style={{ color: 'var(--muted)', display: 'block', marginBottom: 4, fontSize: 11, fontWeight: 700 }}>SUMMARY</small>
              <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--text)', padding: '8px 12px', background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 6 }}>
                {currentDraft.title}
              </div>
            </div>

            <div>
              <small style={{ color: 'var(--muted)', display: 'block', marginBottom: 4, fontSize: 11, fontWeight: 700 }}>DESCRIPTION</small>
              <div style={{ fontSize: 12, lineHeight: 1.6, color: 'var(--text)', padding: '10px 12px', background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 6, whiteSpace: 'pre-wrap' }}>
                {currentDraft.description}
              </div>
            </div>

            {Boolean(currentDraft.domain_fields?.notes) && (
              <div>
                <small style={{ color: 'var(--muted)', display: 'block', marginBottom: 4, fontSize: 11, fontWeight: 700 }}>ATTACHED NOTES & ASSETS</small>
                <div style={{ fontSize: 12, color: 'var(--text)', padding: '8px 12px', background: 'var(--surface-soft)', border: '1px solid var(--border)', borderRadius: 6 }}>
                  {currentDraft.domain_fields?.notes}
                </div>
              </div>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, fontSize: 11, color: 'var(--muted)' }}>
              <div><strong>Requester:</strong> {user?.name} ({user?.email})</div>
              <div><strong>Category:</strong> {currentDraft.taxonomy_tier || 'Service Request'}</div>
            </div>

            <div className="modal-actions" style={{ marginTop: 16, display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              {confirmedData?.jira_url && (
                <a
                  href={confirmedData.jira_url}
                  target="_blank"
                  rel="noreferrer"
                  className="secondary-button"
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
                >
                  Open in Jira Cloud <ExternalLink size={12} />
                </a>
              )}
              <button type="button" className="primary-button" onClick={() => setIsViewOpen(false)}>
                Close
              </button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  )
}

// The model list and the @connector list rarely change: fetched once per few minutes, not on every
// chat page mount.
const STATIC_LIST_TTL_MS = 5 * 60 * 1000
const staticListCache = new Map<string, { at: number; promise: Promise<unknown> }>()
function cachedGet<T>(path: string, userId: string | undefined): Promise<T> {
  // Per user: what is offered depends on the signed-in user's role and department
  const key = `${userId ?? ''}|${path}`
  const hit = staticListCache.get(key)
  if (hit && Date.now() - hit.at < STATIC_LIST_TTL_MS) return hit.promise as Promise<T>
  const promise = api<T>(path)
  staticListCache.set(key, { at: Date.now(), promise })
  promise.catch(() => staticListCache.delete(key))
  return promise
}

/** Saved-message fields a 'done' or 'interrupted' event carries (server timestamp, branch link, variant). */
function savedMessageFields(data: any): Partial<UIMessage> {
  const out: Partial<UIMessage> = {}
  if (typeof data?.created_at === 'string') out.created_at = data.created_at
  if (typeof data?.variant_index === 'number') out.variant_index = data.variant_index
  if (typeof data?.parent_message_id === 'string') out.parent_message_id = data.parent_message_id
  return out
}

export function ChatPage() {
  const { conversationId } = useParams()
  const navigate = useNavigate()
  const { user, signOut } = useAuth()
  const { theme, toggleTheme } = useTheme()
  const [messages, setMessages] = useState<UIMessage[]>([])
  const [branchChoices, setBranchChoices] = useState<Record<string, string>>({})
  const [editingUserId, setEditingUserId] = useState<string | null>(null)
  const [editDraftText, setEditDraftText] = useState('')
  const [input, setInput] = useState('')
  const [loadingHistory, setLoadingHistory] = useState(false)
  const [historyPage, setHistoryPage] = useState(1)
  const [historyPages, setHistoryPages] = useState(1)
  const [isStreaming, setIsStreaming] = useState(false)
  const [selectedModel, setSelectedModel] = useState('')
  const [mentionTools, setMentionTools] = useState<MentionTool[]>([])
  const [models, setModels] = useState<Array<{ id: string; name: string; provider: string; badge: string }>>([])
  const [sourceMessage, setSourceMessage] = useState<UIMessage | null>(null)
  const [sourceNumber, setSourceNumber] = useState<number | null>(null)
  const [sourceData, setSourceData] = useState<CitationData | null>(null)
  const [toast, setToast] = useState('')
  const speech = useSpeechRecognition({
    onFinalTranscript: (transcript) => {
      setInput((prev) => joinTranscriptSegments(prev, transcript))
    },
    onError: (message) => {
      setToast(message)
    },
  })
  const composerValue = speech.isListening && speech.interimTranscript
    ? joinTranscriptSegments(input, speech.interimTranscript)
    : input

  useEffect(() => {
    speech.cancelListening()
  }, [conversationId, speech.cancelListening])
  useEffect(() => {
    if (toast) {
      const timer = setTimeout(() => setToast(''), 3500)
      return () => clearTimeout(timer)
    }
  }, [toast])
  const [feedbackState, setFeedbackState] = useState<Record<string, { positive: boolean; category?: string; comment?: string }>>({})
  const [dislikeModalTarget, setDislikeModalTarget] = useState<UIMessage | null>(null)
  const [dislikeCategory, setDislikeCategory] = useState<string>('')
  const [dislikeComment, setDislikeComment] = useState<string>('')
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false)
  const [showModelPicker, setShowModelPicker] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const activeAssistantIdRef = useRef<string | null>(null)
  const activeConvIdRef = useRef<string | null>(null)
  const streamStartedAtRef = useRef<Record<string, number>>({})
  const tokenBufferRef = useRef<{ assistantId: string; text: string } | null>(null)
  const rafIdRef = useRef<number | null>(null)

  const selectBranchVariant = useCallback((parentKey: string, variantId: string) => {
    setBranchChoices((current) => ({ ...current, [parentKey]: variantId }))
  }, [])

  const flushBufferedTokens = useCallback(() => {
    if (rafIdRef.current !== null) {
      window.cancelAnimationFrame(rafIdRef.current)
      rafIdRef.current = null
    }
    const pending = tokenBufferRef.current
    if (!pending || !pending.text) {
      tokenBufferRef.current = null
      return
    }
    const { assistantId, text } = pending
    tokenBufferRef.current = null
    setMessages((current) =>
      current.map((item) =>
        item.id === assistantId ? { ...item, content: item.content + text } : item,
      ),
    )
  }, [])

  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current)
        rafIdRef.current = null
      }
      tokenBufferRef.current = null
    }
  }, [])

  function stopGeneration() {
    flushBufferedTokens()
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setIsStreaming(false)
    if (activeAssistantIdRef.current) {
      const aid = activeAssistantIdRef.current
      const startedAt = streamStartedAtRef.current[aid]
      const elapsedMs = typeof startedAt === 'number' ? Math.round((performance.now() - startedAt) * 100) / 100 : undefined
      delete streamStartedAtRef.current[aid]
      patchMessage(aid, {
        streaming: false,
        interrupted: true,
        ...(elapsedMs !== undefined ? { latency_ms: elapsedMs } : {}),
      })
      activeAssistantIdRef.current = null
    }
  }

  const loadMessages = useCallback(async (id: string, page = 1, prepend = false) => {
    setLoadingHistory(true)
    try {
      const result = await api<Page<ChatMessage>>(`/api/v1/chat/conversations/${id}/messages?page=${page}&page_size=40`)
      setMessages((current) => {
        const currentById = new Map(current.map((item) => [item.id, item]))
        const mapped = result.items.map((item) => {
          const prev = currentById.get(item.id)
          return {
            ...item,
            latency_ms: item.latency_ms ?? prev?.latency_ms,
            interrupted: item.is_complete === false,
            actionDraft: prev?.actionDraft,
            corpusGap: prev?.corpusGap,
            memoryEvent: prev?.memoryEvent,
            steps: prev?.steps,
            debugTrace: prev?.debugTrace,
          }
        }) as UIMessage[]
        if (!prepend || page === 1) return mapped
        const existing = new Set(current.map((item) => item.id))
        return [...mapped.filter((item) => !existing.has(item.id)), ...current]
      })
      setFeedbackState((current) => {
        const next = { ...current }
        for (const item of result.items) {
          if (item.user_feedback) {
            next[item.id] = {
              positive: item.user_feedback.is_thumbs_up,
              category: item.user_feedback.category || undefined,
              comment: item.user_feedback.comment || undefined,
            }
          } else {
            delete next[item.id]
          }
        }
        return next
      })
      setHistoryPage(result.page)
      setHistoryPages(result.total_pages)
    } catch (error) { setToast(error instanceof Error ? error.message : 'Could not load this conversation.') }
    finally { setLoadingHistory(false) }
  }, [])

  useEffect(() => {
    const targetConvKey = conversationId || '__NEW__'
    // Abort ongoing stream whenever user switches away from the conversation that owns it
    // (including switching out of an unsaved new chat '__NEW__' into an existing conversation).
    if (abortRef.current && activeConvIdRef.current !== targetConvKey) {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current)
        rafIdRef.current = null
      }
      tokenBufferRef.current = null
      abortRef.current.abort()
      abortRef.current = null
      setIsStreaming(false)
      activeConvIdRef.current = null
      activeAssistantIdRef.current = null
    }

    // The messages on screen already belong to this conversation (a new chat just got its id):
    // they came from the stream, so there is nothing to fetch.
    if (conversationId && messages.length > 0 && messages.some((m) => m.conversation_id === conversationId)) {
      return
    }

    setInput('')
    setEditingUserId(null)
    setEditDraftText('')
    if (conversationId) {
      // Opened before and nothing newer saved since (per the sidebar): show it without a fetch.
      const cached = freshCachedConversation<UIMessage>(conversationId)
      if (cached) {
        setMessages(cached.messages)
        setBranchChoices(cached.branchChoices)
        setHistoryPage(cached.historyPage); setHistoryPages(cached.historyPages)
        return
      }
      setBranchChoices({})
      setMessages([]); setHistoryPage(1); setHistoryPages(1)
      void loadMessages(conversationId, 1)
    } else {
      setBranchChoices({})
      setMessages([]); setHistoryPage(1); setHistoryPages(1)
    }
  }, [conversationId, loadMessages])

  // Keep the in-page cache of this conversation current once nothing is streaming.
  useEffect(() => {
    if (!conversationId || isStreaming || loadingHistory || messages.length === 0) return
    if (!messages.every((m) => m.conversation_id === conversationId)) return
    let lastMessageAt = NaN
    for (const m of messages) {
      if (m.streaming || m.error) continue
      const t = parseServerTime(m.created_at)
      if (Number.isFinite(t) && !(t <= lastMessageAt)) lastMessageAt = t
    }
    cacheConversation<UIMessage>(conversationId, { messages, branchChoices, historyPage, historyPages, lastMessageAt })
  }, [conversationId, messages, branchChoices, historyPage, historyPages, isStreaming, loadingHistory])

  useEffect(() => {
    // Only connectors that are set up and allowed for this user are offered after "@".
    cachedGet<Array<{ name: string; label: string; configured: boolean; available: boolean }>>('/api/v1/chat/connectors', user?.id)
      .then((items) => setMentionTools(items.filter((item) => item.available).map(({ name, label }) => ({ name, label }))))
      .catch(() => setMentionTools([]))
  }, [user?.id])

  useEffect(() => {
    cachedGet<Array<{ id: string; name: string; provider: string; badge: string }>>('/api/v1/chat/available-models', user?.id).then((items) => {
      setModels(items)
      if (items[0]) setSelectedModel((current) => current || items[0].id)
    }).catch(() => undefined)
  }, [user?.id])

  const activeBranch = useMemo(() => buildActiveBranch(messages, branchChoices), [messages, branchChoices])
  const lastBranchNode = activeBranch.nodes[activeBranch.nodes.length - 1]
  const lastMessageContent =
    lastBranchNode?.activeAssistant?.content ||
    lastBranchNode?.user?.content ||
    activeBranch.standalone[activeBranch.standalone.length - 1]?.content ||
    ''
  useEffect(() => {
    if (scrollRef.current && !loadingHistory && historyPage === 1) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [activeBranch.nodes.length, activeBranch.standalone.length, lastMessageContent, isStreaming, loadingHistory, historyPage])

  function patchMessage(id: string, update: Partial<UIMessage>) {
    setMessages((current) => current.map((item) => item.id === id ? { ...item, ...update } : item))
  }

  function handleStreamEvent(assistantId: string, event: StreamEvent) {
    if (event.type === 'token') {
      const delta = event.data?.delta || ''
      if (!delta) return
      if (tokenBufferRef.current && tokenBufferRef.current.assistantId === assistantId) {
        tokenBufferRef.current.text += delta
      } else {
        tokenBufferRef.current = { assistantId, text: delta }
      }
      if (rafIdRef.current === null) {
        rafIdRef.current = window.requestAnimationFrame(() => {
          flushBufferedTokens()
        })
      }
    } else if (event.type === 'user_message') {
      const uId = event.data?.message_id
      const convId = event.data?.conversation_id
      if (uId) {
        patchMessage(uId, {
          conversation_id: convId || undefined,
          parent_message_id: event.data?.parent_message_id ?? null,
          variant_index: event.data?.variant_index || 1,
          ...(typeof event.data?.created_at === 'string' ? { created_at: event.data.created_at } : {}),
        })
      }
    } else if (event.type === 'step') {
      setMessages((current) => current.map((item) => item.id === assistantId ? { ...item, steps: [...(item.steps || []), event.data] } : item))
    } else if (event.type === 'citations') {
      const citationData = event.data as CitationData
      patchMessage(assistantId, { citations: citationData })
      void prefetchEvidenceChunks(citationData?.evidence_chunks)
    } else if (event.type === 'answer_corrected') {
      // The citation check dropped [n] markers its source does not support; show the cleaned text.
      if (typeof event.data?.content === 'string') {
        flushBufferedTokens()
        patchMessage(assistantId, { content: event.data.content })
      }
    } else if (event.type === 'action_card') {
      patchMessage(assistantId, { actionDraft: event.data })
    } else if (event.type === 'memory_event') {
      patchMessage(assistantId, { memoryEvent: event.data as MemoryEventData })
    } else if (event.type === 'turn_debug') {
      patchMessage(assistantId, { debugTrace: event.data as TurnDebugData })
    } else if (event.type === 'corpus_gap') {
      patchMessage(assistantId, { corpusGap: event.data })
    } else if (event.type === 'interrupted') {
      flushBufferedTokens()
      const startedAt = streamStartedAtRef.current[assistantId]
      const clientLatencyMs = typeof startedAt === 'number' ? Math.round((performance.now() - startedAt) * 100) / 100 : undefined
      delete streamStartedAtRef.current[assistantId]
      const resolvedLatencyMs = typeof event.data?.latency_ms === 'number' ? event.data.latency_ms : clientLatencyMs
      patchMessage(assistantId, {
        streaming: false,
        interrupted: true,
        id: event.data?.message_id || assistantId,
        ...(resolvedLatencyMs !== undefined ? { latency_ms: resolvedLatencyMs } : {}),
        ...savedMessageFields(event.data),
      })
      setIsStreaming(false)
      // The partial answer is saved too (the final 'interrupted' event carries its id)
      if (event.data?.message_id && event.data?.conversation_id && typeof event.data?.created_at === 'string') {
        announceConversationUpdated({ id: event.data.conversation_id, updatedAt: event.data.created_at, isNew: !conversationId })
      }
    } else if (event.type === 'error') {
      if (!event.data?.retryable) {
        flushBufferedTokens()
        delete streamStartedAtRef.current[assistantId]
        patchMessage(assistantId, { streaming: false, error: event.data?.message || event.data?.error || 'The response could not be completed.' })
        setIsStreaming(false)
      }
    } else if (event.type === 'session_terminated') {
      flushBufferedTokens()
      delete streamStartedAtRef.current[assistantId]
      void signOut().finally(() => navigate('/login', { replace: true }))
    } else if (event.type === 'done') {
      flushBufferedTokens()
      const doneId = event.data?.message_id || assistantId
      const newConvId = event.data?.conversation_id
      const startedAt = streamStartedAtRef.current[assistantId]
      const clientLatencyMs = typeof startedAt === 'number' ? Math.round((performance.now() - startedAt) * 100) / 100 : undefined
      delete streamStartedAtRef.current[assistantId]
      const resolvedLatencyMs = typeof event.data?.latency_ms === 'number' ? event.data.latency_ms : clientLatencyMs
      if (newConvId) {
        activeConvIdRef.current = newConvId
        setMessages((current) => current.map((m) => (m.conversation_id ? m : { ...m, conversation_id: newConvId })))
      }
      if (doneId !== assistantId) {
        setBranchChoices((prev) => {
          const updated: Record<string, string> = { ...prev }
          for (const [k, v] of Object.entries(updated)) {
            if (v === assistantId) updated[k] = doneId
          }
          return updated
        })
      }
      patchMessage(assistantId, {
        id: doneId,
        streaming: false,
        ...(resolvedLatencyMs !== undefined ? { latency_ms: resolvedLatencyMs } : {}),
        // The server's output filters can change the streamed text; its saved version wins.
        ...(typeof event.data?.final_content === 'string' ? { content: event.data.final_content } : {}),
        ...savedMessageFields(event.data),
      })
      setIsStreaming(false)
      // No refetch: the stream already gave every saved field. The sidebar moves this
      // conversation to the top (and, for a new chat, fetches its generated title once).
      if (newConvId && typeof event.data?.created_at === 'string') {
        announceConversationUpdated({ id: newConvId, updatedAt: event.data.created_at, isNew: !conversationId })
      }
      if (newConvId && !conversationId) navigate(`/chat/${newConvId}`, { replace: true })
    }
  }

  async function startStream(path: string, body: Record<string, unknown>, assistantId: string) {
    const controller = new AbortController()
    abortRef.current = controller
    activeAssistantIdRef.current = assistantId
    activeConvIdRef.current = conversationId || '__NEW__'
    streamStartedAtRef.current[assistantId] = performance.now()
    setIsStreaming(true)
    try {
      await streamChat(path, body, (event) => handleStreamEvent(assistantId, event), () => { void signOut().finally(() => navigate('/login', { replace: true })) }, controller.signal)
    } catch (error) {
      if (!controller.signal.aborted) {
        patchMessage(assistantId, { streaming: false, error: error instanceof Error ? error.message : 'The response stream failed.' })
        setIsStreaming(false)
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
        activeConvIdRef.current = null
        activeAssistantIdRef.current = null
      }
    }
  }

  async function sendMessage(text = composerValue) {
    const clean = text.trim()
    if (!clean || isStreaming) return
    const now = new Date().toISOString()
    const parentMsgId = activeBranch.leafMessageId
    const parentKey = parentMsgId || '__ROOT__'
    const userId = safeRandomUUID()
    const assistantId = safeRandomUUID()
    const userMessage: UIMessage = {
      id: userId,
      conversation_id: conversationId || '',
      sender: 'user',
      content: clean,
      variant_index: 1,
      parent_message_id: parentMsgId,
      created_at: now,
    }
    const assistantMessage: UIMessage = {
      id: assistantId,
      conversation_id: conversationId || '',
      sender: 'assistant',
      content: '',
      variant_index: 1,
      parent_message_id: userId,
      created_at: now,
      streaming: true,
      steps: [],
    }
    setMessages((current) => [...current, userMessage, assistantMessage])
    setBranchChoices((prev) => ({ ...prev, [parentKey]: userId, [userId]: assistantId }))
    if (speech.isListening) {
      speech.cancelListening()
    }
    setEditingUserId(null)
    setInput('')
    await startStream(
      '/api/v1/chat/message',
      {
        message: clean,
        conversation_id: conversationId || null,
        message_id: assistantId,
        user_message_id: userId,
        parent_message_id: parentMsgId,
        selected_model: selectedModel || null,
      },
      assistantId,
    )
  }

  async function submitUserEdit(targetUser: UIMessage, effectiveParentId: string | null, siblings: UIMessage[]) {
    const clean = editDraftText.trim()
    if (!clean || isStreaming) return
    const now = new Date().toISOString()
    const parentKey = effectiveParentId || '__ROOT__'
    const nextUserVar = Math.max(...siblings.map((m) => m.variant_index || 1), 1) + 1
    const userId = safeRandomUUID()
    const assistantId = safeRandomUUID()
    const userMessage: UIMessage = {
      id: userId,
      conversation_id: conversationId || '',
      sender: 'user',
      content: clean,
      variant_index: nextUserVar,
      parent_message_id: effectiveParentId,
      created_at: now,
    }
    const assistantMessage: UIMessage = {
      id: assistantId,
      conversation_id: conversationId || '',
      sender: 'assistant',
      content: '',
      variant_index: 1,
      parent_message_id: userId,
      created_at: now,
      streaming: true,
      steps: [],
    }
    setMessages((current) => [...current, userMessage, assistantMessage])
    setBranchChoices((prev) => ({ ...prev, [parentKey]: userId, [userId]: assistantId }))
    setEditingUserId(null)
    setEditDraftText('')
    await startStream(
      '/api/v1/chat/message',
      {
        message: clean,
        conversation_id: conversationId || null,
        message_id: assistantId,
        user_message_id: userId,
        parent_message_id: effectiveParentId,
        edit_message_id: targetUser.id,
        selected_model: selectedModel || null,
      },
      assistantId,
    )
  }

  async function regenerate(message: UIMessage, customInstruction?: string) {
    if (isStreaming) return
    const assistantId = safeRandomUUID()
    const siblings = message.parent_message_id
      ? messages.filter((m) => m.sender === 'assistant' && m.parent_message_id === message.parent_message_id)
      : [message]
    const nextVariant = Math.max(...siblings.map((m) => m.variant_index || 1), message.variant_index || 1) + 1
    const placeholder: UIMessage = {
      ...message,
      id: assistantId,
      content: '',
      streaming: true,
      error: undefined,
      interrupted: false,
      variant_index: nextVariant,
      steps: [],
      citations: undefined,
      actionDraft: undefined,
      corpusGap: undefined,
      memoryEvent: undefined,
      debugTrace: undefined,
      latency_ms: undefined,
    }
    setMessages((current) => [...current, placeholder])
    if (message.parent_message_id) {
      setBranchChoices((prev) => ({ ...prev, [message.parent_message_id!]: assistantId }))
    }
    await startStream(`/api/v1/chat/messages/${message.id}/regenerate`, {
      message_id: assistantId,
      selected_model: selectedModel || null,
      custom_instruction: customInstruction || null,
    }, assistantId)
  }

  async function feedback(message: UIMessage, positive: boolean) {
    const existing = feedbackState[message.id]
    if (positive) {
      if (existing?.positive === true) {
        try {
          await api(`/api/v1/chat/feedback/${message.id}`, { method: 'DELETE' })
          setFeedbackState((current) => {
            const next = { ...current }
            delete next[message.id]
            return next
          })
          setToast('Feedback removed')
        } catch (error) {
          setToast(error instanceof Error ? error.message : 'Could not remove feedback')
        }
      } else {
        try {
          await api('/api/v1/chat/feedback', {
            method: 'POST',
            body: JSON.stringify({ message_id: message.id, is_thumbs_up: true }),
          })
          setFeedbackState((current) => ({
            ...current,
            [message.id]: { positive: true },
          }))
          setToast('Marked as helpful')
        } catch (error) {
          setToast(error instanceof Error ? error.message : 'Could not submit feedback')
        }
      }
    } else {
      setDislikeModalTarget(message)
      setDislikeCategory(existing?.positive === false ? (existing.category || '') : '')
      setDislikeComment(existing?.positive === false ? (existing.comment || '') : '')
    }
  }

  async function handleDislikeSubmit(event: FormEvent) {
    event.preventDefault()
    if (!dislikeModalTarget) return
    setSubmittingFeedback(true)
    try {
      await api('/api/v1/chat/feedback', {
        method: 'POST',
        body: JSON.stringify({
          message_id: dislikeModalTarget.id,
          is_thumbs_up: false,
          category: dislikeCategory || 'OTHER',
          comment: dislikeComment.trim() || null,
        }),
      })
      setFeedbackState((current) => ({
        ...current,
        [dislikeModalTarget.id]: {
          positive: false,
          category: dislikeCategory || 'OTHER',
          comment: dislikeComment.trim(),
        },
      }))
      setDislikeModalTarget(null)
      setToast('Feedback submitted')
    } catch (error) {
      setToast(error instanceof Error ? error.message : 'Could not submit feedback')
    } finally {
      setSubmittingFeedback(false)
    }
  }

  async function handleUndoDislike() {
    if (!dislikeModalTarget) return
    try {
      await api(`/api/v1/chat/feedback/${dislikeModalTarget.id}`, { method: 'DELETE' })
      setFeedbackState((current) => {
        const next = { ...current }
        delete next[dislikeModalTarget.id]
        return next
      })
      setDislikeModalTarget(null)
      setToast('Feedback removed')
    } catch (error) {
      setToast(error instanceof Error ? error.message : 'Could not remove feedback')
    }
  }

  function submit(event: FormEvent) { event.preventDefault(); if (!isStreaming) void sendMessage() }
  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); if (!isStreaming) void sendMessage() }
  }

  const isEmpty = !conversationId && messages.length === 0 && !isStreaming
  const firstName = user?.name.split(' ')[0] || 'there'

  return <div className="chat-page">
    <header className="chat-topbar"><div className="chat-topbar-left"><span className="topbar-context">WORKSPACE</span><span className="topbar-divider">/</span><span>{conversationId ? 'Conversation' : 'New conversation'}</span></div><div className="chat-topbar-right"><span className="secure-session"><span /> Private workspace</span><AdminNotificationBell /><ThemeButton theme={theme} onToggle={toggleTheme} /></div></header>

    <div className="chat-scroll" ref={scrollRef}>
      {isEmpty ? <div className="chat-empty-state"><div className="greeting-mark">c</div><p className="eyebrow">YOUR COMPANY KNOWLEDGE, CONNECTED</p><h1>{greeting()}, {firstName}.</h1><p className="empty-subtitle">What would you like to understand or get done today?</p><div className="prompt-grid">
        <button onClick={() => void sendMessage('Summarize the most important company policies I should know.')}><span className="prompt-icon"><BookOpen size={17} /></span><strong>Get oriented</strong><small>Find the policies and processes that matter.</small></button>
        <button onClick={() => void sendMessage('What is the process for requesting leave?')}><span className="prompt-icon"><FileSearch size={17} /></span><strong>Find a process</strong><small>Get a clear answer with source references.</small></button>
        <button onClick={() => void sendMessage('What information do you have access to?')}><span className="prompt-icon"><Search size={17} /></span><strong>Explore knowledge</strong><small>Search across the information available to you.</small></button>
      </div></div> : <div className="message-thread">
        {historyPages > historyPage && <div className="older-messages"><button className="secondary-button" disabled={loadingHistory} onClick={() => conversationId && void loadMessages(conversationId, historyPage + 1, true)}>{loadingHistory ? 'Loading…' : 'Load earlier messages'}</button></div>}
        {activeBranch.nodes.map((node, nodeIndex) => (
          <div className="message-group" key={node.user.id}>
            <div className="user-message">
              {editingUserId === node.user.id ? (
                <div className="user-edit-card">
                  <textarea
                    className="user-edit-textarea"
                    value={editDraftText}
                    onChange={(event) => setEditDraftText(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !event.shiftKey) {
                        event.preventDefault()
                        if (editDraftText.trim() && !isStreaming) {
                          void submitUserEdit(node.user, node.userEffectiveParentId, node.userVariants)
                        }
                      } else if (event.key === 'Escape') {
                        setEditingUserId(null)
                      }
                    }}
                    rows={3}
                    autoFocus
                  />
                  <div className="user-edit-actions">
                    <button
                      type="button"
                      className="secondary-button compact-button"
                      onClick={() => setEditingUserId(null)}
                      disabled={isStreaming}
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      className="primary-button compact-button"
                      disabled={isStreaming || !editDraftText.trim()}
                      onClick={() => void submitUserEdit(node.user, node.userEffectiveParentId, node.userVariants)}
                    >
                      Save &amp; Send
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <div className="user-message-row">
                    {!isStreaming && (
                      <div className="user-message-hover-actions">
                        <button
                          type="button"
                          className="message-action"
                          title="Edit message"
                          aria-label="Edit message"
                          onClick={() => {
                            setEditingUserId(node.user.id)
                            setEditDraftText(node.user.content)
                          }}
                        >
                          <Pencil size={13} />
                        </button>
                      </div>
                    )}
                    <div className="user-message-bubble">{node.user.content}</div>
                  </div>
                  {node.userVariants.length > 1 && (
                    <div className="user-variant-bar">
                      <div className="variant-switcher">
                        <button
                          type="button"
                          className="message-action"
                          disabled={node.userVariantPos <= 0 || isStreaming}
                          onClick={() => selectBranchVariant(node.userParentKey, node.userVariants[node.userVariantPos - 1].id)}
                          aria-label="Previous prompt version"
                        >
                          <ChevronLeft size={14} />
                        </button>
                        <span>{node.userVariantPos + 1} / {node.userVariants.length}</span>
                        <button
                          type="button"
                          className="message-action"
                          disabled={node.userVariantPos >= node.userVariants.length - 1 || isStreaming}
                          onClick={() => selectBranchVariant(node.userParentKey, node.userVariants[node.userVariantPos + 1].id)}
                          aria-label="Next prompt version"
                        >
                          <ChevronRight size={14} />
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
            {node.activeAssistant && (
              <AssistantMessage
                key={node.activeAssistant.id}
                message={node.activeAssistant}
                variants={node.assistants}
                allMessages={messages}
                onOpenSources={(message, number, customData) => {
                  setSourceMessage(message)
                  setSourceNumber(number ?? null)
                  setSourceData(customData || resolveMessageCitations(message, messages))
                }}
                onRegenerate={regenerate}
                onFeedback={feedback}
                onSelectVariant={(variantId) => selectBranchVariant(node.user.id, variantId)}
                onSearchWeb={nodeIndex === activeBranch.nodes.length - 1 ? () => void sendMessage('Search that on the web') : undefined}
                feedbackState={feedbackState}
                busy={isStreaming}
              />
            )}
          </div>
        ))}
        {activeBranch.standalone.map((msg) => (
          <div className="message-group" key={msg.id}>
            <AssistantMessage
              message={msg}
              variants={[msg]}
              allMessages={messages}
              onOpenSources={(message, number, customData) => {
                setSourceMessage(message)
                setSourceNumber(number ?? null)
                setSourceData(customData || resolveMessageCitations(message, messages))
              }}
              onRegenerate={regenerate}
              onFeedback={feedback}
              feedbackState={feedbackState}
              busy={isStreaming}
            />
          </div>
        ))}
      </div>}
    </div>

    <div className="composer-area"><form className="composer" onSubmit={submit}><MentionTextarea value={composerValue} tools={mentionTools} onChange={(value) => { if (speech.isListening) { speech.cancelListening() } setInput(value) }} onKeyDown={handleKeyDown} placeholder={speech.isListening ? 'Listening… speak your question' : 'Ask about your documents, search the web, or type @ for a connected tool…'} rows={2} /><div className="composer-footer"><div className="composer-footer-left"><div className="model-picker-wrap"><button type="button" className="model-picker" onClick={() => setShowModelPicker((value) => !value)}><span className="model-indicator" />{models.find((item) => item.id === selectedModel)?.name || 'Default model'}<ChevronDown size={14} /></button>{showModelPicker && <><button type="button" className="menu-dismiss" onClick={() => setShowModelPicker(false)} aria-label="Close model picker" /><div className="model-menu composer-model-menu">{models.map((model) => <button type="button" key={model.id} className={selectedModel === model.id ? 'selected' : ''} onClick={() => { setSelectedModel(model.id); setShowModelPicker(false) }}><span><strong>{model.name}</strong><small>{model.provider} · {model.badge}</small></span>{selectedModel === model.id && <Check size={15} />}</button>)}</div></>}</div><span className="composer-hint">Answers are grounded in sources you can access.</span></div><div className="composer-actions"><span className="keyboard-hint">Shift + Enter for a new line</span><button type="button" className={`mic-button${speech.isListening ? ' listening' : ''}`} disabled={!speech.isSupported} onClick={speech.toggleListening} aria-pressed={speech.isListening} title={speech.isSupported ? (speech.isListening ? 'Stop voice input' : 'Voice input') : 'Voice input not supported in this browser'} aria-label={speech.isSupported ? (speech.isListening ? 'Stop voice input' : 'Voice input') : 'Voice input not supported in this browser'}><Mic size={16} /></button>{isStreaming ? <button type="button" className="stop-button" onClick={stopGeneration} title="Stop response" aria-label="Stop AI response"><Square size={12} fill="currentColor" /></button> : <button className="send-button" type="submit" disabled={!composerValue.trim()} aria-label="Send message"><ArrowUp size={18} /></button>}</div></div></form><p className="composer-disclaimer">Cortex can make mistakes. Check the cited source before acting on important information.</p></div>

    {sourceMessage && <SourcesDrawer open={Boolean(sourceMessage)} onClose={() => { setSourceMessage(null); setSourceNumber(null); setSourceData(null) }} citationValue={sourceData || resolveMessageCitations(sourceMessage, messages)} focusNumber={sourceNumber} answerText={(messages.find((item) => item.id === sourceMessage.id) || sourceMessage).content} />}
    {dislikeModalTarget && <Modal title="Share feedback" onClose={() => setDislikeModalTarget(null)}><form onSubmit={handleDislikeSubmit}>
      <div className="feedback-categories">
        {FEEDBACK_CATEGORIES.map((cat) => <button type="button" key={cat.id} className={`feedback-pill ${dislikeCategory === cat.id ? 'selected' : ''}`} onClick={() => setDislikeCategory(dislikeCategory === cat.id ? '' : cat.id)}>{cat.label}</button>)}
      </div>
      <textarea className="feedback-textarea" placeholder="Share details (optional)" value={dislikeComment} onChange={(e) => setDislikeComment(e.target.value)} />
      <p className="feedback-notice">Your conversation will be included with your feedback to help improve Cortex.</p>
      <div className="modal-actions">
        {feedbackState[dislikeModalTarget.id]?.positive === false && <button type="button" className="secondary-button" onClick={() => void handleUndoDislike()}>Undo feedback</button>}
        <button type="button" className="secondary-button" onClick={() => setDislikeModalTarget(null)}>Cancel</button>
        <button type="submit" className="primary-button" disabled={submittingFeedback}>{submittingFeedback ? 'Submitting…' : 'Submit'}</button>
      </div>
    </form></Modal>}
    {toast && <div className="toast-message"><span>{toast}</span><button onClick={() => setToast('')}><X size={14} /></button></div>}
  </div>
}

