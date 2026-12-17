// In-page cache of opened conversations, so going back to a conversation does not fetch it again.
//
// A cached conversation is reused only while it is still current: the sidebar's `updated_at` for
// it (the time of its newest saved message) must not be newer than the newest message in the cache,
// and the entry must be younger than CACHE_TTL_MS (another tab may have added messages). Anything
// else, or a conversation the sidebar has not listed, is fetched as before.

export interface CachedConversation<M> {
  messages: M[]
  branchChoices: Record<string, string>
  historyPage: number
  historyPages: number
  lastMessageAt: number
  cachedAt: number
}

const CACHE_TTL_MS = 10 * 60 * 1000
const MAX_ENTRIES = 20

const entries = new Map<string, CachedConversation<unknown>>()
const serverUpdatedAt = new Map<string, number>()

/** Parses a server timestamp. One without a zone (SQLite) is UTC, not local time. */
export function parseServerTime(value: string | null | undefined): number {
  if (!value) return NaN
  const hasZone = /(Z|[+-]\d{2}:?\d{2})$/.test(value)
  return Date.parse(hasZone ? value : `${value}Z`)
}

/** The sidebar reports each conversation's `updated_at` as it learns it. */
export function noteConversationUpdatedAt(id: string, updatedAt: string | null | undefined) {
  const t = parseServerTime(updatedAt)
  if (Number.isFinite(t)) serverUpdatedAt.set(id, t)
}

export function cacheConversation<M>(id: string, entry: Omit<CachedConversation<M>, 'cachedAt'>) {
  entries.delete(id)
  entries.set(id, { ...entry, cachedAt: Date.now() } as CachedConversation<unknown>)
  while (entries.size > MAX_ENTRIES) {
    const oldest = entries.keys().next().value
    if (oldest === undefined) break
    entries.delete(oldest)
  }
}

export function freshCachedConversation<M>(id: string): CachedConversation<M> | null {
  const entry = entries.get(id) as CachedConversation<M> | undefined
  if (!entry) return null
  const known = serverUpdatedAt.get(id)
  const fresh =
    Date.now() - entry.cachedAt < CACHE_TTL_MS &&
    known !== undefined &&
    Number.isFinite(entry.lastMessageAt) &&
    known <= entry.lastMessageAt
  if (!fresh) {
    entries.delete(id)
    return null
  }
  return entry
}

export function dropCachedConversation(id: string) {
  entries.delete(id)
  serverUpdatedAt.delete(id)
}

/** Sent by the chat page when a reply is saved, so the sidebar can move the conversation up. */
export const CONVERSATION_UPDATED_EVENT = 'cortex:conversation-updated'

export interface ConversationUpdatedDetail {
  id: string
  updatedAt: string
  isNew: boolean
}

export function announceConversationUpdated(detail: ConversationUpdatedDetail) {
  noteConversationUpdatedAt(detail.id, detail.updatedAt)
  window.dispatchEvent(new CustomEvent<ConversationUpdatedDetail>(CONVERSATION_UPDATED_EVENT, { detail }))
}
