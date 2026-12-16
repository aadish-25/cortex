import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { AlertCircle, CheckCircle2, CircleOff, KeyRound, Plug, PlugZap, RefreshCw, Trash2 } from 'lucide-react'
import { api } from '../api/client'
import { ConfirmDialog } from '../components/ConfirmDialog'

interface FieldInfo {
  key: string
  label: string
  secret: boolean
  required: boolean
  kind: 'text' | 'url' | 'json' | string
  help: string
  advanced?: boolean
  value?: unknown
  is_set: boolean
  source: 'saved' | 'env' | 'unset'
}

interface ConnectorInfo {
  name: string
  label: string
  enabled: boolean
  status: 'not_set_up' | 'connected' | 'error' | 'disabled' | 'set_up'
  status_message?: string | null
  last_test_at?: string | null
  has_saved_settings: boolean
  fields: FieldInfo[]
}

interface ListResponse {
  encryption_ready: boolean
  connectors: ConnectorInfo[]
}

const STATUS_TEXT: Record<ConnectorInfo['status'], string> = {
  not_set_up: 'Not set up',
  connected: 'Connected',
  error: 'Error',
  disabled: 'Switched off',
  set_up: 'Set up, not tested',
}

const SOURCE_TEXT: Record<FieldInfo['source'], string> = { saved: 'saved here', env: 'from .env', unset: 'not set' }

function initialValue(field: FieldInfo): string {
  if (field.secret || field.value === undefined || field.value === null) return ''
  return typeof field.value === 'string' ? field.value : JSON.stringify(field.value, null, 2)
}

/** One connector: its fields (secrets write-only), test, on/off and remove. */
function ConnectorCard({ connector, onChanged }: { connector: ConnectorInfo; onChanged: (next?: ConnectorInfo) => void }) {
  const [values, setValues] = useState<Record<string, string>>({})
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)
  const [confirmRemove, setConfirmRemove] = useState(false)

  useEffect(() => {
    setValues(Object.fromEntries(connector.fields.map((field) => [field.key, initialValue(field)])))
  }, [connector])

  async function save(event: FormEvent) {
    event.preventDefault()
    setSaving(true)
    setMessage(null)
    const settings: Record<string, unknown> = {}
    const secrets: Record<string, string> = {}
    const clear: string[] = []
    for (const field of connector.fields) {
      const value = (values[field.key] ?? '').trim()
      if (field.secret) {
        if (value) secrets[field.key] = value // empty = keep what is saved
      } else if (value !== initialValue(field).trim()) {
        if (value) settings[field.key] = value
        else if (field.source === 'saved') clear.push(field.key)
      }
    }
    try {
      const next = await api<ConnectorInfo>(`/api/v1/admin/connectors/${connector.name}`, {
        method: 'PUT',
        body: JSON.stringify({ settings, secrets, clear }),
      })
      setMessage({ ok: true, text: 'Saved. Use "Test connection" to check it.' })
      onChanged(next)
    } catch (error) {
      setMessage({ ok: false, text: error instanceof Error ? error.message : 'Could not save.' })
    } finally {
      setSaving(false)
    }
  }

  async function test() {
    setTesting(true)
    setMessage(null)
    try {
      const result = await api<{ ok: boolean; message: string }>(`/api/v1/admin/connectors/${connector.name}/test`, { method: 'POST' })
      setMessage({ ok: result.ok, text: result.message })
      onChanged()
    } catch (error) {
      setMessage({ ok: false, text: error instanceof Error ? error.message : 'Test failed.' })
    } finally {
      setTesting(false)
    }
  }

  async function toggle() {
    try {
      const next = await api<ConnectorInfo>(`/api/v1/admin/connectors/${connector.name}/enabled`, {
        method: 'POST',
        body: JSON.stringify({ enabled: !connector.enabled }),
      })
      onChanged(next)
    } catch (error) {
      setMessage({ ok: false, text: error instanceof Error ? error.message : 'Could not change it.' })
    }
  }

  async function remove() {
    try {
      const next = await api<ConnectorInfo>(`/api/v1/admin/connectors/${connector.name}`, { method: 'DELETE' })
      setConfirmRemove(false)
      setMessage({ ok: true, text: 'Removed what was saved here. Any .env values apply again.' })
      onChanged(next)
    } catch (error) {
      setMessage({ ok: false, text: error instanceof Error ? error.message : 'Could not remove.' })
    }
  }

  function renderField(field: FieldInfo) {
    return (
      <label key={field.key}>
        <span className="connector-field-label">
          {field.secret && <KeyRound size={12} />} {field.label}{field.required ? ' *' : ''}
          <small className={`connector-source ${field.source}`}>{SOURCE_TEXT[field.source]}</small>
        </span>
        {field.kind === 'json' ? (
          <textarea
            value={values[field.key] ?? ''}
            onChange={(event) => setValues((current) => ({ ...current, [field.key]: event.target.value }))}
            placeholder={field.help}
            spellCheck={false}
          />
        ) : (
          <input
            type={field.secret ? 'password' : field.kind === 'url' ? 'url' : 'text'}
            value={values[field.key] ?? ''}
            autoComplete={field.secret ? 'new-password' : 'off'}
            onChange={(event) => setValues((current) => ({ ...current, [field.key]: event.target.value }))}
            // A saved secret is never sent back: the box stays empty and shows it is set.
            placeholder={field.secret ? (field.is_set ? '•••••••• saved (leave empty to keep)' : field.help || 'Not set') : field.help}
          />
        )}
        {field.help && field.kind !== 'json' && <small className="connector-help">{field.help}</small>}
      </label>
    )
  }

  const StatusIcon = connector.status === 'connected' ? CheckCircle2 : connector.status === 'error' ? AlertCircle : connector.status === 'disabled' ? CircleOff : Plug

  return (
    <section className="panel connector-card">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">@{connector.name}</p>
          <h2><PlugZap size={16} /> {connector.label}</h2>
        </div>
        <div className="connector-actions">
          <span className={`connector-status ${connector.status}`} title={connector.status_message || undefined}>
            <StatusIcon size={13} /> {STATUS_TEXT[connector.status]}
          </span>
          <label className="connector-toggle">
            <input type="checkbox" checked={connector.enabled} onChange={() => void toggle()} />
            <span>{connector.enabled ? 'On' : 'Off'}</span>
          </label>
        </div>
      </div>
      {connector.status_message && connector.status !== 'set_up' && <p className="panel-subtitle connector-status-message">{connector.status_message}</p>}
      <form className="stack-form connector-form" onSubmit={save}>
        {connector.fields.filter((field) => !field.advanced).map(renderField)}
        {connector.fields.some((field) => field.advanced) && (
          <details className="connector-advanced" open={connector.fields.some((field) => field.advanced && field.source === 'saved')}>
            <summary>Advanced (optional)</summary>
            {connector.fields.filter((field) => field.advanced).map(renderField)}
          </details>
        )}
        {message && <p className={message.ok ? 'connector-ok' : 'connector-error'}>{message.text}</p>}
        <div className="connector-buttons">
          <button className="primary-button" type="submit" disabled={saving}>{saving ? 'Saving…' : 'Save'}</button>
          <button className="secondary-button" type="button" onClick={() => void test()} disabled={testing}>
            <RefreshCw size={14} /> {testing ? 'Testing…' : 'Test connection'}
          </button>
          {connector.has_saved_settings && (
            <button className="secondary-button connector-remove" type="button" onClick={() => setConfirmRemove(true)}>
              <Trash2 size={14} /> Remove saved settings
            </button>
          )}
        </div>
      </form>
      {confirmRemove && (
        <ConfirmDialog
          title={`Remove ${connector.label} settings?`}
          message="Everything saved here for this connector is deleted, secrets included. Values in .env, if any, apply again."
          confirmText="Remove"
          confirmVariant="danger"
          onConfirm={remove}
          onCancel={() => setConfirmRemove(false)}
        />
      )}
    </section>
  )
}

/** Admin page: every connector the backend registers, with its status and settings. */
export function AdminConnectors() {
  const [data, setData] = useState<ListResponse | null>(null)
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try {
      setData(await api<ListResponse>('/api/v1/admin/connectors'))
      setError('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load connectors.')
    }
  }, [])

  useEffect(() => { void load() }, [load])

  function replace(next?: ConnectorInfo) {
    if (!next) { void load(); return }
    setData((current) => current && { ...current, connectors: current.connectors.map((item) => (item.name === next.name ? next : item)) })
  }

  return (
    <div className="admin-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Administration</p>
          <h1>Connectors</h1>
          <p className="page-subtitle">Connect the tools people can call with @name in chat. Only the essentials are asked; Cortex works out the rest. Tokens are encrypted and never shown again after saving.</p>
        </div>
        <button className="secondary-button" onClick={() => void load()}><RefreshCw size={15} /> Refresh</button>
      </header>
      {error && <p className="connector-error">{error}</p>}
      {!data && !error && <p className="page-subtitle">Loading…</p>}
      <div className="connector-grid">
        {data?.connectors.map((connector) => (
          <ConnectorCard key={connector.name} connector={connector} onChanged={replace} />
        ))}
      </div>
    </div>
  )
}
