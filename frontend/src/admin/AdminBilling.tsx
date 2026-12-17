import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CreditCard,
  DollarSign,
  Layers,
  RefreshCw,
  TrendingUp,
  Cpu,
  Building2,
  Info,
  AlertCircle,
} from 'lucide-react'
import { api } from '../api/client'

interface ProviderModelUsage {
  provider: string
  model: string
  total_tokens: number
  estimated_cost_usd: number
  request_count: number
}

interface DepartmentUsage {
  department: string
  total_tokens: number
  estimated_cost_usd: number
  request_count: number
}

interface TokenAnalyticsResponse {
  period_days: number
  since: string
  grand_total_tokens: number
  grand_total_cost_usd: number
  by_provider_model: ProviderModelUsage[]
  by_department?: DepartmentUsage[]
}

const SESSION_CACHE_KEY = 'cortex_admin_billing_cache'

function loadSavedCache(): TokenAnalyticsResponse | null {
  try {
    const raw = sessionStorage.getItem(SESSION_CACHE_KEY)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

let _billingCache: TokenAnalyticsResponse | null = null

function getValidBillingCache(days?: number): TokenAnalyticsResponse | null {
  const sessionEntry = loadSavedCache()
  if (!sessionEntry) {
    _billingCache = null
    return null
  }
  _billingCache = sessionEntry
  if (days !== undefined && sessionEntry.period_days !== days) return null
  return _billingCache
}

function saveCache(data: TokenAnalyticsResponse) {
  try {
    _billingCache = data
    sessionStorage.setItem(SESSION_CACHE_KEY, JSON.stringify(data))
  } catch {}
}

const USD_TO_INR_ESTIMATE = 83.5

export function AdminBilling() {
  const [lookbackDays, setLookbackDays] = useState<number>(7)
  const [data, setData] = useState<TokenAnalyticsResponse | null>(() => getValidBillingCache(7))
  const [loading, setLoading] = useState<boolean>(() => !getValidBillingCache(7))
  const [error, setError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  const fetchData = useCallback(async (days: number) => {
    const cached = getValidBillingCache(days)
    if (!cached) setLoading(true)
    setError(null)
    try {
      const res = await api<TokenAnalyticsResponse>(`/api/v1/admin/analytics/tokens?days=${days}`)
      if (mountedRef.current) {
        setData(res)
        saveCache(res)
      }
    } catch (err: any) {
      if (mountedRef.current) {
        setError(err?.message || 'Failed to fetch billing & token usage data.')
      }
    } finally {
      if (mountedRef.current) {
        setLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    mountedRef.current = true
    const cached = getValidBillingCache(lookbackDays)
    if (cached) {
      setData(cached)
      setLoading(false)
    }
    void fetchData(lookbackDays)
    return () => {
      mountedRef.current = false
    }
  }, [fetchData, lookbackDays])

  const totalTokens = data?.grand_total_tokens || 0
  const totalCostUsd = data?.grand_total_cost_usd || 0
  const totalCostInr = totalCostUsd * USD_TO_INR_ESTIMATE
  const totalRequests = useMemo(() => {
    if (!data?.by_provider_model) return 0
    return data.by_provider_model.reduce((acc, row) => acc + row.request_count, 0)
  }, [data])

  const avgCostPer1k = totalTokens > 0 ? (totalCostUsd / totalTokens) * 1000 : 0

  return (
    <div className="admin-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">COST &amp; USAGE OBSERVABILITY</p>
          <h1>Billing &amp; Token Consumption</h1>
          <p className="page-subtitle">Monitor multi-provider token expenditure, model efficiency metrics, and department cost allocations.</p>
        </div>

        <div className="toolbar-filters">
          <div style={{ display: 'flex', background: 'var(--surface-soft)', border: '1px solid var(--border)', borderRadius: 8, padding: 2 }}>
            {[7, 14, 30, 90].map((days) => (
              <button
                type="button"
                key={days}
                onClick={() => setLookbackDays(days)}
                style={{
                  padding: '5px 11px',
                  fontSize: 12,
                  fontWeight: lookbackDays === days ? 600 : 500,
                  borderRadius: 6,
                  border: 'none',
                  cursor: 'pointer',
                  background: lookbackDays === days ? 'var(--surface)' : 'transparent',
                  color: lookbackDays === days ? 'var(--text-strong)' : 'var(--muted)',
                  boxShadow: lookbackDays === days ? '0 1px 2px rgba(0,0,0,0.08)' : 'none',
                  transition: 'all 0.15s ease',
                }}
              >
                {days}d
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => void fetchData(lookbackDays)}
            disabled={loading}
            className="secondary-button"
            title="Refresh billing telemetry"
          >
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
        </div>
      </header>

      {error && (
        <div className="inline-error" style={{ marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8 }}>
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      <section className="metric-grid">
        <article className="metric-card">
          <div className="metric-card-top">
            <span>Estimated cost</span>
            <DollarSign size={16} />
          </div>
          <strong>${totalCostUsd.toFixed(4)}</strong>
          <small>≈ ₹{totalCostInr.toFixed(2)} INR</small>
        </article>

        <article className="metric-card">
          <div className="metric-card-top">
            <span>Token volume</span>
            <Layers size={16} />
          </div>
          <strong>{totalTokens.toLocaleString()}</strong>
          <small>Prompt &amp; completion tokens</small>
        </article>

        <article className="metric-card">
          <div className="metric-card-top">
            <span>LLM invocations</span>
            <Cpu size={16} />
          </div>
          <strong>{totalRequests.toLocaleString()}</strong>
          <small>Invocations in past {lookbackDays} days</small>
        </article>

        <article className="metric-card">
          <div className="metric-card-top">
            <span>Cost / 1k tokens</span>
            <TrendingUp size={16} />
          </div>
          <strong>${avgCostPer1k.toFixed(5)}</strong>
          <small>Aggregated cost efficiency</small>
        </article>
      </section>

      <section className="panel data-panel" style={{ marginBottom: 15 }}>
        <div className="panel-heading" style={{ padding: '16px 18px', marginBottom: 0, borderBottom: '1px solid var(--border)' }}>
          <div>
            <h2>
              <CreditCard size={16} />
              <span>Provider &amp; Model Consumption Matrix</span>
            </h2>
          </div>
          <span className="panel-period">Last {lookbackDays} days</span>
        </div>

        {!data?.by_provider_model || data.by_provider_model.length === 0 ? (
          <div className="table-empty">
            No token activity recorded in the selected {lookbackDays}-day window.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Provider</th>
                  <th>Model</th>
                  <th style={{ textAlign: 'right' }}>Requests</th>
                  <th style={{ textAlign: 'right' }}>Tokens</th>
                  <th style={{ textAlign: 'right' }}>Share (%)</th>
                  <th style={{ textAlign: 'right' }}>Cost (USD)</th>
                  <th style={{ textAlign: 'right' }}>Cost (INR)</th>
                  <th>Tier</th>
                </tr>
              </thead>
              <tbody>
                {data.by_provider_model.map((row, idx) => {
                  const sharePct = totalTokens > 0 ? ((row.total_tokens / totalTokens) * 100).toFixed(1) : '0.0'
                  const costInr = (row.estimated_cost_usd * USD_TO_INR_ESTIMATE).toFixed(2)
                  const providerLower = (row.provider || '').toLowerCase()
                  const isGroq = providerLower.includes('groq')
                  const isOpenRouter = providerLower.includes('openrouter')

                  return (
                    <tr key={`${row.provider}-${row.model}-${idx}`}>
                      <td>
                        <span
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            padding: '2px 8px',
                            borderRadius: 999,
                            fontSize: 10,
                            fontWeight: 700,
                            background: isGroq ? 'var(--warning-soft)' : isOpenRouter ? 'var(--primary-soft)' : 'var(--success-soft)',
                            color: isGroq ? 'var(--warning)' : isOpenRouter ? 'var(--primary)' : 'var(--success)',
                          }}
                        >
                          {row.provider}
                        </span>
                      </td>
                      <td style={{ fontFamily: 'monospace', fontSize: 12, fontWeight: 500, color: 'var(--text)' }}>
                        {row.model}
                      </td>
                      <td style={{ textAlign: 'right' }}>{row.request_count.toLocaleString()}</td>
                      <td style={{ textAlign: 'right', fontWeight: 600, color: 'var(--text-strong)' }}>{row.total_tokens.toLocaleString()}</td>
                      <td style={{ textAlign: 'right' }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 6 }}>
                          <span>{sharePct}%</span>
                          <div style={{ width: 48, height: 6, background: 'var(--surface-hover)', borderRadius: 3, overflow: 'hidden' }}>
                            <div style={{ width: `${sharePct}%`, height: '100%', background: 'var(--primary)' }} />
                          </div>
                        </div>
                      </td>
                      <td style={{ textAlign: 'right', fontWeight: 600, color: 'var(--text-strong)' }}>${row.estimated_cost_usd.toFixed(4)}</td>
                      <td style={{ textAlign: 'right', color: 'var(--muted)' }}>₹{costInr}</td>
                      <td>
                        <span
                          style={{
                            padding: '2px 8px',
                            borderRadius: 999,
                            fontSize: 10,
                            fontWeight: 600,
                            background: isGroq ? 'var(--warning-soft)' : 'var(--success-soft)',
                            color: isGroq ? 'var(--warning)' : 'var(--success)',
                            border: '1px solid var(--border)',
                          }}
                        >
                          {isGroq ? 'Fast Inference Tier' : isOpenRouter ? 'Enterprise API' : 'Direct API'}
                        </span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 15 }}>
        <div className="panel-heading">
          <h2>
            <Building2 size={16} />
            <span>Department Usage &amp; Cost Allocation</span>
          </h2>
          <span className="panel-period">Last {lookbackDays} days</span>
        </div>

        {!data?.by_department || data.by_department.length === 0 ? (
          <div style={{ padding: '18px 0', textAlign: 'center', color: 'var(--muted)', fontSize: 13 }}>
            Department breakdown will populate as employees execute queries across Engineering, HR, Finance, Enterprise, IT, Legal, and Security.
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 12 }}>
            {data.by_department.map((dept) => {
              const deptPct = totalTokens > 0 ? ((dept.total_tokens / totalTokens) * 100).toFixed(1) : '0.0'
              const deptCostInr = (dept.estimated_cost_usd * USD_TO_INR_ESTIMATE).toFixed(2)

              return (
                <div
                  key={dept.department}
                  style={{
                    padding: '13px 15px',
                    borderRadius: 10,
                    border: '1px solid var(--border)',
                    background: 'var(--surface-soft)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <span style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-strong)' }}>{dept.department}</span>
                    <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--primary)' }}>{deptPct}% of total</span>
                  </div>

                  <div style={{ width: '100%', height: 6, background: 'var(--surface-hover)', borderRadius: 3, overflow: 'hidden', marginBottom: 10 }}>
                    <div style={{ width: `${deptPct}%`, height: '100%', background: 'var(--primary)' }} />
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
                    <span style={{ color: 'var(--muted)' }}>Tokens</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-strong)' }}>{dept.total_tokens.toLocaleString()}</span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
                    <span style={{ color: 'var(--muted)' }}>Cost</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-strong)' }}>${dept.estimated_cost_usd.toFixed(4)} (₹{deptCostInr})</span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                    <span style={{ color: 'var(--muted)' }}>Queries</span>
                    <span style={{ color: 'var(--text)' }}>{dept.request_count.toLocaleString()}</span>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      <div style={{ padding: '14px 16px', borderRadius: 10, background: 'var(--primary-soft)', border: '1px solid var(--primary-line)', display: 'flex', gap: 12 }}>
        <Info size={18} style={{ color: 'var(--primary)', flexShrink: 0, marginTop: 2 }} />
        <div style={{ fontSize: 12.5, color: 'var(--text)', lineHeight: 1.5 }}>
          <strong style={{ color: 'var(--text-strong)' }}>Enterprise Pricing &amp; Observability Note:</strong>{' '}
          Cortex runs dual-tier model orchestration: Fast routing and classification models execute with minimal latency, while heavy synthesis models execute over Groq / OpenRouter with token metering.
          Local ONNX FastEmbed retrieval and PostgreSQL vector lookups execute with zero API cost ($0.00). All estimates reflect standard published API rate cards.
        </div>
      </div>
    </div>
  )
}
