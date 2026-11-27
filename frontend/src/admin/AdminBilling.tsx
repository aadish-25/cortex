import { useEffect, useState } from 'react'
import { DollarSign, Cpu, Layers, Building2, RefreshCw, AlertCircle, TrendingUp, Info, CreditCard } from 'lucide-react'
import { api } from '../api/client'

interface BillingProviderRow {
  provider: string
  model: string
  request_count: number
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  estimated_cost_usd: number
}

interface BillingDeptRow {
  department: string
  request_count: number
  total_tokens: number
  estimated_cost_usd: number
}

interface BillingData {
  lookback_days: number
  currency: string
  summary: {
    total_requests: number
    total_prompt_tokens: number
    total_completion_tokens: number
    total_tokens: number
    total_estimated_cost_usd: number
  }
  by_provider_model: BillingProviderRow[]
  by_department: BillingDeptRow[]
}

const USD_TO_INR_ESTIMATE = 84.5
const SESSION_CACHE_KEY = 'cortex_admin_billing_cache_v1'

let _billingCache: BillingData | null = null
let _billingCacheDays: number = 30

function loadSessionBillingCache(days: number): BillingData | null {
  try {
    const raw = sessionStorage.getItem(SESSION_CACHE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw)
    if (parsed && parsed.lookback_days === days) return parsed
  } catch {
    // ignore storage errors
  }
  return null
}

function saveSessionBillingCache(data: BillingData) {
  try {
    sessionStorage.setItem(SESSION_CACHE_KEY, JSON.stringify(data))
  } catch {
    // ignore storage errors
  }
}

export function AdminBilling() {
  const [lookbackDays, setLookbackDays] = useState<number>(_billingCacheDays)
  const [data, setData] = useState<BillingData | null>(() => {
    if (_billingCache && _billingCacheDays === lookbackDays) return _billingCache
    return loadSessionBillingCache(lookbackDays)
  })
  const [loading, setLoading] = useState<boolean>(!data)
  const [error, setError] = useState('')

  async function fetchData(days: number) {
    if (!data || _billingCacheDays !== days) {
      setLoading(true)
    }
    setError('')
    try {
      const res = await api<BillingData>(`/api/v1/admin/usage/billing?days=${days}`)
      _billingCache = res
      _billingCacheDays = days
      saveSessionBillingCache(res)
      setData(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load billing and usage telemetry.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    const cached = _billingCache && _billingCacheDays === lookbackDays ? _billingCache : loadSessionBillingCache(lookbackDays)
    if (cached) {
      setData(cached)
      setLoading(false)
    }
    void fetchData(lookbackDays)
  }, [lookbackDays])

  const totalCostUsd = data?.summary.total_estimated_cost_usd ?? 0
  const totalCostInr = totalCostUsd * USD_TO_INR_ESTIMATE
  const totalTokens = data?.summary.total_tokens ?? 0
  const totalRequests = data?.summary.total_requests ?? 0
  const avgCostPer1k = totalTokens > 0 ? (totalCostUsd / totalTokens) * 1000 : 0

  return (
    <div className="admin-page-container">
      {/* Header Row */}
      <div className="admin-page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24, flexWrap: 'wrap', gap: 16 }}>
        <div>
          <h1 className="admin-page-title" style={{ fontSize: 24, fontWeight: 700, margin: 0, color: 'var(--text-strong)' }}>
            Billing & Token Consumption
          </h1>
          <p className="admin-page-subtitle" style={{ color: 'var(--muted)', marginTop: 4, fontSize: 14 }}>
            Monitor multi-provider token expenditure, model efficiency metrics, and department cost allocations.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {/* Days Filter */}
          <div style={{ display: 'flex', background: 'var(--surface-soft)', border: '1px solid var(--border)', borderRadius: 8, padding: 3 }}>
            {[7, 14, 30, 90].map((days) => (
              <button
                key={days}
                onClick={() => setLookbackDays(days)}
                style={{
                  padding: '6px 12px',
                  fontSize: 13,
                  fontWeight: lookbackDays === days ? 600 : 500,
                  borderRadius: 6,
                  border: 'none',
                  cursor: 'pointer',
                  background: lookbackDays === days ? 'var(--surface)' : 'transparent',
                  color: lookbackDays === days ? 'var(--text-strong)' : 'var(--muted)',
                  boxShadow: lookbackDays === days ? '0 1px 3px rgba(0,0,0,0.12)' : 'none',
                  transition: 'all 0.15s ease',
                }}
              >
                {days}d
              </button>
            ))}
          </div>

          {/* Refresh Button */}
          <button
            onClick={() => void fetchData(lookbackDays)}
            disabled={loading}
            className="secondary-button"
            style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '7px 14px', fontSize: 13, cursor: 'pointer' }}
            title="Refresh billing telemetry"
          >
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="inline-error" style={{ marginBottom: 20, display: 'flex', alignItems: 'center', gap: 8, padding: '12px 16px', background: 'var(--danger-soft)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--danger)' }}>
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* KPI Cards Row */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16, marginBottom: 24 }}>
        {/* Total Cost Card */}
        <div className="admin-stat-card" style={{ padding: 20, borderRadius: 12, border: '1px solid var(--border)', background: 'var(--surface)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Estimated Cost</span>
            <span style={{ padding: 6, background: 'rgba(16, 185, 129, 0.12)', color: 'var(--success)', borderRadius: 8 }}><DollarSign size={16} /></span>
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, color: 'var(--text-strong)' }}>
            ${totalCostUsd.toFixed(4)}
          </div>
          <div style={{ fontSize: 13, color: 'var(--muted)', marginTop: 4 }}>
            ≈ ₹{totalCostInr.toFixed(2)} INR
          </div>
        </div>

        {/* Total Tokens Card */}
        <div className="admin-stat-card" style={{ padding: 20, borderRadius: 12, border: '1px solid var(--border)', background: 'var(--surface)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Token Volume</span>
            <span style={{ padding: 6, background: 'var(--primary-soft)', color: 'var(--primary)', borderRadius: 8 }}><Layers size={16} /></span>
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, color: 'var(--text-strong)' }}>
            {totalTokens.toLocaleString()}
          </div>
          <div style={{ fontSize: 13, color: 'var(--muted)', marginTop: 4 }}>
            Prompt & completion tokens
          </div>
        </div>

        {/* Requests Card */}
        <div className="admin-stat-card" style={{ padding: 20, borderRadius: 12, border: '1px solid var(--border)', background: 'var(--surface)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>LLM Invocations</span>
            <span style={{ padding: 6, background: 'rgba(139, 92, 246, 0.12)', color: '#8b5cf6', borderRadius: 8 }}><Cpu size={16} /></span>
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, color: 'var(--text-strong)' }}>
            {totalRequests.toLocaleString()}
          </div>
          <div style={{ fontSize: 13, color: 'var(--muted)', marginTop: 4 }}>
            Invocations in past {lookbackDays} days
          </div>
        </div>

        {/* Unit Cost Efficiency */}
        <div className="admin-stat-card" style={{ padding: 20, borderRadius: 12, border: '1px solid var(--border)', background: 'var(--surface)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Cost / 1k Tokens</span>
            <span style={{ padding: 6, background: 'var(--warning-soft)', color: 'var(--warning)', borderRadius: 8 }}><TrendingUp size={16} /></span>
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, color: 'var(--text-strong)' }}>
            ${avgCostPer1k.toFixed(5)}
          </div>
          <div style={{ fontSize: 13, color: 'var(--muted)', marginTop: 4 }}>
            Aggregated cost efficiency
          </div>
        </div>
      </div>

      {/* Provider & Model Matrix Section */}
      <div style={{ background: 'var(--surface)', borderRadius: 12, border: '1px solid var(--border)', padding: 20, marginBottom: 24 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-strong)' }}>
          <CreditCard size={18} style={{ color: 'var(--primary)' }} />
          <span>Provider & Model Consumption Matrix</span>
        </h2>

        {!data?.by_provider_model || data.by_provider_model.length === 0 ? (
          <div style={{ padding: '36px 0', textAlign: 'center', color: 'var(--muted)', fontSize: 14 }}>
            No token activity recorded in the selected {lookbackDays}-day window.
          </div>
        ) : (
          <div className="table-wrapper" style={{ overflowX: 'auto' }}>
            <table className="admin-table" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 14 }}>
              <thead>
                <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left', color: 'var(--muted)' }}>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Provider</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Model</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600, textAlign: 'right' }}>Requests</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600, textAlign: 'right' }}>Tokens</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600, textAlign: 'right' }}>Share (%)</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600, textAlign: 'right' }}>Cost (USD)</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600, textAlign: 'right' }}>Cost (INR)</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Tier Badge</th>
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
                    <tr key={`${row.provider}-${row.model}-${idx}`} style={{ borderBottom: '1px solid var(--border)' }}>
                      <td style={{ padding: '12px' }}>
                        <span
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            padding: '3px 8px',
                            borderRadius: 6,
                            fontSize: 12,
                            fontWeight: 600,
                            background: isGroq ? 'rgba(234, 88, 12, 0.12)' : isOpenRouter ? 'rgba(99, 102, 241, 0.12)' : 'rgba(16, 185, 129, 0.12)',
                            color: isGroq ? '#ea580c' : isOpenRouter ? '#6366f1' : 'var(--success)',
                          }}
                        >
                          {row.provider}
                        </span>
                      </td>
                      <td style={{ padding: '12px', fontFamily: 'monospace', fontSize: 13, fontWeight: 500, color: 'var(--text)' }}>
                        {row.model}
                      </td>
                      <td style={{ padding: '12px', textAlign: 'right', color: 'var(--text)' }}>{row.request_count.toLocaleString()}</td>
                      <td style={{ padding: '12px', textAlign: 'right', fontWeight: 600, color: 'var(--text-strong)' }}>{row.total_tokens.toLocaleString()}</td>
                      <td style={{ padding: '12px', textAlign: 'right', color: 'var(--text)' }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 6 }}>
                          <span>{sharePct}%</span>
                          <div style={{ width: 48, height: 6, background: 'var(--surface-hover)', borderRadius: 3, overflow: 'hidden' }}>
                            <div style={{ width: `${sharePct}%`, height: '100%', background: 'var(--primary)' }} />
                          </div>
                        </div>
                      </td>
                      <td style={{ padding: '12px', textAlign: 'right', fontWeight: 600, color: 'var(--text-strong)' }}>${row.estimated_cost_usd.toFixed(4)}</td>
                      <td style={{ padding: '12px', textAlign: 'right', color: 'var(--muted)' }}>₹{costInr}</td>
                      <td style={{ padding: '12px' }}>
                        <span
                          style={{
                            padding: '2px 8px',
                            borderRadius: 12,
                            fontSize: 11,
                            fontWeight: 500,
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
      </div>

      {/* Department Allocation Breakdown Section */}
      <div style={{ background: 'var(--surface)', borderRadius: 12, border: '1px solid var(--border)', padding: 20, marginBottom: 24 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-strong)' }}>
          <Building2 size={18} style={{ color: 'var(--primary)' }} />
          <span>Department Usage & Cost Allocation</span>
        </h2>

        {!data?.by_department || data.by_department.length === 0 ? (
          <div style={{ padding: '24px 0', textAlign: 'center', color: 'var(--muted)', fontSize: 14 }}>
            Department breakdown will populate as employees execute queries across Engineering, HR, Finance, and Enterprise.
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 16 }}>
            {data.by_department.map((dept) => {
              const deptPct = totalTokens > 0 ? ((dept.total_tokens / totalTokens) * 100).toFixed(1) : '0.0'
              const deptCostInr = (dept.estimated_cost_usd * USD_TO_INR_ESTIMATE).toFixed(2)

              return (
                <div
                  key={dept.department}
                  style={{
                    padding: 16,
                    borderRadius: 10,
                    border: '1px solid var(--border)',
                    background: 'var(--surface-soft)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <span style={{ fontWeight: 600, fontSize: 15, color: 'var(--text-strong)' }}>{dept.department}</span>
                    <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--primary)' }}>{deptPct}% of total</span>
                  </div>

                  <div style={{ width: '100%', height: 6, background: 'var(--surface-hover)', borderRadius: 3, overflow: 'hidden', marginBottom: 12 }}>
                    <div style={{ width: `${deptPct}%`, height: '100%', background: 'var(--primary)' }} />
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 4 }}>
                    <span style={{ color: 'var(--muted)' }}>Tokens:</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-strong)' }}>{dept.total_tokens.toLocaleString()}</span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 4 }}>
                    <span style={{ color: 'var(--muted)' }}>Cost:</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-strong)' }}>${dept.estimated_cost_usd.toFixed(4)} (₹{deptCostInr})</span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
                    <span style={{ color: 'var(--muted)' }}>Queries:</span>
                    <span style={{ color: 'var(--text)' }}>{dept.request_count.toLocaleString()}</span>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Observability & Pricing Guardrail Notes */}
      <div style={{ padding: 16, borderRadius: 10, background: 'var(--primary-soft)', border: '1px solid var(--primary-line)', display: 'flex', gap: 12 }}>
        <Info size={20} style={{ color: 'var(--primary)', flexShrink: 0, marginTop: 2 }} />
        <div style={{ fontSize: 13, color: 'var(--text)', lineHeight: 1.5 }}>
          <strong style={{ color: 'var(--text-strong)' }}>Enterprise Pricing & Observability Note:</strong>
          <br />
          Cortex runs dual-tier model orchestration: Fast routing and classification models execute with minimal latency, while heavy synthesis models execute over Groq / OpenRouter with token metering.
          Local ONNX FastEmbed retrieval and PostgreSQL vector lookups execute with zero API cost ($0.00). All estimates reflect standard published API rate cards.
        </div>
      </div>
    </div>
  )
}
