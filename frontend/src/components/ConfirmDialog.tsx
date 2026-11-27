import { useEffect, useId, useRef } from 'react'
import type { ReactNode } from 'react'
import { AlertTriangle, Info, X } from 'lucide-react'

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'

export interface ConfirmDialogProps {
  title: string
  message: ReactNode
  confirmText?: string
  cancelText?: string
  confirmVariant?: 'danger' | 'primary'
  isBusy?: boolean
  onConfirm: () => void | Promise<void>
  onCancel: () => void
}

export function ConfirmDialog({
  title,
  message,
  confirmText = 'Confirm',
  cancelText = 'Cancel',
  confirmVariant = 'danger',
  isBusy = false,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const titleId = useId()
  const cardRef = useRef<HTMLDivElement>(null)
  const cancelBtnRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    const previouslyFocused = document.activeElement as HTMLElement | null
    cancelBtnRef.current?.focus()
    return () => {
      previouslyFocused?.focus?.()
    }
  }, [])

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape' && !isBusy) {
        e.preventDefault()
        onCancel()
        return
      }
      if (e.key === 'Tab' && cardRef.current) {
        const focusables = Array.from(cardRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR))
        if (focusables.length === 0) {
          e.preventDefault()
          cardRef.current.focus()
          return
        }
        const first = focusables[0]
        const last = focusables[focusables.length - 1]
        if (e.shiftKey) {
          if (document.activeElement === first || !cardRef.current.contains(document.activeElement)) {
            e.preventDefault()
            last.focus()
          }
        } else {
          if (document.activeElement === last || !cardRef.current.contains(document.activeElement)) {
            e.preventDefault()
            first.focus()
          }
        }
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isBusy, onCancel])

  return (
    <div
      className="modal-overlay"
      onClick={() => {
        if (!isBusy) onCancel()
      }}
      role="presentation"
    >
      <div
        ref={cardRef}
        className="modal-card confirm-modal"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {confirmVariant === 'danger' ? (
              <span style={{ color: 'var(--danger, #ef4444)', display: 'flex', flexShrink: 0 }}>
                <AlertTriangle size={18} />
              </span>
            ) : (
              <span style={{ color: 'var(--primary, #3b82f6)', display: 'flex', flexShrink: 0 }}>
                <Info size={18} />
              </span>
            )}
            <h3 id={titleId} style={{ margin: 0, fontSize: 15, fontWeight: 700, color: 'var(--text-strong, var(--text))' }}>
              {title}
            </h3>
          </div>
          <button
            type="button"
            className="icon-button"
            style={{ padding: 4, margin: -4 }}
            disabled={isBusy}
            onClick={onCancel}
            aria-label="Close dialog"
          >
            <X size={16} />
          </button>
        </div>

        <div style={{ margin: '0 0 14px', fontSize: 13, lineHeight: 1.5, color: 'var(--muted)' }}>
          {typeof message === 'string' ? <p style={{ margin: 0 }}>{message}</p> : message}
        </div>

        <div className="modal-actions" style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, paddingTop: 0 }}>
          <button
            ref={cancelBtnRef}
            type="button"
            className="secondary-button"
            disabled={isBusy}
            onClick={onCancel}
          >
            {cancelText}
          </button>
          <button
            type="button"
            className={confirmVariant === 'danger' ? 'danger-button' : 'primary-button'}
            disabled={isBusy}
            onClick={() => void onConfirm()}
          >
            {isBusy ? 'Processing…' : confirmText}
          </button>
        </div>
      </div>
    </div>
  )
}
