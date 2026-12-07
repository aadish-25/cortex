import { useCallback, useEffect, useRef, useState } from 'react'

interface SpeechRecognitionAlternativeLike {
  transcript: string
}

interface SpeechRecognitionResultLike {
  isFinal: boolean
  length: number
  [index: number]: SpeechRecognitionAlternativeLike
}

interface SpeechRecognitionResultListLike {
  length: number
  [index: number]: SpeechRecognitionResultLike
}

interface SpeechRecognitionEventLike extends Event {
  resultIndex: number
  results: SpeechRecognitionResultListLike
}

interface SpeechRecognitionErrorEventLike extends Event {
  error: string
}

interface SpeechRecognitionInstanceLike extends EventTarget {
  continuous: boolean
  interimResults: boolean
  lang: string
  onresult: ((event: SpeechRecognitionEventLike) => void) | null
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null
  onend: (() => void) | null
  start: () => void
  stop: () => void
  abort: () => void
}

type SpeechRecognitionConstructorLike = new () => SpeechRecognitionInstanceLike

interface SpeechWindow extends Window {
  SpeechRecognition?: SpeechRecognitionConstructorLike
  webkitSpeechRecognition?: SpeechRecognitionConstructorLike
}

function getSpeechRecognitionConstructor(): SpeechRecognitionConstructorLike | null {
  if (typeof window === 'undefined') return null
  const speechWindow = window as SpeechWindow
  return speechWindow.SpeechRecognition ?? speechWindow.webkitSpeechRecognition ?? null
}

function mapSpeechErrorMessage(code: string): string | null {
  switch (code) {
    case 'aborted':
    case 'no-speech':
      return null
    case 'not-allowed':
    case 'service-not-allowed':
      return 'Microphone permission denied. Allow microphone access in your browser settings.'
    case 'audio-capture':
      return 'No microphone was detected. Check your audio input device.'
    case 'network':
      return 'Voice recognition could not reach the browser speech service.'
    default:
      return 'Voice input stopped unexpectedly. Please try again.'
  }
}

export function joinTranscriptSegments(base: string, addition: string): string {
  const cleanAddition = addition.trim()
  if (!cleanAddition) return base
  if (!base) return cleanAddition
  return /\s$/.test(base) ? `${base}${cleanAddition}` : `${base} ${cleanAddition}`
}

export interface UseSpeechRecognitionOptions {
  lang?: string
  onFinalTranscript?: (transcript: string) => void
  onError?: (message: string, code: string) => void
}

export interface UseSpeechRecognitionReturn {
  isSupported: boolean
  isListening: boolean
  interimTranscript: string
  startListening: () => void
  stopListening: () => void
  cancelListening: () => void
  toggleListening: () => void
}

export function useSpeechRecognition(
  options: UseSpeechRecognitionOptions = {},
): UseSpeechRecognitionReturn {
  const { lang, onFinalTranscript, onError } = options
  const [isSupported] = useState<boolean>(() => Boolean(getSpeechRecognitionConstructor()))
  const [isListening, setIsListening] = useState(false)
  const [interimTranscript, setInterimTranscript] = useState('')

  const recognitionRef = useRef<SpeechRecognitionInstanceLike | null>(null)
  const onFinalRef = useRef(onFinalTranscript)
  const onErrorRef = useRef(onError)

  useEffect(() => {
    onFinalRef.current = onFinalTranscript
  }, [onFinalTranscript])

  useEffect(() => {
    onErrorRef.current = onError
  }, [onError])

  const cleanupInstance = useCallback(() => {
    const instance = recognitionRef.current
    if (!instance) return
    instance.onresult = null
    instance.onerror = null
    instance.onend = null
    recognitionRef.current = null
  }, [])

  const cancelListening = useCallback(() => {
    const instance = recognitionRef.current
    if (instance) {
      cleanupInstance()
      try {
        instance.abort()
      } catch {
        // Ignore abort errors when recognition is already inactive.
      }
    }
    setIsListening(false)
    setInterimTranscript('')
  }, [cleanupInstance])

  const stopListening = useCallback(() => {
    const instance = recognitionRef.current
    if (!instance) {
      setIsListening(false)
      setInterimTranscript('')
      return
    }
    try {
      instance.stop()
    } catch {
      cleanupInstance()
      setIsListening(false)
      setInterimTranscript('')
    }
  }, [cleanupInstance])

  const startListening = useCallback(() => {
    const RecognitionCtor = getSpeechRecognitionConstructor()
    if (!RecognitionCtor) {
      onErrorRef.current?.('Voice input is not supported in this browser.', 'unsupported')
      return
    }
    if (recognitionRef.current) return

    const recognition = new RecognitionCtor()
    recognition.continuous = true
    recognition.interimResults = true
    recognition.lang = lang || (typeof navigator !== 'undefined' && navigator.language) || 'en-US'

    recognition.onresult = (event) => {
      let finalChunk = ''
      let interimChunk = ''
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i]
        const text = result[0]?.transcript ?? ''
        if (!text) continue
        if (result.isFinal) {
          finalChunk = joinTranscriptSegments(finalChunk, text)
        } else {
          interimChunk = joinTranscriptSegments(interimChunk, text)
        }
      }
      if (finalChunk) {
        onFinalRef.current?.(finalChunk)
      }
      setInterimTranscript(interimChunk)
    }

    recognition.onerror = (event) => {
      const message = mapSpeechErrorMessage(event.error)
      if (message) {
        onErrorRef.current?.(message, event.error)
      }
      if (event.error !== 'no-speech') {
        cleanupInstance()
        setIsListening(false)
        setInterimTranscript('')
      }
    }

    recognition.onend = () => {
      cleanupInstance()
      setIsListening(false)
      setInterimTranscript('')
    }

    recognitionRef.current = recognition
    try {
      recognition.start()
      setIsListening(true)
      setInterimTranscript('')
    } catch {
      cleanupInstance()
      setIsListening(false)
      setInterimTranscript('')
      onErrorRef.current?.('Could not start microphone capture.', 'start-failed')
    }
  }, [cleanupInstance, lang])

  const toggleListening = useCallback(() => {
    if (isListening) {
      stopListening()
    } else {
      startListening()
    }
  }, [isListening, startListening, stopListening])

  useEffect(() => {
    return () => {
      const instance = recognitionRef.current
      if (!instance) return
      instance.onresult = null
      instance.onerror = null
      instance.onend = null
      recognitionRef.current = null
      try {
        instance.abort()
      } catch {
        // Ignore unmount abort errors.
      }
    }
  }, [])

  return {
    isSupported,
    isListening,
    interimTranscript,
    startListening,
    stopListening,
    cancelListening,
    toggleListening,
  }
}
