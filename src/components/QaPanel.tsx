import { FormEvent, useEffect, useRef, useState } from 'react';
import { ArrowUp, Loader2, Trash2 } from 'lucide-react';
import { QaMessage } from '../types';

interface QaPanelProps {
  messages: QaMessage[];
  onAsk: (question: string) => Promise<void>;
  onClearHistory: () => void;
  isBusy: boolean;
  documentCount: number;
  activeModelName: string;
}

const SUGGESTED_QUESTIONS = [
  'Qual è la valutazione di rischio complessiva dei file caricati?',
  'Prevedi il trend dai dati numerici presenti',
  'Confronta i documenti per ordine di priorità',
  'Riassumi le caratteristiche principali delle immagini',
];

export function QaPanel({
  messages,
  onAsk,
  onClearHistory,
  isBusy,
  documentCount,
  activeModelName,
}: QaPanelProps) {
  const [question, setQuestion] = useState('');
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length, isBusy]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isBusy) return;
    setQuestion('');
    await onAsk(trimmed);
  };

  return (
    <section className="flex h-full flex-col rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Domanda al modello locale
          </h2>
          <p className="mt-0.5 truncate text-xs text-slate-500 dark:text-slate-400">
            {activeModelName} · {documentCount} {documentCount === 1 ? 'documento' : 'documenti'} in contesto
          </p>
        </div>

        {messages.length > 0 && (
          <button
            type="button"
            onClick={onClearHistory}
            className="inline-flex h-8 w-8 items-center justify-center shrink-0 rounded-lg text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
            title="Svuota conversazione"
            aria-label="Svuota conversazione"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4 min-h-[260px] max-h-[420px]">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col justify-center gap-4 py-4">
            <div>
              <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
                Interroga i dati caricati in locale
              </p>
              <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                Ogni domanda viene vettorizzata nel browser e valutata direttamente dal modello ONNX senza inviare file a servizi esterni.
              </p>
            </div>
            <div className="flex flex-col gap-1.5">
              {SUGGESTED_QUESTIONS.map((sq) => (
                <button
                  key={sq}
                  type="button"
                  onClick={() => onAsk(sq)}
                  disabled={isBusy}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-left text-xs text-slate-700 transition-colors hover:border-slate-300 hover:bg-white disabled:opacity-50 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-300 dark:hover:border-slate-700 dark:hover:bg-slate-800"
                >
                  {sq}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
            >
              <div
                className={`max-w-[92%] rounded-xl px-3.5 py-2.5 text-sm leading-relaxed whitespace-pre-line ${
                  msg.role === 'user'
                    ? 'btn-accent font-medium'
                    : 'border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-800 dark:bg-slate-800/60 dark:text-slate-100'
                }`}
              >
                {msg.text}

                {msg.highlights && msg.highlights.length > 0 && (
                  <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-200 pt-2 text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300">
                    {msg.highlights.map((h, i) => (
                      <span key={h.label} className="inline-flex items-center gap-1 font-mono tabular-nums">
                        {i > 0 && <span className="mr-2 text-slate-300 dark:text-slate-600" aria-hidden="true">·</span>}
                        <span className="font-sans text-slate-500 dark:text-slate-400">{h.label}:</span>
                        <strong className="font-semibold text-slate-800 dark:text-slate-100">{h.value}</strong>
                      </span>
                    ))}
                  </div>
                )}

                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-2.5 space-y-1.5 border-t border-slate-200 pt-2 dark:border-slate-700">
                    <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                      Fonti rilevate
                    </p>
                    {msg.citations.map((cit) => (
                      <div key={`${msg.id}-${cit.docId}`} className="text-xs">
                        <span className="font-medium text-slate-700 dark:text-slate-200">
                          {cit.docName}
                        </span>
                        <span className="ml-1.5 font-mono text-[11px] text-slate-400 tabular-nums">
                          {Math.round(cit.relevance * 100)}% pertin.
                        </span>
                        <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-500 dark:text-slate-400">
                          {cit.snippet}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <span className="mt-1 px-1 text-[11px] text-slate-400 tabular-nums">
                {new Date(msg.timestamp).toLocaleTimeString('it-IT', {
                  hour: '2-digit',
                  minute: '2-digit',
                })}
              </span>
            </div>
          ))
        )}

        {isBusy && (
          <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>Inferenza ONNX locale in corso…</span>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-200 p-3 dark:border-slate-800"
      >
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Scrivi una domanda sui file caricati…"
            disabled={isBusy}
            className="h-10 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-slate-500 dark:focus:bg-slate-900"
          />
          <button
            type="submit"
            disabled={isBusy || !question.trim()}
            aria-label="Invia domanda"
            className="btn-accent inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg transition-opacity disabled:opacity-40"
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        </div>
      </form>
    </section>
  );
}
