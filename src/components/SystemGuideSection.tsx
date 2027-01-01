import { useState } from 'react';
import { BookOpen, ChevronDown, ChevronUp, Camera, Menu, Network } from 'lucide-react';

interface SystemGuideSectionProps {
  onOpenExamples: () => void;
  onOpenVision: () => void;
  onOpenInspector: () => void;
  onOpenPreferences: () => void;
}

const PIPELINE_STEPS = [
  {
    number: '01.',
    title: 'Acquisizione interamente locale',
    body: 'Quando trascini un file PDF, un’immagine, un CSV/JSON o un testo, la lettura avviene dentro la memoria del browser: PDF.js estrae il testo dalle pagine, il canvas 2D misura pixel, contrasto e bordi delle immagini, e il parser tabellare raccoglie serie numeriche e parole chiave. Nessun file lascia il dispositivo.',
  },
  {
    number: '02.',
    title: 'Estrazione del vettore numerico (16 feature)',
    body: 'Un modello neurale non legge direttamente frasi o immagini grezze: ogni input viene convertito in un tensore di 16 numeri normalizzati tra 0 e 1. Per i documenti misura densità lessicale, indicatori positivi/di rischio/di urgenza, pendenza e volatilità numerica; per le immagini Arcade e Robot misura ingombro, pericolo cromatico caldo, pareti scure e spazio libero nei settori sinistra, centro e destra.',
  },
  {
    number: '03.',
    title: 'Inferenza nel grafo ONNX (WebAssembly)',
    body: 'ONNX (Open Neural Network Exchange) è un formato binario aperto che contiene sia l’architettura matematica del modello sia i pesi numerici. Il runtime onnxruntime-web/wasm esegue il grafo direttamente sul processore locale tramite WebAssembly SIMD in pochi millisecondi, calcolando sia i punteggi grezzi delle classi (logits) sia l’indice di rischio continuo.',
  },
  {
    number: '04.',
    title: 'Calibrazione, grafici e risposte citate',
    body: 'I punteggi grezzi vengono trasformati in probabilità tramite funzione Softmax con temperatura regolabile dal pannello Preferenze. I risultati alimentano in tempo reale i grafici Chart.js, mentre il modulo di domande combina l’esito ONNX con la ricerca locale sulle frasi più pertinenti e con una regressione lineare sulle serie numeriche trovate.',
  },
];

const MODEL_OVERVIEW = [
  {
    name: 'Rischio e Conformità',
    scope: 'Documenti e audit',
    outputs: 'Approvato · Monitoraggio · Revisione · Critico',
    note: 'Valuta anomalie, segnali di rischio e urgenza nei file caricati.',
  },
  {
    name: 'Previsione Trend',
    scope: 'CSV, JSON e serie numeriche',
    outputs: 'Crescita · Stabile · Volatilità · Contrazione',
    note: 'Combina pendenza lineare e dispersione statistica dei valori estratti.',
  },
  {
    name: 'Priorità Documentale',
    scope: 'Smistamento operativo',
    outputs: 'Bassa · Normale · Alta · Immediata',
    note: 'Ordina i file per urgenza e densità informativa.',
  },
  {
    name: 'Guida Arcade',
    scope: 'Visione su schermate di gioco',
    outputs: 'Sposta a sinistra · Avanza · Sposta a destra · Frena / Scudo',
    note: 'Analizza i tre settori del frame e guida la navicella tra gli ostacoli.',
  },
  {
    name: 'Navigazione Robot',
    scope: 'Camera onboard robot mobile',
    outputs: 'Gira a sinistra · Avanza · Gira a destra · Stop / Retromarcia',
    note: 'Distingue corridoi liberi, pareti scure e ostacoli frontali.',
  },
];

export function SystemGuideSection({
  onOpenExamples,
  onOpenVision,
  onOpenInspector,
  onOpenPreferences,
}: SystemGuideSectionProps) {
  const [expanded, setExpanded] = useState(true);

  return (
    <section
      aria-label="Come funziona il sistema e i modelli ONNX"
      className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
    >
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-4">
        <div className="flex items-start gap-3 min-w-0">
          <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
            <BookOpen className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <h1 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
              Come funzionano i modelli ONNX e questo sistema locale
            </h1>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Guida rapida all’architettura locale · Zero servizi esterni · Nessun invio di dati
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-200 px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
        >
          <span>{expanded ? 'Riduci guida' : 'Leggi spiegazione'}</span>
          {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </button>
      </div>

      {expanded && (
        <div className="border-t border-slate-200 px-6 py-6 space-y-6 dark:border-slate-800">
          {/* Intro + clean SVG graph diagram */}
          <div className="grid grid-cols-1 items-center gap-6 lg:grid-cols-12">
            <div className="space-y-2.5 lg:col-span-6">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Cos’è un modello ONNX eseguito nel browser
              </h2>
              <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                <strong>ONNX</strong> significa <em>Open Neural Network Exchange</em>: è uno standard aperto che permette di esportare una rete neurale addestrata (in PyTorch, TensorFlow o scikit-learn) in un unico file binario <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-800 dark:bg-slate-800 dark:text-slate-200">.onnx</code> indipendente dal linguaggio.
              </p>
              <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                In questa app i modelli integrati vengono generati direttamente come file binari ONNX (IR v8, opset 13) e valutati in locale da <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-800 dark:bg-slate-800 dark:text-slate-200">onnxruntime-web/wasm</code>. Non esistono chiamate a server remoti, API esterne o LLM in cloud: ogni calcolo avviene nella CPU del tuo browser, e puoi anche <strong>scaricare i modelli .onnx</strong> o <strong>caricarne uno tuo</strong> dalla pagina Preferenze.
              </p>
            </div>

            <div className="lg:col-span-6">
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/60">
                <p className="mb-3 text-xs font-medium text-slate-600 dark:text-slate-400">
                  Architettura del grafo ONNX attivo (Multi-Layer Perceptron a doppia testa)
                </p>
                <svg
                  viewBox="0 0 640 164"
                  className="h-auto w-full"
                  role="img"
                  aria-label="Diagramma del grafo ONNX: Input 1x16 verso strato nascosto MatMul, Add, ReLU 1x12, poi due teste di uscita: Logits 1x4 con Softmax e Risk Score 1x1 con Sigmoid."
                >
                  {/* Connectors */}
                  <g stroke="currentColor" className="text-slate-300 dark:text-slate-700" strokeWidth={2} fill="none">
                    <line x1="128" y1="82" x2="176" y2="82" />
                    <line x1="322" y1="82" x2="362" y2="82" />
                    <path d="M 362 82 C 384 82, 384 44, 408 44" />
                    <path d="M 362 82 C 384 82, 384 120, 408 120" />
                    <line x1="538" y1="44" x2="564" y2="44" />
                    <line x1="538" y1="120" x2="564" y2="120" />
                  </g>

                  {/* Input node */}
                  <rect x="8" y="48" width="120" height="68" rx="10" className="fill-white stroke-slate-300 dark:fill-slate-900 dark:stroke-slate-700" strokeWidth={1.5} />
                  <text x="68" y="74" textAnchor="middle" className="fill-slate-900 text-[12px] font-semibold dark:fill-slate-100">Input tensor</text>
                  <text x="68" y="94" textAnchor="middle" className="fill-slate-500 font-mono text-[11px] dark:fill-slate-400">[1, 16] float32</text>

                  {/* Hidden layer node */}
                  <rect x="176" y="44" width="146" height="76" rx="10" className="fill-white stroke-blue-500 dark:fill-slate-900 dark:stroke-blue-400" strokeWidth={1.5} />
                  <text x="249" y="70" textAnchor="middle" className="fill-slate-900 text-[12px] font-semibold dark:fill-slate-100">Strato nascosto</text>
                  <text x="249" y="88" textAnchor="middle" className="fill-slate-600 font-mono text-[10px] dark:fill-slate-300">MatMul · Add · ReLU</text>
                  <text x="249" y="106" textAnchor="middle" className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400">[1, 12]</text>

                  {/* Logits head */}
                  <rect x="408" y="14" width="130" height="60" rx="10" className="fill-white stroke-slate-300 dark:fill-slate-900 dark:stroke-slate-700" strokeWidth={1.5} />
                  <text x="473" y="38" textAnchor="middle" className="fill-slate-900 text-[11.5px] font-semibold dark:fill-slate-100">Classi (logits)</text>
                  <text x="473" y="56" textAnchor="middle" className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400">MatMul+Add [1, 4]</text>

                  {/* Risk head */}
                  <rect x="408" y="90" width="130" height="60" rx="10" className="fill-white stroke-slate-300 dark:fill-slate-900 dark:stroke-slate-700" strokeWidth={1.5} />
                  <text x="473" y="114" textAnchor="middle" className="fill-slate-900 text-[11.5px] font-semibold dark:fill-slate-100">Indice di rischio</text>
                  <text x="473" y="132" textAnchor="middle" className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400">Sigmoid [1, 1]</text>

                  {/* Final labels */}
                  <text x="572" y="40" className="fill-slate-800 text-[10.5px] font-semibold dark:fill-slate-200">Softmax</text>
                  <text x="572" y="54" className="fill-slate-500 text-[10px] dark:fill-slate-400">4 probabilità</text>
                  <text x="572" y="116" className="fill-slate-800 text-[10.5px] font-semibold dark:fill-slate-200">0–100%</text>
                  <text x="572" y="130" className="fill-slate-500 text-[10px] dark:fill-slate-400">Rischio</text>
                </svg>
              </div>
            </div>
          </div>

          {/* 4-step pipeline grid */}
          <div className="grid grid-cols-1 gap-5 border-t border-slate-200 pt-5 md:grid-cols-2 lg:grid-cols-4 dark:border-slate-800">
            {PIPELINE_STEPS.map((step) => (
              <div key={step.number} className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {step.number} {step.title}
                </h3>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                  {step.body}
                </p>
              </div>
            ))}
          </div>

          {/* 5 built-in ONNX models compact reference table */}
          <div className="border-t border-slate-200 pt-5 dark:border-slate-800">
            <h2 className="mb-3 text-sm font-semibold text-slate-900 dark:text-slate-100">
              I 5 modelli ONNX inclusi in locale
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="py-2 pr-4 font-medium">Modello</th>
                    <th className="px-3 py-2 font-medium">Ambito</th>
                    <th className="px-3 py-2 font-medium">Classi in uscita</th>
                    <th className="py-2 pl-3 font-medium">Funzione</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                  {MODEL_OVERVIEW.map((m) => (
                    <tr key={m.name}>
                      <td className="py-2.5 pr-4 font-semibold text-slate-900 whitespace-nowrap dark:text-slate-100">
                        {m.name}
                      </td>
                      <td className="px-3 py-2.5 text-slate-600 whitespace-nowrap dark:text-slate-400">
                        {m.scope}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700 dark:text-slate-300">
                        {m.outputs}
                      </td>
                      <td className="py-2.5 pl-3 text-slate-600 dark:text-slate-400">
                        {m.note}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Transparency & CTA bar */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-200 pt-4 dark:border-slate-800">
            <p className="max-w-2xl text-xs leading-relaxed text-slate-500 dark:text-slate-400">
              <strong className="font-semibold text-slate-700 dark:text-slate-200">Nota trasparente:</strong>{' '}
              questi modelli integrati sono classificatori neurali compatti (MLP) progettati per valutazione locale, didattica e velocità istantanea. Non sostituiscono un LLM generativo, ma eseguono un’inferenza ONNX reale e ispezionabile; in Preferenze puoi regolarne pesi, soglia e temperatura oppure caricare un file <code className="font-mono">.onnx</code> personalizzato.
            </p>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={onOpenExamples}
                className="btn-accent inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 text-xs font-medium transition-colors"
              >
                <Menu className="h-3.5 w-3.5" />
                <span>Apri esempi CSV e immagini</span>
              </button>
              <button
                type="button"
                onClick={onOpenVision}
                className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <Camera className="h-3.5 w-3.5" />
                <span>Simulatore Arcade e Robot</span>
              </button>
              <button
                type="button"
                onClick={onOpenInspector}
                className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <Network className="h-3.5 w-3.5" />
                <span>Inspector modello</span>
              </button>
              <button
                type="button"
                onClick={onOpenPreferences}
                className="inline-flex h-9 items-center whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                Calibra modello
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
