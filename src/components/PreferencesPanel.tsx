import { useRef } from 'react';
import { Download, RotateCcw, Upload } from 'lucide-react';
import {
  AccentTheme,
  AnswerStyle,
  ChartViewMode,
  CustomModelMeta,
  DensityMode,
  DistributionChartType,
  ModelPresetId,
  UserPreferences,
} from '../types';
import { DOCUMENT_MODEL_PRESETS } from '../lib/onnxModelBuilder';
import { formatFileSize } from '../lib/fileParsers';

interface PreferencesPanelProps {
  preferences: UserPreferences;
  onChange: <K extends keyof UserPreferences>(key: K, value: UserPreferences[K]) => void;
  onReset: () => void;
  onExportJson: () => void;
  onExportCsv: () => void;
  onDownloadActiveOnnx: () => void;
  onUploadCustomOnnx: (file: File) => void;
  customModelMeta: CustomModelMeta | null;
  onClearCustomModel: () => void;
}

function ToggleRow({
  label,
  description,
  checked,
  onToggle,
}: {
  label: string;
  description: string;
  checked: boolean;
  onToggle: () => void;
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-3">
      <div className="min-w-0">
        <p className="text-sm font-medium text-slate-900 dark:text-slate-100">{label}</p>
        <p className="text-xs text-slate-500 dark:text-slate-400">{description}</p>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={onToggle}
        className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full transition-colors ${
          checked ? 'btn-accent' : 'bg-slate-200 dark:bg-slate-700'
        }`}
      >
        <span
          className={`inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition-transform ${
            checked ? 'translate-x-6' : 'translate-x-1'
          }`}
        />
      </button>
    </div>
  );
}

function SliderRow({
  label,
  value,
  displayValue,
  min,
  max,
  step,
  description,
  onChange,
}: {
  label: string;
  value: number;
  displayValue: string;
  min: number;
  max: number;
  step: number;
  description: string;
  onChange: (value: number) => void;
}) {
  return (
    <div className="py-3">
      <div className="flex items-center justify-between gap-2">
        <label className="text-sm font-medium text-slate-900 dark:text-slate-100">{label}</label>
        <span className="font-mono text-xs font-medium text-slate-700 tabular-nums dark:text-slate-300">
          {displayValue}
        </span>
      </div>
      <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{description}</p>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-2.5 h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-200 dark:bg-slate-700"
      />
    </div>
  );
}

const ACCENT_OPTIONS: Array<{ id: AccentTheme; label: string; swatch: string }> = [
  { id: 'cobalt', label: 'Cobalto', swatch: '#1D4ED8' },
  { id: 'teal', label: 'Petrolio', swatch: '#0F766E' },
  { id: 'slate', label: 'Ardesia', swatch: '#334155' },
  { id: 'amber', label: 'Ambra', swatch: '#B45309' },
];

export function PreferencesPanel({
  preferences,
  onChange,
  onReset,
  onExportJson,
  onExportCsv,
  onDownloadActiveOnnx,
  onUploadCustomOnnx,
  customModelMeta,
  onClearCustomModel,
}: PreferencesPanelProps) {
  const onnxInputRef = useRef<HTMLInputElement | null>(null);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Preferenze e controllo modello
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Personalizza aspetto, parametri del motore ONNX locale, grafici Chart.js e gestione dell’archivio nel browser.
          </p>
        </div>

        <button
          type="button"
          onClick={onReset}
          className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-200 bg-white px-3.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Ripristina predefiniti</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Modello ONNX locale */}
        <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Motore decisionale ONNX locale
              </h2>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Seleziona un grafo ONNX integrato oppure importa il tuo file .onnx
              </p>
            </div>
            <button
              type="button"
              onClick={onDownloadActiveOnnx}
              className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-200 px-2.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
              title="Scarica il file binario .onnx attivo"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Esporta .onnx</span>
            </button>
          </div>

          <div className="mt-4 space-y-2">
            {DOCUMENT_MODEL_PRESETS.map((preset) => {
              const active = preferences.activeModelId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onChange('activeModelId', preset.id as ModelPresetId)}
                  className={`w-full rounded-lg border px-3.5 py-2.5 text-left transition-colors ${
                    active
                      ? 'border-blue-600 bg-accent-soft dark:border-blue-400'
                      : 'border-slate-200 bg-slate-50/60 hover:border-slate-300 hover:bg-white dark:border-slate-800 dark:bg-slate-800/40 dark:hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-slate-900 dark:text-slate-100">
                      {preset.name}
                    </span>
                    <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                      {active ? 'Attivo' : 'Seleziona'}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                    {preset.description}
                  </p>
                </button>
              );
            })}
          </div>

          <div className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
            <input
              ref={onnxInputRef}
              type="file"
              accept=".onnx"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadCustomOnnx(f);
                e.target.value = '';
              }}
            />
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0">
                <p className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  {customModelMeta
                    ? `Modello personalizzato: ${customModelMeta.fileName}`
                    : 'Carica modello .onnx personalizzato'}
                </p>
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  {customModelMeta
                    ? `${formatFileSize(customModelMeta.sizeBytes)} · Input: ${customModelMeta.inputNames.join(', ')}`
                    : 'Eseguito interamente tramite WebAssembly SIMD nel browser'}
                </p>
              </div>
              <div className="flex items-center gap-2">
                {customModelMeta && (
                  <button
                    type="button"
                    onClick={onClearCustomModel}
                    className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                  >
                    Rimuovi
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onnxInputRef.current?.click()}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Importa .onnx</span>
                </button>
              </div>
            </div>
          </div>

          <div className="mt-4 divide-y divide-slate-100 border-t border-slate-200 dark:divide-slate-800 dark:border-slate-800">
            <SliderRow
              label="Soglia di confidenza"
              value={preferences.confidenceThreshold}
              displayValue={`${Math.round(preferences.confidenceThreshold * 100)}%`}
              min={0.3}
              max={0.95}
              step={0.01}
              description="Segnala quando la probabilità ONNX scende sotto la soglia scelta"
              onChange={(v) => onChange('confidenceThreshold', v)}
            />
            <SliderRow
              label="Temperatura Softmax"
              value={preferences.softmaxTemperature}
              displayValue={preferences.softmaxTemperature.toFixed(2)}
              min={0.3}
              max={2.0}
              step={0.05}
              description="Valori più bassi rendono le decisioni più nette; più alti attenuano la differenza"
              onChange={(v) => onChange('softmaxTemperature', v)}
            />
            <SliderRow
              label="Peso segnali testuali"
              value={preferences.weightText}
              displayValue={`${preferences.weightText.toFixed(2)}×`}
              min={0.2}
              max={1.8}
              step={0.05}
              description="Incidenza di PDF, testo, lessico e indicatori semantici"
              onChange={(v) => onChange('weightText', v)}
            />
            <SliderRow
              label="Peso segnali numerici"
              value={preferences.weightNumeric}
              displayValue={`${preferences.weightNumeric.toFixed(2)}×`}
              min={0.2}
              max={1.8}
              step={0.05}
              description="Incidenza di trend, volatilità e serie CSV/JSON"
              onChange={(v) => onChange('weightNumeric', v)}
            />
            <SliderRow
              label="Peso segnali visivi"
              value={preferences.weightVisual}
              displayValue={`${preferences.weightVisual.toFixed(2)}×`}
              min={0.2}
              max={1.8}
              step={0.05}
              description="Incidenza di luminosità, contrasto e densità bordi delle immagini"
              onChange={(v) => onChange('weightVisual', v)}
            />
          </div>
        </section>

        <div className="space-y-6">
          {/* Aspetto e interfaccia */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Aspetto e interfaccia
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Tema, colore d’accento e spaziatura dei contenuti
            </p>

            <div className="mt-4 space-y-4">
              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Tema</span>
                <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                  {(['light', 'dark'] as const).map((t) => (
                    <button
                      key={t}
                      type="button"
                      onClick={() => onChange('theme', t)}
                      className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                        preferences.theme === t
                          ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {t === 'light' ? 'Chiaro' : 'Scuro'}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Colore accento</span>
                <div className="flex items-center gap-2">
                  {ACCENT_OPTIONS.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onChange('accent', opt.id)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                        preferences.accent === opt.id
                          ? 'border-slate-900 text-slate-900 dark:border-slate-100 dark:text-slate-100'
                          : 'border-slate-200 text-slate-600 hover:border-slate-300 dark:border-slate-700 dark:text-slate-400'
                      }`}
                    >
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: opt.swatch }}
                      />
                      <span>{opt.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Densità</span>
                <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                  {([
                    { id: 'compact', label: 'Compatta' },
                    { id: 'standard', label: 'Standard' },
                    { id: 'comfortable', label: 'Ampia' },
                  ] as Array<{ id: DensityMode; label: string }>).map((d) => (
                    <button
                      key={d.id}
                      type="button"
                      onClick={() => onChange('density', d.id)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                        preferences.density === d.id
                          ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {d.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* Grafici Chart.js */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Grafici Chart.js
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Comportamento del monitoraggio in tempo reale e aspetto delle visualizzazioni
            </p>

            <div className="mt-4 space-y-3">
              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Vista predefinita</span>
                <select
                  value={preferences.defaultChartView}
                  onChange={(e) => onChange('defaultChartView', e.target.value as ChartViewMode)}
                  className="h-8 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  <option value="realtime">Tempo reale</option>
                  <option value="distribution">Distribuzione</option>
                  <option value="features">Contributi feature</option>
                  <option value="trend">Previsione lineare</option>
                </select>
              </div>

              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Tipo distribuzione</span>
                <select
                  value={preferences.distributionChartType}
                  onChange={(e) => onChange('distributionChartType', e.target.value as DistributionChartType)}
                  className="h-8 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  <option value="bar">Barre</option>
                  <option value="radar">Radar</option>
                  <option value="doughnut">Ciambella</option>
                </select>
              </div>

              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Frequenza live</span>
                <select
                  value={preferences.liveIntervalMs}
                  onChange={(e) => onChange('liveIntervalMs', Number(e.target.value))}
                  className="h-8 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  <option value={1000}>Ogni 1 secondo</option>
                  <option value={2500}>Ogni 2,5 secondi</option>
                  <option value={5000}>Ogni 5 secondi</option>
                  <option value={0}>Solo manuale</option>
                </select>
              </div>
            </div>

            <div className="mt-3 divide-y divide-slate-100 border-t border-slate-200 dark:divide-slate-800 dark:border-slate-800">
              <ToggleRow
                label="Monitoraggio in tempo reale"
                description="Esegue inferenze periodiche locali per aggiornare la serie live"
                checked={preferences.liveMonitorEnabled}
                onToggle={() => onChange('liveMonitorEnabled', !preferences.liveMonitorEnabled)}
              />
              <ToggleRow
                label="Mostra griglia di riferimento"
                description="Visualizza le linee guida orizzontali sui grafici"
                checked={preferences.showChartGrid}
                onToggle={() => onChange('showChartGrid', !preferences.showChartGrid)}
              />
              <ToggleRow
                label="Mostra legenda"
                description="Visualizza l’etichetta di ciascuna serie nel grafico"
                checked={preferences.showChartLegend}
                onToggle={() => onChange('showChartLegend', !preferences.showChartLegend)}
              />
              <ToggleRow
                label="Animazioni fluide"
                description="Transizioni animate quando cambiano dati o filtri"
                checked={preferences.smoothAnimations}
                onToggle={() => onChange('smoothAnimations', !preferences.smoothAnimations)}
              />
            </div>
          </section>

          {/* Risposte e dati locali */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Risposte e archivio locale
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Stile delle risposte, citazioni e salvataggio su questo browser
            </p>

            <div className="mt-4 space-y-3">
              <div className="flex items-center justify-between gap-4">
                <span className="text-sm font-medium text-slate-900 dark:text-slate-100">Stile risposta</span>
                <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                  {([
                    { id: 'concise', label: 'Sintetico' },
                    { id: 'balanced', label: 'Bilanciato' },
                    { id: 'detailed', label: 'Dettagliato' },
                  ] as Array<{ id: AnswerStyle; label: string }>).map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => onChange('answerStyle', s.id)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                        preferences.answerStyle === s.id
                          ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>

              <SliderRow
                label="Citazioni per risposta"
                value={preferences.maxCitations}
                displayValue={`${preferences.maxCitations}`}
                min={1}
                max={6}
                step={1}
                description="Numero massimo di documenti sorgente mostrati sotto ogni risposta"
                onChange={(v) => onChange('maxCitations', v)}
              />
            </div>

            <div className="divide-y divide-slate-100 border-t border-slate-200 dark:divide-slate-800 dark:border-slate-800">
              <ToggleRow
                label="Analisi automatica al caricamento"
                description="Esegue subito l’inferenza ONNX quando trascini un nuovo file"
                checked={preferences.autoAnalyzeOnUpload}
                onToggle={() => onChange('autoAnalyzeOnUpload', !preferences.autoAnalyzeOnUpload)}
              />
              <ToggleRow
                label="Salva cronologia in locale"
                description="Mantiene preferenze e conversazioni nel localStorage del browser"
                checked={preferences.persistHistory}
                onToggle={() => onChange('persistHistory', !preferences.persistHistory)}
              />
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-200 pt-4 dark:border-slate-800">
              <button
                type="button"
                onClick={onExportJson}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3.5 text-xs font-medium text-slate-700 transition-colors hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Esporta report JSON</span>
              </button>
              <button
                type="button"
                onClick={onExportCsv}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3.5 text-xs font-medium text-slate-700 transition-colors hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Esporta metriche CSV</span>
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
