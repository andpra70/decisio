import { useState } from 'react';
import {
  BarChart3,
  Camera,
  Download,
  FileSpreadsheet,
  FileStack,
  GraduationCap,
  Layers,
  LayoutDashboard,
  MessageSquare,
  Network,
  Play,
  ScanSearch,
  SlidersHorizontal,
  Workflow,
  X,
} from 'lucide-react';
import { NavSection } from '../types';
import {
  CSV_EXAMPLES,
  CsvExampleSpec,
  downloadImageAsset,
  downloadTextFile,
  IMAGE_SCENARIOS,
  ImageScenarioSpec,
} from '../lib/exampleDatasets';

interface ExamplesBurgerDrawerProps {
  open: boolean;
  onClose: () => void;
  activeNav: NavSection;
  onNavigate: (section: NavSection) => void;
  onLoadCsvExample: (example: CsvExampleSpec, askQuestion?: boolean) => Promise<void>;
  onLoadAllCsvExamples: () => Promise<void>;
  onOpenImageScenario: (scenario: ImageScenarioSpec) => void;
  onLoadImageIntoDataset: (url: string, fileName: string) => Promise<void>;
}

export function ExamplesBurgerDrawer({
  open,
  onClose,
  activeNav,
  onNavigate,
  onLoadCsvExample,
  onLoadAllCsvExamples,
  onOpenImageScenario,
  onLoadImageIntoDataset,
}: ExamplesBurgerDrawerProps) {
  const [tab, setTab] = useState<'csv' | 'images'>('csv');
  const [loadingId, setLoadingId] = useState<string | null>(null);

  if (!open) return null;

  const navLinks: Array<{ id: NavSection; label: string; icon: typeof LayoutDashboard }> = [
    { id: 'overview', label: 'Analisi', icon: LayoutDashboard },
    { id: 'models', label: 'Scelta modello', icon: Layers },
    { id: 'inspector', label: 'Inspector', icon: Network },
    { id: 'player', label: 'Player', icon: Play },
    { id: 'train', label: 'Addestra', icon: GraduationCap },
    { id: 'documents', label: 'Documenti', icon: FileStack },
    { id: 'vision', label: 'Visione e Robot', icon: Camera },
    { id: 'custom-vision', label: 'Custom Vision', icon: ScanSearch },
    { id: 'graph-builder', label: 'Grafo Cognitivo', icon: Workflow },
    { id: 'charts', label: 'Grafici', icon: BarChart3 },
    { id: 'preferences', label: 'Preferenze', icon: SlidersHorizontal },
  ];

  const handleLoadCsv = async (ex: CsvExampleSpec, ask = false) => {
    setLoadingId(ex.id);
    try {
      await onLoadCsvExample(ex, ask);
      onClose();
    } finally {
      setLoadingId(null);
    }
  };

  const handleLoadAllCsv = async () => {
    setLoadingId('all_csv');
    try {
      await onLoadAllCsvExamples();
      onClose();
    } finally {
      setLoadingId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex bg-slate-950/45 backdrop-blur-[1px]"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Menu esempi e navigazione"
    >
      <aside
        className="flex h-full w-full max-w-xl flex-col border-r border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between gap-4 border-b border-slate-200 px-6 py-4 dark:border-slate-800">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Menu e libreria esempi
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Valuta il modello locale con CSV pronti all’uso e immagini Arcade o Robot
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Chiudi menu esempi"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:hover:bg-slate-800 dark:hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Quick Navigation strip */}
        <div className="border-b border-slate-200 px-6 py-3 dark:border-slate-800">
          <div className="flex flex-wrap items-center gap-1.5">
            {navLinks.map((item) => {
              const Icon = item.icon;
              const active = activeNav === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onNavigate(item.id);
                    onClose();
                  }}
                  className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? 'bg-accent-soft text-accent'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Segmented tabs: CSV vs Images */}
        <div className="flex items-center justify-between gap-3 border-b border-slate-200 px-6 py-3 dark:border-slate-800">
          <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setTab('csv')}
              className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                tab === 'csv'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400'
              }`}
            >
              Dataset CSV ({CSV_EXAMPLES.length})
            </button>
            <button
              type="button"
              onClick={() => setTab('images')}
              className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                tab === 'images'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400'
              }`}
            >
              Immagini Arcade &amp; Robot ({IMAGE_SCENARIOS.length})
            </button>
          </div>

          {tab === 'csv' && (
            <button
              type="button"
              disabled={loadingId !== null}
              onClick={() => void handleLoadAllCsv()}
              className="btn-accent whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50"
            >
              {loadingId === 'all_csv' ? 'Caricamento…' : 'Carica tutti i CSV'}
            </button>
          )}
        </div>

        {/* Content list */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-4">
          {tab === 'csv' ? (
            CSV_EXAMPLES.map((ex) => (
              <article
                key={ex.id}
                className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 dark:border-slate-800 dark:bg-slate-800/40"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <FileSpreadsheet className="mt-0.5 h-4 w-4 shrink-0 text-slate-500 dark:text-slate-400" />
                    <div className="min-w-0">
                      <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {ex.title}
                      </h3>
                      <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                        {ex.category} · {ex.rowCount} righe · {ex.fileName}
                      </p>
                    </div>
                  </div>
                </div>

                <p className="mt-2.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                  {ex.explanation}
                </p>

                <div className="mt-2.5 space-y-1 border-t border-slate-200 pt-2.5 text-[11px] text-slate-500 dark:border-slate-700 dark:text-slate-400">
                  <div>
                    <strong className="font-medium text-slate-700 dark:text-slate-200">Colonne:</strong>{' '}
                    {ex.columns.join(', ')}
                  </div>
                  <div>
                    <strong className="font-medium text-slate-700 dark:text-slate-200">Modello consigliato:</strong>{' '}
                    {ex.recommendedModelLabel} ·{' '}
                    <strong className="font-medium text-slate-700 dark:text-slate-200">Esito atteso:</strong>{' '}
                    {ex.expectedOutcome}
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={loadingId !== null}
                    onClick={() => void handleLoadCsv(ex, false)}
                    className="btn-accent inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium transition-colors disabled:opacity-50"
                  >
                    <Play className="h-3 w-3" />
                    <span>{loadingId === ex.id ? 'Caricamento…' : 'Carica e analizza'}</span>
                  </button>
                  <button
                    type="button"
                    disabled={loadingId !== null}
                    onClick={() => void handleLoadCsv(ex, true)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <MessageSquare className="h-3 w-3" />
                    <span>Carica e chiedi</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadTextFile(ex.content, ex.fileName)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <Download className="h-3 w-3" />
                    <span>Scarica .csv</span>
                  </button>
                </div>
              </article>
            ))
          ) : (
            IMAGE_SCENARIOS.map((sc) => (
              <article
                key={sc.id}
                className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50/60 dark:border-slate-800 dark:bg-slate-800/40"
              >
                <div className="grid grid-cols-1 sm:grid-cols-[148px_1fr]">
                  <div className="aspect-[4/3] bg-slate-900 sm:aspect-auto sm:h-full">
                    <img
                      src={sc.imageUrl}
                      alt={sc.title}
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-cover"
                    />
                  </div>
                  <div className="flex flex-col justify-between p-4">
                    <div>
                      <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                        {sc.domain === 'arcade' ? 'Gioco Arcade' : 'Simulatore Robot'} · Atteso: {sc.expectedAction}
                      </p>
                      <h3 className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {sc.title}
                      </h3>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                        {sc.explanation}
                      </p>
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          onOpenImageScenario(sc);
                          onClose();
                        }}
                        className="btn-accent inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium transition-colors"
                      >
                        <Camera className="h-3 w-3" />
                        <span>Apri simulatore</span>
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          setLoadingId(sc.id);
                          try {
                            await onLoadImageIntoDataset(sc.imageUrl, sc.fileName);
                            onClose();
                          } finally {
                            setLoadingId(null);
                          }
                        }}
                        className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                      >
                        <span>Nel dataset</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void downloadImageAsset(sc.imageUrl, sc.fileName)}
                        className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                        title="Scarica immagine di test"
                      >
                        <Download className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                </div>
              </article>
            ))
          )}
        </div>
      </aside>
    </div>
  );
}
