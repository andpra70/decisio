import { useMemo, useState } from 'react';
import {
  Check,
  ExternalLink,
  GraduationCap,
  Network,
  Play,
  Search,
} from 'lucide-react';
import { ModelInputModality } from '../types';
import {
  MODALITY_LABELS,
  OUTPUT_KIND_LABELS,
  UnifiedModelSpec,
} from '../lib/unifiedModelRegistry';

interface ModelSelectorPanelProps {
  catalog: UnifiedModelSpec[];
  selectedModel: UnifiedModelSpec;
  onSelectModel: (id: string) => void;
  onOpenInspector: (id: string) => void;
  onOpenPlayer: (id: string) => void;
  onOpenTrainer: (id: string) => void;
}

type FilterTab = 'all' | 'preset' | 'trained' | 'image' | 'text' | 'tabular' | 'audio';

const SOURCE_LABELS: Record<UnifiedModelSpec['sourceKind'], string> = {
  preset: 'ONNX integrato',
  trained: 'Addestrato / Rifinito',
  uploaded: 'File .onnx caricato',
  zoo: 'ONNX Model Zoo',
};

export function ModelSelectorPanel({
  catalog,
  selectedModel,
  onSelectModel,
  onOpenInspector,
  onOpenPlayer,
  onOpenTrainer,
}: ModelSelectorPanelProps) {
  const [filter, setFilter] = useState<FilterTab>('all');
  const [query, setQuery] = useState('');

  const counts = useMemo(() => {
    const byMod: Record<ModelInputModality, number> = {
      image: 0,
      text: 0,
      tabular: 0,
      audio: 0,
    };
    let preset = 0;
    let trained = 0;
    for (const m of catalog) {
      byMod[m.inputModality]++;
      if (m.sourceKind === 'preset') preset++;
      if (m.sourceKind === 'trained') trained++;
    }
    return { total: catalog.length, preset, trained, ...byMod };
  }, [catalog]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return catalog.filter((m) => {
      if (filter === 'preset' && m.sourceKind !== 'preset') return false;
      if (filter === 'trained' && m.sourceKind !== 'trained') return false;
      if (
        (filter === 'image' || filter === 'text' || filter === 'tabular' || filter === 'audio') &&
        m.inputModality !== filter
      ) {
        return false;
      }
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.categoryLabel.toLowerCase().includes(q) ||
        m.task.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q) ||
        m.classLabels.some((c) => c.toLowerCase().includes(q))
      );
    });
  }, [catalog, filter, query]);

  const tabs: Array<{ id: FilterTab; label: string }> = [
    { id: 'all', label: `Tutti (${counts.total})` },
    { id: 'preset', label: `Integrati (${counts.preset})` },
    { id: 'trained', label: `Addestrati (${counts.trained})` },
    { id: 'image', label: `Visione (${counts.image})` },
    { id: 'text', label: `Testo / NLP (${counts.text})` },
    { id: 'tabular', label: `Tabellari (${counts.tabular})` },
    { id: 'audio', label: `Audio (${counts.audio})` },
  ];

  return (
    <div className="space-y-5">
      {/* Header */}
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Scelta modello
        </h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-600 dark:text-slate-400">
          Scegli un modello tra tutti quelli disponibili (visione, rilevamento, volto, stile, testo/NLP, serie numeriche, audio e tuoi modelli addestrati). Il modello selezionato guida automaticamente <strong>Inspector</strong>, <strong>Player</strong> e <strong>Addestra</strong>.
        </p>
      </div>

      {/* Currently Selected Global Model Banner */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="min-w-0 space-y-1">
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Modello attivo selezionato · {SOURCE_LABELS[selectedModel.sourceKind]} · {selectedModel.opset}
            </p>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
              {selectedModel.name}
            </h2>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Ingresso: <strong className="font-medium text-slate-800 dark:text-slate-200">{MODALITY_LABELS[selectedModel.inputModality]}</strong>{' '}
              <span className="font-mono text-[11px]">{selectedModel.inputShapeLabel}</span> · Uscita:{' '}
              <strong className="font-medium text-slate-800 dark:text-slate-200">{OUTPUT_KIND_LABELS[selectedModel.outputKind]}</strong>{' '}
              ({selectedModel.classLabels.length} classi)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onOpenInspector(selectedModel.id)}
              className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-3 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <Network className="h-3.5 w-3.5" />
              <span>Inspector</span>
            </button>
            <button
              type="button"
              onClick={() => onOpenPlayer(selectedModel.id)}
              className="btn-accent inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 text-xs font-semibold"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Apri Player</span>
            </button>
            <button
              type="button"
              onClick={() => onOpenTrainer(selectedModel.id)}
              className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-3 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <GraduationCap className="h-3.5 w-3.5" />
              <span>Addestra / Rifinisci</span>
            </button>
          </div>
        </div>
      </section>

      {/* Filters & Search */}
      <section className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-col gap-3 border-b border-slate-200 px-5 py-3.5 lg:flex-row lg:items-center lg:justify-between dark:border-slate-800">
          <div className="flex items-center gap-1 overflow-x-auto pb-0.5">
            {tabs.map((tab) => {
              const active = filter === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`whitespace-nowrap shrink-0 rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? 'bg-accent-soft text-accent'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          <div className="relative w-full lg:w-72 shrink-0">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Cerca tra tutti i modelli…"
              className="h-9 w-full rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:bg-slate-900"
            />
          </div>
        </div>

        {/* Unified Catalog Grid */}
        <div className="grid grid-cols-1 gap-3 p-5 sm:grid-cols-2 xl:grid-cols-3">
          {filtered.map((m) => {
            const isSelected = m.id === selectedModel.id;
            return (
              <article
                key={m.id}
                onClick={() => onSelectModel(m.id)}
                className={`flex cursor-pointer flex-col justify-between rounded-xl border p-4 transition-colors ${
                  isSelected
                    ? 'border-blue-600 bg-accent-soft/50 dark:bg-accent-soft/25'
                    : 'border-slate-200 bg-slate-50/40 hover:border-slate-300 hover:bg-white dark:border-slate-800 dark:bg-slate-800/30 dark:hover:border-slate-700 dark:hover:bg-slate-800/70'
                }`}
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                        {MODALITY_LABELS[m.inputModality]} · {m.categoryLabel}
                      </p>
                      <h3 className="mt-0.5 truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {m.name}
                      </h3>
                    </div>
                    {isSelected ? (
                      <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-blue-600 text-white">
                        <Check className="h-3.5 w-3.5" />
                      </span>
                    ) : (
                      <span className="font-mono text-[10px] text-slate-400 whitespace-nowrap">
                        {m.paramsLabel}
                      </span>
                    )}
                  </div>

                  <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    {m.description}
                  </p>

                  <div className="mt-2.5 space-y-1 border-t border-slate-200/80 pt-2.5 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <p className="font-mono text-[10px] truncate text-slate-600 dark:text-slate-300">
                      {m.inputShapeLabel} → {m.outputSummary}
                    </p>
                    <p className="truncate">
                      Classi: {m.classLabels.slice(0, 4).join(' · ')}
                      {m.classLabels.length > 4 ? ` (+${m.classLabels.length - 4})` : ''}
                    </p>
                  </div>
                </div>

                <div
                  className="mt-3 flex flex-wrap items-center gap-1.5 pt-1"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    onClick={() => onOpenInspector(m.id)}
                    className="inline-flex h-7 items-center gap-1 whitespace-nowrap rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <Network className="h-3 w-3" />
                    <span>Inspector</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenPlayer(m.id)}
                    className="inline-flex h-7 items-center gap-1 whitespace-nowrap rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <Play className="h-3 w-3" />
                    <span>Player</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenTrainer(m.id)}
                    className="inline-flex h-7 items-center gap-1 whitespace-nowrap rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <GraduationCap className="h-3 w-3" />
                    <span>Addestra</span>
                  </button>
                  {m.repoUrl && (
                    <a
                      href={m.repoUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="ml-auto inline-flex h-7 w-7 items-center justify-center rounded-md text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                      title="Scheda su github.com/onnx/models"
                    >
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              </article>
            );
          })}

          {filtered.length === 0 && (
            <div className="col-span-full py-10 text-center text-xs text-slate-500 dark:text-slate-400">
              Nessun modello trovato con questi filtri.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
