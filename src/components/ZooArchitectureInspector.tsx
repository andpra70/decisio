import { useMemo, useRef, useState } from 'react';
import { Download, ExternalLink, Upload, X } from 'lucide-react';
import { OnnxZooModel } from '../lib/onnxModelZoo';
import { ArchBlock, getZooArchitectureBlueprint } from '../lib/zooArchitectureGraphs';
import {
  formatBytesCompact,
  getZooDownloadEntry,
} from '../lib/zooDownloadCatalog';
import {
  DownloadProgressInfo,
  downloadZooModelToCache,
} from '../lib/opfsModelCache';

interface ZooArchitectureInspectorProps {
  zooModel: OnnxZooModel;
  isRealCached?: boolean;
  onImportRealOnnx: (file: File) => void;
  onRealModelDownloaded: (zooId: string, bytes: Uint8Array) => void;
  onShowLocalProxyGraph: () => void;
}

const KIND_STYLE: Record<ArchBlock['kind'], { stroke: string; badge: string; label: string }> = {
  input: { stroke: 'stroke-sky-600 dark:stroke-sky-400', badge: 'text-sky-700 dark:text-sky-400', label: 'Ingresso' },
  stem: { stroke: 'stroke-indigo-500 dark:stroke-indigo-400', badge: 'text-indigo-700 dark:text-indigo-400', label: 'Stem / Encoder' },
  block: { stroke: 'stroke-blue-600 dark:stroke-blue-400', badge: 'text-blue-700 dark:text-blue-400', label: 'Livelli core' },
  neck: { stroke: 'stroke-amber-500 dark:stroke-amber-400', badge: 'text-amber-700 dark:text-amber-400', label: 'Neck / Pooling' },
  head: { stroke: 'stroke-violet-600 dark:stroke-violet-400', badge: 'text-violet-700 dark:text-violet-400', label: 'Head' },
  output: { stroke: 'stroke-emerald-600 dark:stroke-emerald-400', badge: 'text-emerald-700 dark:text-emerald-400', label: 'Uscita' },
};

export function ZooArchitectureInspector({
  zooModel,
  isRealCached = false,
  onImportRealOnnx,
  onRealModelDownloaded,
  onShowLocalProxyGraph,
}: ZooArchitectureInspectorProps) {
  const blueprint = useMemo(() => getZooArchitectureBlueprint(zooModel), [zooModel]);
  const downloadSpec = useMemo(() => getZooDownloadEntry(zooModel.id), [zooModel.id]);

  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [pinnedId, setPinnedId] = useState<string | null>(blueprint.blocks[2]?.id ?? blueprint.blocks[0]?.id ?? null);
  const [isDownloading, setIsDownloading] = useState(false);
  const [dlProgress, setDlProgress] = useState<DownloadProgressInfo | null>(null);
  const [dlError, setDlError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const handleDownloadReal = async () => {
    if (!downloadSpec?.available || isDownloading) return;
    setDlError(null);
    setIsDownloading(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const res = await downloadZooModelToCache(
        zooModel.id,
        zooModel.name,
        {
          opset: downloadSpec.opset,
          inputShape: zooModel.inputShape,
          outputSummary: zooModel.outputSummary,
        },
        (info) => setDlProgress(info),
        controller.signal,
      );
      onRealModelDownloaded(zooModel.id, res.bytes);
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') {
        setDlError('Download annullato.');
      } else {
        setDlError(err instanceof Error ? err.message : 'Errore durante il download del modello.');
      }
    } finally {
      setIsDownloading(false);
      abortRef.current = null;
    }
  };

  const activeId = hoveredId ?? pinnedId ?? blueprint.blocks[0]?.id;
  const activeBlock = blueprint.blocks.find((b) => b.id === activeId) ?? blueprint.blocks[0];

  const blockW = 164;
  const blockH = 74;
  const gapX = 36;
  const padX = 24;
  const yBase = 86;
  const positions = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    blueprint.blocks.forEach((b, i) => {
      map.set(b.id, { x: padX + i * (blockW + gapX), y: yBase });
    });
    return map;
  }, [blueprint.blocks]);

  const svgWidth = padX * 2 + blueprint.blocks.length * blockW + Math.max(0, blueprint.blocks.length - 1) * gapX;
  const svgHeight = 220;

  return (
    <div className="space-y-4">
      {/* Download real GitHub ONNX model banner */}
      <div className="space-y-3 rounded-xl border border-blue-200 bg-blue-50/60 px-5 py-4 text-xs text-slate-800 dark:border-blue-900/50 dark:bg-blue-950/25 dark:text-slate-100">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-1 max-w-3xl">
            <p className="font-semibold text-slate-900 dark:text-slate-100">
              {isRealCached
                ? `Modello reale ${downloadSpec?.fileName ?? zooModel.name} già salvato nella cache OPFS`
                : `Scarica il vero file .onnx da GitHub (${zooModel.name})`}
            </p>
            <p className="leading-relaxed text-slate-600 dark:text-slate-300">
              {downloadSpec?.available ? (
                <>
                  File ufficiale: <span className="font-mono text-[11px]">{downloadSpec.fileName}</span>{' '}
                  (<strong>{formatBytesCompact(downloadSpec.sizeBytes)}</strong>, {downloadSpec.opset}). Una volta scaricato viene salvato nella <strong>cache OPFS</strong> locale, l’Inspector apre il <strong>grafo binario reale</strong> nodo per nodo e il Player esegue l’inferenza WASM vera su quei pesi.
                </>
              ) : (
                <>
                  {downloadSpec?.note ?? 'File non disponibile nella cartella validated/ di onnx/models.'} Puoi importare manualmente un file <span className="font-mono text-[11px]">.onnx</span> locale.
                </>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {downloadSpec?.available && !isDownloading && (
              <button
                type="button"
                onClick={() => void handleDownloadReal()}
                className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 text-xs font-medium"
              >
                <Download className="h-3.5 w-3.5" />
                <span>
                  {isRealCached
                    ? `Riscarica .onnx (${formatBytesCompact(downloadSpec.sizeBytes)})`
                    : `Scarica .onnx reale (${formatBytesCompact(downloadSpec.sizeBytes)})`}
                </span>
              </button>
            )}
            {isDownloading && (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-red-300 bg-white px-3 text-xs font-medium text-red-700 hover:bg-red-50 dark:border-red-800 dark:bg-slate-900 dark:text-red-300"
              >
                <X className="h-3.5 w-3.5" />
                <span>Annulla</span>
              </button>
            )}
            <a
              href={zooModel.repoUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              <span>GitHub</span>
            </a>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Importa locale</span>
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".onnx"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportRealOnnx(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={onShowLocalProxyGraph}
              className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <span>{isRealCached ? 'Apri grafo reale' : 'Grafo WASM locale'}</span>
            </button>
          </div>
        </div>

        {/* Live download progress bar */}
        {isDownloading && dlProgress && (
          <div className="space-y-1.5 border-t border-blue-200/80 pt-3 dark:border-blue-900/50">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-medium text-blue-900 dark:text-blue-200">
              <span>{dlProgress.stage}</span>
              <span className="font-mono tabular-nums">
                {formatBytesCompact(dlProgress.receivedBytes)} / {formatBytesCompact(dlProgress.totalBytes)}
                {dlProgress.speedMBps ? ` · ${dlProgress.speedMBps.toFixed(1)} MB/s` : ''}
                {` · ${Math.round(dlProgress.percent)}%`}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-blue-200/70 dark:bg-blue-950">
              <div
                className="h-full rounded-full bg-blue-600 transition-all duration-150 dark:bg-blue-400"
                style={{ width: `${Math.max(2, Math.min(100, dlProgress.percent))}%` }}
              />
            </div>
          </div>
        )}

        {dlError && (
          <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
            {dlError}
          </p>
        )}
      </div>

      {/* KPI Strip */}
      <section className="grid grid-cols-2 divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white sm:grid-cols-5 sm:divide-x sm:divide-y-0 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-900">
        <div className="px-4 py-3">
          <p className="text-xs text-slate-500 dark:text-slate-400">Famiglia</p>
          <p className="mt-0.5 truncate text-xs font-semibold text-slate-900 dark:text-slate-100">
            {blueprint.family}
          </p>
        </div>
        <div className="px-4 py-3">
          <p className="text-xs text-slate-500 dark:text-slate-400">Parametri originali</p>
          <p className="mt-0.5 font-mono text-lg font-semibold text-slate-900 tabular-nums dark:text-slate-100">
            {zooModel.paramsLabel}
          </p>
        </div>
        <div className="px-4 py-3">
          <p className="text-xs text-slate-500 dark:text-slate-400">Input shape</p>
          <p className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
            {zooModel.inputShape}
          </p>
        </div>
        <div className="px-4 py-3">
          <p className="text-xs text-slate-500 dark:text-slate-400">Peso file .onnx</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
            {downloadSpec?.available ? formatBytesCompact(downloadSpec.sizeBytes) : 'n/d'}
          </p>
        </div>
        <div className="px-4 py-3">
          <p className="text-xs text-slate-500 dark:text-slate-400">Opset</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
            {downloadSpec?.opset ?? zooModel.opset}
          </p>
        </div>
      </section>

      {/* Main SVG Architecture Diagram + Hover Details */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-8 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3 dark:border-slate-800">
            <span className="text-xs font-semibold text-slate-800 dark:text-slate-200">
              {blueprint.title} (schema architetturale)
            </span>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              Passa il mouse o clicca su un blocco per ispezionare
            </span>
          </div>

          <div className="overflow-x-auto p-4">
            <svg
              viewBox={`0 0 ${svgWidth} ${svgHeight}`}
              className="h-auto w-full min-w-[780px]"
              onMouseLeave={() => setHoveredId(null)}
            >
              <defs>
                <marker id="zoo-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 8 5 L 0 9 z" className="fill-slate-400 dark:fill-slate-500" />
                </marker>
                <marker id="zoo-skip-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 8 5 L 0 9 z" className="fill-blue-600 dark:fill-blue-400" />
                </marker>
              </defs>

              {blueprint.blocks.slice(0, -1).map((b, i) => {
                const next = blueprint.blocks[i + 1];
                const p1 = positions.get(b.id);
                const p2 = positions.get(next.id);
                if (!p1 || !p2) return null;
                return (
                  <line
                    key={`seq-${b.id}-${next.id}`}
                    x1={p1.x + blockW}
                    y1={p1.y + blockH / 2}
                    x2={p2.x - 4}
                    y2={p2.y + blockH / 2}
                    className="stroke-slate-400 dark:stroke-slate-500"
                    strokeWidth={1.8}
                    markerEnd="url(#zoo-arrow)"
                  />
                );
              })}

              {blueprint.blocks.map((b) => {
                if (!b.skipTo) return null;
                const p1 = positions.get(b.id);
                const p2 = positions.get(b.skipTo);
                if (!p1 || !p2) return null;
                const x1 = p1.x + blockW / 2;
                const x2 = p2.x + blockW / 2;
                const y = p1.y;
                const arcY = y - 48;
                return (
                  <g key={`skip-${b.id}-${b.skipTo}`}>
                    <path
                      d={`M ${x1} ${y} C ${x1} ${arcY}, ${x2} ${arcY}, ${x2} ${y - 4}`}
                      fill="none"
                      className="stroke-blue-600/80 dark:stroke-blue-400/80"
                      strokeWidth={1.6}
                      strokeDasharray="5 4"
                      markerEnd="url(#zoo-skip-arrow)"
                    />
                    <text
                      x={(x1 + x2) / 2}
                      y={arcY + 14}
                      textAnchor="middle"
                      className="fill-blue-700 text-[10px] font-medium dark:fill-blue-300"
                    >
                      skip / concat
                    </text>
                  </g>
                );
              })}

              {blueprint.blocks.map((b) => {
                const pos = positions.get(b.id);
                if (!pos) return null;
                const st = KIND_STYLE[b.kind];
                const isSelected = activeId === b.id;
                return (
                  <g
                    key={b.id}
                    className="cursor-pointer"
                    onMouseEnter={() => setHoveredId(b.id)}
                    onClick={() => setPinnedId(b.id)}
                  >
                    <rect
                      x={pos.x}
                      y={pos.y}
                      width={blockW}
                      height={blockH}
                      rx={10}
                      className={`fill-white transition-all dark:fill-slate-900 ${
                        isSelected ? 'stroke-blue-600 dark:stroke-blue-400' : st.stroke
                      }`}
                      strokeWidth={isSelected ? 2.5 : 1.5}
                    />
                    <text
                      x={pos.x + 12}
                      y={pos.y + 20}
                      className="fill-slate-500 text-[9px] font-semibold uppercase dark:fill-slate-400"
                    >
                      {b.opType}
                    </text>
                    <text
                      x={pos.x + 12}
                      y={pos.y + 39}
                      className="fill-slate-900 text-[11px] font-semibold dark:fill-slate-100"
                    >
                      {b.label.length > 22 ? `${b.label.slice(0, 21)}…` : b.label}
                    </text>
                    <text
                      x={pos.x + 12}
                      y={pos.y + 58}
                      className="fill-slate-500 font-mono text-[9.5px] dark:fill-slate-400"
                    >
                      {b.shape.length > 24 ? `${b.shape.slice(0, 23)}…` : b.shape}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="border-t border-slate-100 px-5 py-3 text-xs text-slate-600 dark:border-slate-800 dark:text-slate-400">
            {blueprint.notes}
          </div>
        </section>

        <aside className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-4 dark:border-slate-800 dark:bg-slate-900">
          {activeBlock && (
            <div className="space-y-3 text-xs">
              <div>
                <p className={`text-[11px] font-semibold ${KIND_STYLE[activeBlock.kind].badge}`}>
                  {KIND_STYLE[activeBlock.kind].label} · {activeBlock.opType}
                </p>
                <h3 className="mt-0.5 text-base font-semibold text-slate-900 dark:text-slate-100">
                  {activeBlock.label}
                </h3>
              </div>

              <p className="leading-relaxed text-slate-700 dark:text-slate-300">
                {activeBlock.purpose}
              </p>

              <dl className="grid grid-cols-2 gap-3 border-t border-slate-200 pt-3 dark:border-slate-800">
                <div>
                  <dt className="text-[11px] text-slate-500">Shape tensore</dt>
                  <dd className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900 dark:text-slate-100">
                    {activeBlock.shape}
                  </dd>
                </div>
                <div>
                  <dt className="text-[11px] text-slate-500">Parametri stimati</dt>
                  <dd className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900 dark:text-slate-100">
                    {activeBlock.paramsHint}
                  </dd>
                </div>
              </dl>

              <div className="border-t border-slate-200 pt-3 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <p className="font-medium text-slate-700 dark:text-slate-300">Percorso ufficiale GitHub</p>
                <p className="mt-0.5 break-all font-mono text-[10px]">
                  validated/{downloadSpec?.relativePath || zooModel.repoPath}
                </p>
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
