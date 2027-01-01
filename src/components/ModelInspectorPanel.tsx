import { useEffect, useMemo, useState } from 'react';
import { Download, Pin, PinOff } from 'lucide-react';
import { CustomModelMeta, InferenceResult, ModelPresetId, OnnxModelPreset } from '../types';
import { buildOnnxModelBytes, ONNX_MODEL_PRESETS } from '../lib/onnxModelBuilder';
import {
  InspectedEdge,
  InspectedInitializer,
  InspectedNode,
  inspectOnnxBinary,
} from '../lib/onnxGraphInspector';
import { downloadOnnxModelBytes } from '../lib/onnxEngine';
import { formatFileSize } from '../lib/fileParsers';

interface ModelInspectorPanelProps {
  activeModelId: ModelPresetId;
  latestInference: InferenceResult | null;
  customModelBytes: Uint8Array | null;
  customModelMeta: CustomModelMeta | null;
}

type HoverTarget =
  | { type: 'node'; id: string }
  | { type: 'init'; name: string }
  | { type: 'io'; kind: 'input' | 'output'; name: string }
  | { type: 'edge'; id: string }
  | { type: 'neuron'; layer: 'in' | 'h' | 'c' | 'r'; index: number }
  | { type: 'synapse'; group: 'w1' | 'w2' | 'wr'; from: number; to: number }
  | null;

interface LayoutNode {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  title: string;
  subtitle: string;
  kind: 'input' | 'op' | 'init' | 'output';
  nodeRef?: InspectedNode;
  initRef?: InspectedInitializer;
  ioName?: string;
  ioDims?: number[];
  ioType?: string;
}

function fmtShape(dims: number[]): string {
  if (!dims || dims.length === 0) return 'n/d';
  return `[${dims.join(', ')}]`;
}

function fmtNum(v: number, digits = 3): string {
  return Number.isFinite(v) ? v.toFixed(digits) : '—';
}

function fmtCompact(v: number): string {
  if (!Number.isFinite(v)) return '—';
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

function computeForwardPass(preset: OnnxModelPreset, inputVec: number[]) {
  const x = preset.featureLabels.map((_, i) => inputVec[i] ?? 0.35);
  const hPre = new Array<number>(preset.hiddenDim).fill(0);
  const hAct = new Array<number>(preset.hiddenDim).fill(0);
  for (let j = 0; j < preset.hiddenDim; j++) {
    let sum = preset.b1[j];
    for (let i = 0; i < preset.inputDim; i++) {
      sum += x[i] * preset.w1[i * preset.hiddenDim + j];
    }
    hPre[j] = sum;
    hAct[j] = sum > 0 ? sum : 0;
  }
  const logits = new Array<number>(preset.classes.length).fill(0);
  for (let c = 0; c < preset.classes.length; c++) {
    let sum = preset.b2[c];
    for (let j = 0; j < preset.hiddenDim; j++) {
      sum += hAct[j] * preset.w2[j * preset.classes.length + c];
    }
    logits[c] = sum;
  }
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sumE = exps.reduce((a, b) => a + b, 0) || 1;
  const probs = exps.map((e) => e / sumE);

  let riskRaw = preset.br[0];
  for (let j = 0; j < preset.hiddenDim; j++) {
    riskRaw += hAct[j] * preset.wr[j];
  }
  const risk = 1 / (1 + Math.exp(-riskRaw));
  return { x, hPre, hAct, logits, probs, riskRaw, risk };
}

export function ModelInspectorPanel({
  activeModelId,
  latestInference,
  customModelBytes,
  customModelMeta,
}: ModelInspectorPanelProps) {
  const [selectedId, setSelectedId] = useState<string>(
    activeModelId === 'custom' && customModelBytes ? 'custom' : activeModelId,
  );
  const [viewMode, setViewMode] = useState<'dag' | 'neural'>('dag');
  const [hovered, setHovered] = useState<HoverTarget>(null);
  const [pinned, setPinned] = useState<HoverTarget>(null);
  const [nodeSearch, setNodeSearch] = useState('');
  const [opFilter, setOpFilter] = useState<string>('ALL');
  const [nodePage, setNodePage] = useState(0);

  useEffect(() => {
    setSelectedId(activeModelId === 'custom' && customModelBytes ? 'custom' : activeModelId);
    setHovered(null);
    setPinned(null);
    setNodeSearch('');
    setOpFilter('ALL');
    setNodePage(0);
  }, [activeModelId, customModelBytes, customModelMeta?.fileName]);

  const activePreset = useMemo<OnnxModelPreset | null>(() => {
    if (selectedId === 'custom') return null;
    return ONNX_MODEL_PRESETS.find((p) => p.id === selectedId) ?? ONNX_MODEL_PRESETS[0];
  }, [selectedId]);

  const modelBytes = useMemo<Uint8Array | null>(() => {
    if (selectedId === 'custom') return customModelBytes;
    if (!activePreset) return null;
    return buildOnnxModelBytes(activePreset);
  }, [selectedId, activePreset, customModelBytes]);

  const inspected = useMemo(() => {
    if (!modelBytes) return null;
    try {
      return inspectOnnxBinary(modelBytes);
    } catch {
      return null;
    }
  }, [modelBytes]);

  // Use live input vector from latest inference if matching model, else neutral sample vector
  const liveVector = useMemo(() => {
    if (
      latestInference &&
      ((activePreset && latestInference.modelId === activePreset.id) || selectedId === 'custom') &&
      latestInference.inputVector.length >= 16
    ) {
      return latestInference.inputVector.slice(0, 16);
    }
    return [0.55, 0.42, 0.28, 0.18, 0.5, 0.62, 0.24, 0.58, 0.46, 0.64, 0.35, 0.28, 0.3, 0.7, 0.25, 0.5];
  }, [latestInference, activePreset, selectedId]);

  const forwardPass = useMemo(() => {
    if (!activePreset) return null;
    return computeForwardPass(activePreset, liveVector);
  }, [activePreset, liveVector]);

  const target = hovered ?? pinned;

  const isTargetMatch = (candidate: HoverTarget): boolean => {
    if (!target || !candidate) return false;
    if (target.type !== candidate.type) return false;
    if (target.type === 'node' && candidate.type === 'node') return target.id === candidate.id;
    if (target.type === 'init' && candidate.type === 'init') return target.name === candidate.name;
    if (target.type === 'io' && candidate.type === 'io') return target.kind === candidate.kind && target.name === candidate.name;
    if (target.type === 'edge' && candidate.type === 'edge') return target.id === candidate.id;
    if (target.type === 'neuron' && candidate.type === 'neuron') return target.layer === candidate.layer && target.index === candidate.index;
    if (target.type === 'synapse' && candidate.type === 'synapse') {
      return target.group === candidate.group && target.from === candidate.from && target.to === candidate.to;
    }
    return false;
  };

  const handleTogglePin = (next: HoverTarget) => {
    if (isTargetMatch(next) && pinned && JSON.stringify(pinned) === JSON.stringify(next)) {
      setPinned(null);
    } else {
      setPinned(next);
    }
  };

  // Layout coordinates for the DAG computational graph
  const dagLayout = useMemo(() => {
    if (!inspected) return null;

    const layoutNodes: LayoutNode[] = [];
    const posById = new Map<string, LayoutNode>();

    const isDecisioGraph =
      inspected.nodes.length === 8 &&
      inspected.nodes.some((n) => n.name === 'mm_hidden') &&
      inspected.nodes.some((n) => n.name === 'sigmoid_risk');

    if (isDecisioGraph) {
      const addNode = (ln: LayoutNode) => {
        layoutNodes.push(ln);
        posById.set(ln.id, ln);
      };

      const inp = inspected.inputs[0];
      if (inp) {
        addNode({
          id: `in_${inp.name}`,
          x: 24,
          y: 166,
          w: 118,
          h: 58,
          title: inp.name,
          subtitle: `${inp.dataType} ${fmtShape(inp.dims)}`,
          kind: 'input',
          ioName: inp.name,
          ioDims: inp.dims,
          ioType: inp.dataType,
        });
      }

      const fixedCoords: Record<string, { x: number; y: number }> = {
        mm_hidden: { x: 186, y: 166 },
        add_hidden: { x: 334, y: 166 },
        relu_hidden: { x: 478, y: 166 },
        mm_logits: { x: 642, y: 88 },
        add_logits: { x: 786, y: 88 },
        mm_risk: { x: 642, y: 246 },
        add_risk: { x: 786, y: 246 },
        sigmoid_risk: { x: 928, y: 246 },
      };

      for (const n of inspected.nodes) {
        const c = fixedCoords[n.name] ?? { x: 200, y: 166 };
        addNode({
          id: n.id,
          x: c.x,
          y: c.y,
          w: 116,
          h: 58,
          title: n.opType,
          subtitle: fmtShape(n.outputShape),
          kind: 'op',
          nodeRef: n,
        });
      }

      const initCoords: Record<string, { x: number; y: number }> = {
        W1: { x: 196, y: 76 },
        b1: { x: 344, y: 76 },
        W2: { x: 652, y: 14 },
        b2: { x: 796, y: 14 },
        Wr: { x: 652, y: 336 },
        br: { x: 796, y: 336 },
      };
      for (const init of inspected.initializers) {
        const c = initCoords[init.name] ?? { x: 196, y: 336 };
        addNode({
          id: `init_${init.name}`,
          x: c.x,
          y: c.y,
          w: 96,
          h: 44,
          title: init.name,
          subtitle: fmtShape(init.dims),
          kind: 'init',
          initRef: init,
        });
      }

      const outCoords: Record<string, { x: number; y: number }> = {
        logits: { x: 928, y: 88 },
        risk_score: { x: 1076, y: 246 },
      };
      for (const out of inspected.outputs) {
        const c = outCoords[out.name] ?? { x: 1076, y: 88 };
        addNode({
          id: `out_${out.name}`,
          x: c.x,
          y: c.y,
          w: 118,
          h: 58,
          title: out.name,
          subtitle: `${out.dataType} ${fmtShape(out.dims)}`,
          kind: 'output',
          ioName: out.name,
          ioDims: out.dims,
          ioType: out.dataType,
        });
      }

      return { width: 1218, height: 398, nodes: layoutNodes, posById };
    }

    // Operator counts & filtered window for real-world ONNX graphs (10s - 1000s of nodes)
    const PAGE_SIZE = 48;
    const q = nodeSearch.trim().toLowerCase();
    const filteredNodes = inspected.nodes.filter((n) => {
      if (opFilter !== 'ALL' && n.opType !== opFilter) return false;
      if (q && !n.name.toLowerCase().includes(q) && !n.opType.toLowerCase().includes(q)) return false;
      return true;
    });
    const totalPages = Math.max(1, Math.ceil(filteredNodes.length / PAGE_SIZE));
    const safePage = Math.min(nodePage, totalPages - 1);
    const pageNodes = filteredNodes.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

    const cols = 6;
    const nodeW = 136;
    const nodeH = 56;
    const gapX = 28;
    const gapY = 30;
    const startX = 24;
    const startY = 96;
    const rows = Math.max(1, Math.ceil(pageNodes.length / cols));
    const width = startX * 2 + cols * nodeW + (cols - 1) * gapX;
    const height = startY + rows * nodeH + Math.max(0, rows - 1) * gapY + 96;

    // Input tensors along top-left
    inspected.inputs.slice(0, 6).forEach((inp, idx) => {
      const ln: LayoutNode = {
        id: `in_${inp.name}`,
        x: startX + idx * (nodeW + 18),
        y: 18,
        w: nodeW,
        h: 50,
        title: inp.name.length > 16 ? `${inp.name.slice(0, 15)}…` : inp.name,
        subtitle: `${inp.dataType} ${fmtShape(inp.dims)}`,
        kind: 'input',
        ioName: inp.name,
        ioDims: inp.dims,
        ioType: inp.dataType,
      };
      layoutNodes.push(ln);
      posById.set(ln.id, ln);
    });

    // Wrapped rows of real operator nodes
    pageNodes.forEach((n, idx) => {
      const row = Math.floor(idx / cols);
      const col = idx % cols;
      const ln: LayoutNode = {
        id: n.id,
        x: startX + col * (nodeW + gapX),
        y: startY + row * (nodeH + gapY),
        w: nodeW,
        h: nodeH,
        title: n.opType.length > 16 ? `${n.opType.slice(0, 15)}…` : n.opType,
        subtitle: n.outputShape.length > 0 ? fmtShape(n.outputShape) : (n.name.length > 17 ? `${n.name.slice(0, 16)}…` : n.name),
        kind: 'op',
        nodeRef: n,
      };
      layoutNodes.push(ln);
      posById.set(ln.id, ln);
    });

    // Output tensors along bottom row
    const outY = startY + rows * nodeH + Math.max(0, rows - 1) * gapY + 24;
    inspected.outputs.slice(0, 6).forEach((out, idx) => {
      const ln: LayoutNode = {
        id: `out_${out.name}`,
        x: startX + idx * (nodeW + 18),
        y: outY,
        w: nodeW,
        h: 50,
        title: out.name.length > 16 ? `${out.name.slice(0, 15)}…` : out.name,
        subtitle: `${out.dataType} ${fmtShape(out.dims)}`,
        kind: 'output',
        ioName: out.name,
        ioDims: out.dims,
        ioType: out.dataType,
      };
      layoutNodes.push(ln);
      posById.set(ln.id, ln);
    });

    return { width, height, nodes: layoutNodes, posById };
  }, [inspected, nodeSearch, opFilter, nodePage]);

  const realGraphMeta = useMemo(() => {
    if (!inspected) return null;
    const isDecisio =
      inspected.nodes.length === 8 &&
      inspected.nodes.some((n) => n.name === 'mm_hidden') &&
      inspected.nodes.some((n) => n.name === 'sigmoid_risk');
    const opCounts = new Map<string, number>();
    for (const n of inspected.nodes) {
      opCounts.set(n.opType, (opCounts.get(n.opType) ?? 0) + 1);
    }
    const topOps = [...opCounts.entries()].sort((a, b) => b[1] - a[1]);
    const q = nodeSearch.trim().toLowerCase();
    const filteredCount = inspected.nodes.filter((n) => {
      if (opFilter !== 'ALL' && n.opType !== opFilter) return false;
      if (q && !n.name.toLowerCase().includes(q) && !n.opType.toLowerCase().includes(q)) return false;
      return true;
    }).length;
    const PAGE_SIZE = 48;
    const totalPages = Math.max(1, Math.ceil(filteredCount / PAGE_SIZE));
    return { isDecisio, topOps, filteredCount, totalPages, pageSize: PAGE_SIZE };
  }, [inspected, nodeSearch, opFilter]);

  const edgeHighlighted = (edge: InspectedEdge): boolean => {
    if (!target) return true;
    if (target.type === 'edge') return target.id === edge.id;
    if (target.type === 'node') return edge.fromId === target.id || edge.toId === target.id;
    if (target.type === 'init') return edge.fromId === `init_${target.name}`;
    if (target.type === 'io') {
      return target.kind === 'input'
        ? edge.fromId === `in_${target.name}`
        : edge.toId === `out_${target.name}`;
    }
    return false;
  };

  // Neural Network layout (16 -> 12 -> 4+1) for built-in models
  const neuralLayout = useMemo(() => {
    if (!activePreset) return null;
    const width = 980;
    const height = 500;
    const inX = 185;
    const hX = 500;
    const outX = 795;

    const inCoords = Array.from({ length: activePreset.inputDim }, (_, i) => ({
      x: inX,
      y: 36 + i * ((height - 72) / (activePreset.inputDim - 1)),
    }));
    const hCoords = Array.from({ length: activePreset.hiddenDim }, (_, j) => ({
      x: hX,
      y: 48 + j * ((height - 96) / (activePreset.hiddenDim - 1)),
    }));
    const cCoords = Array.from({ length: activePreset.classes.length }, (_, c) => ({
      x: outX,
      y: 86 + c * 68,
    }));
    const rCoord = { x: outX, y: 404 };

    return { width, height, inCoords, hCoords, cCoords, rCoord };
  }, [activePreset]);

  const renderDetailsContent = () => {
    if (!inspected) {
      return (
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Seleziona un modello ONNX per ispezionare livelli, tensori e connessioni.
        </p>
      );
    }

    if (!target) {
      return (
        <div className="space-y-3 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
          <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Passa il mouse sul grafico
          </p>
          <p>
            Spostati su un <strong>livello</strong>, su un <strong>tensore di pesi</strong>, su un <strong>arco</strong> o su un <strong>singolo neurone/sinapsi</strong> per leggere:
          </p>
          <ul className="list-disc space-y-1 pl-4 text-slate-500 dark:text-slate-400">
            <li>Scopo funzionale e formula matematica del nodo</li>
            <li>Forma esatta (shape) e byte in memoria</li>
            <li>Connessioni in ingresso e in uscita</li>
            <li>Statistiche reali dei pesi (min, max, media, sparsità)</li>
            <li>Valori di attivazione e contributo istantaneo</li>
          </ul>
          <p className="pt-1 text-[11px] text-slate-400">
            Suggerimento: fai clic su qualsiasi elemento per bloccare (fissare) i dettagli.
          </p>
        </div>
      );
    }

    if (target.type === 'node') {
      const node = inspected.nodes.find((n) => n.id === target.id);
      if (!node) return null;
      const incoming = inspected.edges.filter((e) => e.toId === node.id);
      const outgoing = inspected.edges.filter((e) => e.fromId === node.id);
      return (
        <div className="space-y-3 text-xs">
          <div>
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Operatore ONNX · {node.opType}
            </p>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              {node.name}
            </h3>
          </div>
          <p className="leading-relaxed text-slate-700 dark:text-slate-300">{node.purpose}</p>

          <dl className="grid grid-cols-2 gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
            <div>
              <dt className="text-[11px] text-slate-500 dark:text-slate-400">Output shape</dt>
              <dd className="font-mono font-medium text-slate-900 tabular-nums dark:text-slate-100">
                {fmtShape(node.outputShape)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500 dark:text-slate-400">Parametri</dt>
              <dd className="font-mono font-medium text-slate-900 tabular-nums dark:text-slate-100">
                {node.paramCount}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500 dark:text-slate-400">FLOPs stimati</dt>
              <dd className="font-mono font-medium text-slate-900 tabular-nums dark:text-slate-100">
                {node.estimatedFlops}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500 dark:text-slate-400">Buffer uscita</dt>
              <dd className="font-mono font-medium text-slate-900 tabular-nums dark:text-slate-100">
                {node.memoryBytes} B
              </dd>
            </div>
          </dl>

          <div className="space-y-1.5 border-t border-slate-200 pt-3 dark:border-slate-800">
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Connessioni in ingresso ({incoming.length})
            </p>
            {incoming.map((e) => (
              <div key={e.id} className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                ← {e.tensorName} {fmtShape(e.dims)}
              </div>
            ))}
          </div>

          <div className="space-y-1.5 border-t border-slate-200 pt-3 dark:border-slate-800">
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Connessioni in uscita ({outgoing.length})
            </p>
            {outgoing.map((e) => (
              <div key={e.id} className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                → {e.tensorName} {fmtShape(e.dims)}
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (target.type === 'init') {
      const init = inspected.initializers.find((i) => i.name === target.name);
      if (!init) return null;
      return (
        <div className="space-y-3 text-xs">
          <div>
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Tensore addestrabile · {init.dataType}
            </p>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              {init.name}
            </h3>
          </div>
          <p className="leading-relaxed text-slate-700 dark:text-slate-300">
            {init.name.startsWith('W')
              ? 'Matrice dei pesi memorizzata nel file binario .onnx: determina quanto ciascun segnale in ingresso eccita o inibisce il livello successivo.'
              : 'Vettore di bias memorizzato nel file .onnx: sposta la soglia di attivazione di ciascun neurone.'}
          </p>
          <dl className="grid grid-cols-2 gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
            <div>
              <dt className="text-[11px] text-slate-500">Shape</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{fmtShape(init.dims)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Parametri</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{init.stats.count}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Min / Max</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">
                {fmtNum(init.stats.min, 2)} / {fmtNum(init.stats.max, 2)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Media / Std</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">
                {fmtNum(init.stats.mean, 2)} / {fmtNum(init.stats.std, 2)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Norma L2</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{fmtNum(init.stats.l2Norm, 2)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Sparsità (~0)</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{init.stats.sparsityPct.toFixed(1)}%</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Occupazione</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{init.stats.byteSize} B</dd>
            </div>
          </dl>
        </div>
      );
    }

    if (target.type === 'io') {
      const info =
        target.kind === 'input'
          ? inspected.inputs.find((i) => i.name === target.name)
          : inspected.outputs.find((o) => o.name === target.name);
      if (!info) return null;
      return (
        <div className="space-y-3 text-xs">
          <div>
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              {target.kind === 'input' ? 'Ingresso del grafo' : 'Uscita del grafo'} · {info.dataType}
            </p>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              {info.name}
            </h3>
          </div>
          <p className="leading-relaxed text-slate-700 dark:text-slate-300">
            {target.kind === 'input'
              ? 'Porta di ingresso del file .onnx: riceve il vettore numerico normalizzato generato dall’estrattore locale (documentale o visivo a 3 settori).'
              : info.name === 'risk_score'
                ? 'Uscita continua tra 0 e 1 ottenuta tramite funzione sigmoide per quantificare la criticità complessiva.'
                : 'Uscita vettoriale dei punteggi di classe (logits), poi convertita in probabilità Softmax per i grafici Chart.js.'}
          </p>
          <dl className="grid grid-cols-2 gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
            <div>
              <dt className="text-[11px] text-slate-500">Shape</dt>
              <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{fmtShape(info.dims)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-500">Tipo</dt>
              <dd className="font-mono font-medium text-slate-900 dark:text-slate-100">{info.dataType}</dd>
            </div>
          </dl>
          {target.kind === 'output' && forwardPass && (
            <div className="border-t border-slate-200 pt-3 dark:border-slate-800">
              <p className="mb-1.5 text-[11px] font-medium text-slate-500">Valori correnti</p>
              <p className="font-mono text-[11px] text-slate-800 tabular-nums dark:text-slate-200">
                {info.name === 'risk_score'
                  ? `${(forwardPass.risk * 100).toFixed(1)}% (${forwardPass.risk.toFixed(3)})`
                  : forwardPass.logits.map((v) => v.toFixed(2)).join(' · ')}
              </p>
            </div>
          )}
        </div>
      );
    }

    if (target.type === 'edge') {
      const edge = inspected.edges.find((e) => e.id === target.id);
      if (!edge) return null;
      return (
        <div className="space-y-3 text-xs">
          <div>
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Connessione · {edge.kind === 'weight' ? 'Pesi' : edge.kind === 'bias' ? 'Bias' : edge.kind === 'input' ? 'Ingresso' : edge.kind === 'output' ? 'Uscita' : 'Attivazione'}
            </p>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              {edge.tensorName}
            </h3>
          </div>
          <p className="leading-relaxed text-slate-700 dark:text-slate-300">{edge.purpose}</p>
          <dl className="space-y-2 border-t border-slate-200 pt-3 dark:border-slate-800">
            <div>
              <dt className="text-[11px] text-slate-500">Flusso dati</dt>
              <dd className="font-mono text-[11px] text-slate-900 dark:text-slate-100">
                {edge.fromLabel} → {edge.toLabel}
              </dd>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <dt className="text-[11px] text-slate-500">Shape</dt>
                <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{fmtShape(edge.dims)}</dd>
              </div>
              <div>
                <dt className="text-[11px] text-slate-500">Byte trasferiti</dt>
                <dd className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">{edge.byteSize} B</dd>
              </div>
            </div>
          </dl>
        </div>
      );
    }

    if (target.type === 'neuron' && activePreset && forwardPass) {
      if (target.layer === 'in') {
        const label = activePreset.featureLabels[target.index];
        const val = forwardPass.x[target.index];
        const outgoing = activePreset.b1
          .map((_, j) => ({ j, w: activePreset.w1[target.index * activePreset.hiddenDim + j] }))
          .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
          .slice(0, 4);
        return (
          <div className="space-y-3 text-xs">
            <div>
              <p className="text-[11px] text-slate-500">Neurone di ingresso #{target.index}</p>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">{label}</h3>
            </div>
            <p className="font-mono text-sm font-semibold tabular-nums text-slate-900 dark:text-slate-100">
              Valore live: {val.toFixed(3)}
            </p>
            <div className="space-y-1 border-t border-slate-200 pt-3 dark:border-slate-800">
              <p className="text-[11px] font-medium text-slate-500">Connessioni più forti in uscita</p>
              {outgoing.map((o) => (
                <div key={o.j} className="flex justify-between font-mono text-[11px] tabular-nums">
                  <span>→ Neurone H{o.j + 1}</span>
                  <span className={o.w >= 0 ? 'text-blue-600 dark:text-blue-400' : 'text-red-600 dark:text-red-400'}>
                    {o.w >= 0 ? '+' : ''}{o.w.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        );
      }

      if (target.layer === 'h') {
        const j = target.index;
        const pre = forwardPass.hPre[j];
        const act = forwardPass.hAct[j];
        const bias = activePreset.b1[j];
        const incoming = activePreset.featureLabels
          .map((label, i) => ({
            label,
            w: activePreset.w1[i * activePreset.hiddenDim + j],
            contrib: forwardPass.x[i] * activePreset.w1[i * activePreset.hiddenDim + j],
          }))
          .filter((item) => Math.abs(item.w) > 0.05)
          .sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib))
          .slice(0, 4);
        return (
          <div className="space-y-3 text-xs">
            <div>
              <p className="text-[11px] text-slate-500">Neurone nascosto · ReLU</p>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">H{j + 1}</h3>
            </div>
            <dl className="grid grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
              <div>
                <dt className="font-sans text-slate-500">Bias</dt>
                <dd className="font-medium text-slate-900 dark:text-slate-100">{bias.toFixed(2)}</dd>
              </div>
              <div>
                <dt className="font-sans text-slate-500">Pre-ReLU</dt>
                <dd className="font-medium text-slate-900 dark:text-slate-100">{pre.toFixed(2)}</dd>
              </div>
              <div>
                <dt className="font-sans text-slate-500">Attivazione</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">{act.toFixed(2)}</dd>
              </div>
            </dl>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              {act > 0 ? 'Stato: attivo (trasmette segnale alle uscite).' : 'Stato: spento da ReLU (somma ≤ 0).'}
            </p>
            <div className="space-y-1 border-t border-slate-200 pt-3 dark:border-slate-800">
              <p className="text-[11px] font-medium text-slate-500">Contributi dominanti in ingresso</p>
              {incoming.map((inc) => (
                <div key={inc.label} className="flex justify-between gap-2 text-[11px]">
                  <span className="truncate">{inc.label}</span>
                  <span className={`font-mono tabular-nums ${inc.contrib >= 0 ? 'text-blue-600 dark:text-blue-400' : 'text-red-600 dark:text-red-400'}`}>
                    {inc.contrib >= 0 ? '+' : ''}{inc.contrib.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        );
      }

      if (target.layer === 'c') {
        const c = target.index;
        const spec = activePreset.classes[c];
        return (
          <div className="space-y-3 text-xs">
            <div>
              <p className="text-[11px] text-slate-500">Uscita classe #{c + 1}</p>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">{spec.label}</h3>
            </div>
            <p className="text-slate-600 dark:text-slate-300">{spec.description}</p>
            <dl className="grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 font-mono text-[11px] tabular-nums dark:border-slate-800">
              <div>
                <dt className="font-sans text-slate-500">Bias b2</dt>
                <dd>{activePreset.b2[c].toFixed(2)}</dd>
              </div>
              <div>
                <dt className="font-sans text-slate-500">Logit</dt>
                <dd>{forwardPass.logits[c].toFixed(2)}</dd>
              </div>
              <div>
                <dt className="font-sans text-slate-500">Softmax</dt>
                <dd className="font-semibold">{(forwardPass.probs[c] * 100).toFixed(1)}%</dd>
              </div>
            </dl>
          </div>
        );
      }

      if (target.layer === 'r') {
        return (
          <div className="space-y-3 text-xs">
            <div>
              <p className="text-[11px] text-slate-500">Uscita continua · Sigmoid</p>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">Indice di rischio</h3>
            </div>
            <p className="text-slate-600 dark:text-slate-300">
              Converte una combinazione pesata delle 12 attivazioni nascoste in una probabilità di criticità compresa tra 0% e 100%.
            </p>
            <dl className="grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 font-mono text-[11px] tabular-nums dark:border-slate-800">
              <div>
                <dt className="font-sans text-slate-500">Bias br</dt>
                <dd>{activePreset.br[0].toFixed(2)}</dd>
              </div>
              <div>
                <dt className="font-sans text-slate-500">Raw</dt>
                <dd>{forwardPass.riskRaw.toFixed(2)}</dd>
              </div>
              <div>
                <dt className="font-sans text-slate-500">Rischio</dt>
                <dd className="font-semibold">{(forwardPass.risk * 100).toFixed(1)}%</dd>
              </div>
            </dl>
          </div>
        );
      }
    }

    if (target.type === 'synapse' && activePreset && forwardPass) {
      let w = 0;
      let srcLabel = '';
      let dstLabel = '';
      let srcVal = 0;
      if (target.group === 'w1') {
        w = activePreset.w1[target.from * activePreset.hiddenDim + target.to];
        srcLabel = activePreset.featureLabels[target.from];
        dstLabel = `Neurone H${target.to + 1}`;
        srcVal = forwardPass.x[target.from];
      } else if (target.group === 'w2') {
        w = activePreset.w2[target.from * activePreset.classes.length + target.to];
        srcLabel = `Neurone H${target.from + 1}`;
        dstLabel = activePreset.classes[target.to].label;
        srcVal = forwardPass.hAct[target.from];
      } else {
        w = activePreset.wr[target.from];
        srcLabel = `Neurone H${target.from + 1}`;
        dstLabel = 'Indice di rischio';
        srcVal = forwardPass.hAct[target.from];
      }
      const contrib = srcVal * w;
      return (
        <div className="space-y-3 text-xs">
          <div>
            <p className="text-[11px] font-medium text-slate-500">
              Connessione pesata ({target.group.toUpperCase()})
            </p>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              {srcLabel} → {dstLabel}
            </h3>
          </div>
          <p className="text-slate-600 dark:text-slate-300">
            Ruolo: <strong>{w >= 0 ? 'eccitatorio (rafforza il segnale)' : 'inibitorio (attenuazione o freno)'}</strong>.
          </p>
          <dl className="grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 font-mono text-[11px] tabular-nums dark:border-slate-800">
            <div>
              <dt className="font-sans text-slate-500">Input</dt>
              <dd>{srcVal.toFixed(2)}</dd>
            </div>
            <div>
              <dt className="font-sans text-slate-500">Peso w</dt>
              <dd className={w >= 0 ? 'text-blue-600 dark:text-blue-400' : 'text-red-600 dark:text-red-400'}>
                {w >= 0 ? '+' : ''}{w.toFixed(3)}
              </dd>
            </div>
            <div>
              <dt className="font-sans text-slate-500">x · w</dt>
              <dd className="font-semibold">{contrib >= 0 ? '+' : ''}{contrib.toFixed(3)}</dd>
            </div>
          </dl>
        </div>
      );
    }

    return null;
  };

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Inspector visivo del modello ONNX
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Grafo estratto direttamente dai byte binari <code className="font-mono text-xs">.onnx</code>: esplora livelli, connessioni, tensori e pesi con dettagli al passaggio del mouse.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedId}
            onChange={(e) => {
              setSelectedId(e.target.value);
              setPinned(null);
              setHovered(null);
              if (e.target.value === 'custom') setViewMode('dag');
            }}
            aria-label="Seleziona modello da ispezionare"
            className="h-9 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-800 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          >
            {ONNX_MODEL_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
            {customModelBytes && (
              <option value="custom">
                {customModelMeta?.fileName ?? 'Modello personalizzato'}
              </option>
            )}
          </select>

          <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setViewMode('dag')}
              className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                viewMode === 'dag'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Grafo ONNX
            </button>
            <button
              type="button"
              disabled={!activePreset}
              onClick={() => setViewMode('neural')}
              className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-40 ${
                viewMode === 'neural'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Rete neurale
            </button>
          </div>

          {modelBytes && (
            <button
              type="button"
              onClick={() =>
                downloadOnnxModelBytes(
                  modelBytes,
                  selectedId === 'custom'
                    ? customModelMeta?.fileName ?? 'custom.onnx'
                    : `decisio-${selectedId}.onnx`,
                )
              }
              className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Scarica .onnx</span>
            </button>
          )}
        </div>
      </div>

      {/* Metadata KPI strip inferred directly from ONNX binary */}
      {inspected && (
        <section className="grid grid-cols-2 divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white sm:grid-cols-5 sm:divide-x sm:divide-y-0 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-900">
          <div className="px-4 py-3">
            <p className="text-xs text-slate-500 dark:text-slate-400">Parametri</p>
            <p className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {fmtCompact(inspected.totalParams)}
            </p>
          </div>
          <div className="px-4 py-3">
            <p className="text-xs text-slate-500 dark:text-slate-400">Nodi / Operatori</p>
            <p className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {fmtCompact(inspected.nodes.length)}
            </p>
          </div>
          <div className="px-4 py-3">
            <p className="text-xs text-slate-500 dark:text-slate-400">Connessioni</p>
            <p className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {fmtCompact(inspected.edges.length)}
            </p>
          </div>
          <div className="px-4 py-3">
            <p className="text-xs text-slate-500 dark:text-slate-400">FLOPs / inferenza</p>
            <p className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {fmtCompact(inspected.totalFlops)}
            </p>
          </div>
          <div className="px-4 py-3">
            <p className="text-xs text-slate-500 dark:text-slate-400">File .onnx / Opset</p>
            <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {formatFileSize(inspected.totalBytes)} · v{inspected.opsetVersion || '?'}
            </p>
          </div>
        </section>
      )}

      {/* Real ONNX operator filter & pagination toolbar when inspecting non-Decisio real models */}
      {inspected && realGraphMeta && !realGraphMeta.isDecisio && viewMode === 'dag' && (
        <section className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => { setOpFilter('ALL'); setNodePage(0); }}
                className={`h-7 whitespace-nowrap rounded-md border px-2 text-[11px] font-medium ${
                  opFilter === 'ALL'
                    ? 'border-blue-600 bg-blue-600 text-white'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                }`}
              >
                Tutti ({inspected.nodes.length})
              </button>
              {realGraphMeta.topOps.slice(0, 8).map(([op, count]) => (
                <button
                  key={op}
                  type="button"
                  onClick={() => { setOpFilter(op); setNodePage(0); }}
                  className={`h-7 whitespace-nowrap rounded-md border px-2 text-[11px] font-medium ${
                    opFilter === op
                      ? 'border-blue-600 bg-blue-600 text-white'
                      : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                  }`}
                >
                  {op} <span className="font-mono opacity-75">{count}</span>
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <input
                type="text"
                value={nodeSearch}
                onChange={(e) => { setNodeSearch(e.target.value); setNodePage(0); }}
                placeholder="Cerca livello o op…"
                className="h-7 w-40 rounded-md border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
              {realGraphMeta.totalPages > 1 && (
                <div className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-300">
                  <button
                    type="button"
                    disabled={nodePage <= 0}
                    onClick={() => setNodePage((p) => Math.max(0, p - 1))}
                    className="h-7 rounded-md border border-slate-200 bg-white px-2 font-medium disabled:opacity-40 dark:border-slate-700 dark:bg-slate-800"
                  >
                    ←
                  </button>
                  <span className="px-1 font-mono tabular-nums">
                    {Math.min(nodePage + 1, realGraphMeta.totalPages)}/{realGraphMeta.totalPages}
                  </span>
                  <button
                    type="button"
                    disabled={nodePage >= realGraphMeta.totalPages - 1}
                    onClick={() => setNodePage((p) => Math.min(realGraphMeta.totalPages - 1, p + 1))}
                    className="h-7 rounded-md border border-slate-200 bg-white px-2 font-medium disabled:opacity-40 dark:border-slate-700 dark:bg-slate-800"
                  >
                    →
                  </button>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {/* Main Inspector Workspace: SVG Graph + Hover/Pinned Details Panel */}
      <div className="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-12">
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-8 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3 dark:border-slate-800">
            <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
              {viewMode === 'dag'
                ? `${inspected?.graphName ?? 'grafo'} · IR v${inspected?.irVersion ?? '?'} · ${inspected?.producerName ?? ''}`
                : `Rete densa ${activePreset?.inputDim} → ${activePreset?.hiddenDim} (ReLU) → ${activePreset?.classes.length} classi + 1 rischio`}
            </span>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              {viewMode === 'neural'
                ? 'Blu: peso positivo · Rosso: peso negativo · Spessore: |w|'
                : 'Passa il mouse o fai clic per fissare un livello o arco'}
            </span>
          </div>

          <div className="flex-1 overflow-x-auto p-4">
            {viewMode === 'dag' && dagLayout && inspected && (
              <svg
                viewBox={`0 0 ${dagLayout.width} ${dagLayout.height}`}
                className="h-auto w-full min-w-[760px]"
                onMouseLeave={() => setHovered(null)}
              >
                <defs>
                  <marker id="onnx-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M 0 1 L 8 5 L 0 9 z" className="fill-slate-400 dark:fill-slate-500" />
                  </marker>
                  <marker id="onnx-arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M 0 1 L 8 5 L 0 9 z" fill="var(--accent)" />
                  </marker>
                </defs>

                {/* Directed edges */}
                {inspected.edges.map((edge) => {
                  const from = dagLayout.posById.get(edge.fromId);
                  const to = dagLayout.posById.get(edge.toId);
                  if (!from || !to) return null;

                  const isVerticalInit = edge.kind === 'weight' || edge.kind === 'bias';
                  const x1 = isVerticalInit ? from.x + from.w / 2 : from.x + from.w;
                  const y1 = isVerticalInit
                    ? from.y < to.y ? from.y + from.h : from.y
                    : from.y + from.h / 2;
                  const x2 = isVerticalInit ? to.x + to.w / 2 : to.x;
                  const y2 = isVerticalInit
                    ? from.y < to.y ? to.y : to.y + to.h
                    : to.y + to.h / 2;

                  const active = edgeHighlighted(edge);
                  const isExact = isTargetMatch({ type: 'edge', id: edge.id });
                  const mx = (x1 + x2) / 2;
                  const d = isVerticalInit
                    ? `M ${x1} ${y1} L ${x2} ${y2}`
                    : `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;

                  return (
                    <g
                      key={edge.id}
                      className="cursor-pointer"
                      onMouseEnter={() => setHovered({ type: 'edge', id: edge.id })}
                      onClick={() => handleTogglePin({ type: 'edge', id: edge.id })}
                    >
                      <path d={d} fill="none" stroke="transparent" strokeWidth={12} />
                      <path
                        d={d}
                        fill="none"
                        stroke={isExact ? 'var(--accent)' : active ? 'var(--accent)' : undefined}
                        className={active ? '' : 'stroke-slate-300/40 dark:stroke-slate-700/40'}
                        strokeWidth={isExact ? 2.8 : active ? 1.8 : 1.2}
                        strokeDasharray={isVerticalInit ? '4 3' : undefined}
                        markerEnd={active ? 'url(#onnx-arrow-active)' : 'url(#onnx-arrow)'}
                        opacity={active ? 1 : 0.35}
                      />
                    </g>
                  );
                })}

                {/* Nodes */}
                {dagLayout.nodes.map((ln) => {
                  const candidate: HoverTarget =
                    ln.kind === 'op'
                      ? { type: 'node', id: ln.id }
                      : ln.kind === 'init' && ln.initRef
                        ? { type: 'init', name: ln.initRef.name }
                        : { type: 'io', kind: ln.kind === 'input' ? 'input' : 'output', name: ln.ioName ?? ln.title };

                  const isSelected = isTargetMatch(candidate);
                  const isRelated =
                    !target ||
                    isSelected ||
                    inspected.edges.some(
                      (e) =>
                        edgeHighlighted(e) && (e.fromId === ln.id || e.toId === ln.id),
                    );

                  const borderClass =
                    ln.kind === 'input'
                      ? 'stroke-blue-500 dark:stroke-blue-400'
                      : ln.kind === 'output'
                        ? 'stroke-emerald-600 dark:stroke-emerald-400'
                        : ln.kind === 'init'
                          ? 'stroke-amber-500/70 dark:stroke-amber-400/60'
                          : 'stroke-slate-300 dark:stroke-slate-700';

                  return (
                    <g
                      key={ln.id}
                      className="cursor-pointer transition-opacity"
                      opacity={isRelated ? 1 : 0.3}
                      onMouseEnter={() => setHovered(candidate)}
                      onClick={() => handleTogglePin(candidate)}
                    >
                      <rect
                        x={ln.x}
                        y={ln.y}
                        width={ln.w}
                        height={ln.h}
                        rx={ln.kind === 'init' ? 8 : 10}
                        className={`fill-white dark:fill-slate-900 ${isSelected ? '' : borderClass}`}
                        stroke={isSelected ? 'var(--accent)' : undefined}
                        strokeWidth={isSelected ? 2.5 : 1.5}
                      />
                      <text
                        x={ln.x + ln.w / 2}
                        y={ln.y + (ln.kind === 'init' ? 19 : 25)}
                        textAnchor="middle"
                        className="fill-slate-900 text-[12px] font-semibold dark:fill-slate-100"
                      >
                        {ln.title}
                      </text>
                      <text
                        x={ln.x + ln.w / 2}
                        y={ln.y + (ln.kind === 'init' ? 34 : 43)}
                        textAnchor="middle"
                        className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                      >
                        {ln.subtitle}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}

            {viewMode === 'neural' && neuralLayout && activePreset && forwardPass && (
              <svg
                viewBox={`0 0 ${neuralLayout.width} ${neuralLayout.height}`}
                className="h-auto w-full min-w-[760px]"
                onMouseLeave={() => setHovered(null)}
              >
                {/* W1 edges */}
                {neuralLayout.inCoords.map((ic, i) =>
                  neuralLayout.hCoords.map((hc, j) => {
                    const w = activePreset.w1[i * activePreset.hiddenDim + j];
                    if (Math.abs(w) < 0.08) return null;
                    const syn: HoverTarget = { type: 'synapse', group: 'w1', from: i, to: j };
                    const connected =
                      !target ||
                      isTargetMatch(syn) ||
                      (target.type === 'neuron' && target.layer === 'in' && target.index === i) ||
                      (target.type === 'neuron' && target.layer === 'h' && target.index === j);
                    const exact = isTargetMatch(syn);
                    return (
                      <line
                        key={`w1-${i}-${j}`}
                        x1={ic.x}
                        y1={ic.y}
                        x2={hc.x}
                        y2={hc.y}
                        stroke={w >= 0 ? '#2563EB' : '#DC2626'}
                        strokeWidth={exact ? 3 : Math.min(2.2, 0.4 + Math.abs(w) * 0.55)}
                        opacity={exact ? 1 : connected ? Math.min(0.7, 0.14 + Math.abs(w) * 0.18) : 0.04}
                        className="cursor-pointer"
                        onMouseEnter={() => setHovered(syn)}
                        onClick={() => handleTogglePin(syn)}
                      />
                    );
                  }),
                )}

                {/* W2 edges */}
                {neuralLayout.hCoords.map((hc, j) =>
                  neuralLayout.cCoords.map((cc, c) => {
                    const w = activePreset.w2[j * activePreset.classes.length + c];
                    if (Math.abs(w) < 0.03) return null;
                    const syn: HoverTarget = { type: 'synapse', group: 'w2', from: j, to: c };
                    const connected =
                      !target ||
                      isTargetMatch(syn) ||
                      (target.type === 'neuron' && target.layer === 'h' && target.index === j) ||
                      (target.type === 'neuron' && target.layer === 'c' && target.index === c);
                    const exact = isTargetMatch(syn);
                    return (
                      <line
                        key={`w2-${j}-${c}`}
                        x1={hc.x}
                        y1={hc.y}
                        x2={cc.x}
                        y2={cc.y}
                        stroke={w >= 0 ? '#2563EB' : '#DC2626'}
                        strokeWidth={exact ? 3 : Math.min(2.4, 0.45 + Math.abs(w) * 2.2)}
                        opacity={exact ? 1 : connected ? Math.min(0.8, 0.18 + Math.abs(w) * 0.7) : 0.04}
                        className="cursor-pointer"
                        onMouseEnter={() => setHovered(syn)}
                        onClick={() => handleTogglePin(syn)}
                      />
                    );
                  }),
                )}

                {/* Wr edges */}
                {neuralLayout.hCoords.map((hc, j) => {
                  const w = activePreset.wr[j];
                  if (Math.abs(w) < 0.03) return null;
                  const syn: HoverTarget = { type: 'synapse', group: 'wr', from: j, to: 0 };
                  const connected =
                    !target ||
                    isTargetMatch(syn) ||
                    (target.type === 'neuron' && target.layer === 'h' && target.index === j) ||
                    (target.type === 'neuron' && target.layer === 'r');
                  const exact = isTargetMatch(syn);
                  return (
                    <line
                      key={`wr-${j}`}
                      x1={hc.x}
                      y1={hc.y}
                      x2={neuralLayout.rCoord.x}
                      y2={neuralLayout.rCoord.y}
                      stroke={w >= 0 ? '#D97706' : '#0F766E'}
                      strokeWidth={exact ? 3 : Math.min(2.2, 0.4 + Math.abs(w) * 2)}
                      strokeDasharray="3 2"
                      opacity={exact ? 1 : connected ? 0.45 : 0.04}
                      className="cursor-pointer"
                      onMouseEnter={() => setHovered(syn)}
                      onClick={() => handleTogglePin(syn)}
                    />
                  );
                })}

                {/* Input neurons */}
                {neuralLayout.inCoords.map((pt, i) => {
                  const cand: HoverTarget = { type: 'neuron', layer: 'in', index: i };
                  const selected = isTargetMatch(cand);
                  return (
                    <g
                      key={`in-${i}`}
                      className="cursor-pointer"
                      onMouseEnter={() => setHovered(cand)}
                      onClick={() => handleTogglePin(cand)}
                    >
                      <text
                        x={pt.x - 14}
                        y={pt.y + 3.5}
                        textAnchor="end"
                        className={`text-[10.5px] ${selected ? 'fill-slate-900 font-semibold dark:fill-slate-100' : 'fill-slate-600 dark:fill-slate-400'}`}
                      >
                        {activePreset.featureLabels[i]}
                      </text>
                      <circle
                        cx={pt.x}
                        cy={pt.y}
                        r={selected ? 8 : 6.5}
                        className="fill-white dark:fill-slate-900"
                        stroke={selected ? 'var(--accent)' : '#64748B'}
                        strokeWidth={selected ? 2.5 : 1.5}
                      />
                    </g>
                  );
                })}

                {/* Hidden ReLU neurons */}
                {neuralLayout.hCoords.map((pt, j) => {
                  const cand: HoverTarget = { type: 'neuron', layer: 'h', index: j };
                  const selected = isTargetMatch(cand);
                  const act = forwardPass.hAct[j];
                  const activeFill = Math.min(1, act / 2.2);
                  return (
                    <g
                      key={`h-${j}`}
                      className="cursor-pointer"
                      onMouseEnter={() => setHovered(cand)}
                      onClick={() => handleTogglePin(cand)}
                    >
                      <circle
                        cx={pt.x}
                        cy={pt.y}
                        r={selected ? 13 : 11}
                        fill={act > 0 ? `rgba(37, 99, 235, ${0.18 + activeFill * 0.65})` : 'transparent'}
                        className={act <= 0 ? 'fill-slate-100 dark:fill-slate-800' : ''}
                        stroke={selected ? 'var(--accent)' : act > 0 ? '#2563EB' : '#94A3B8'}
                        strokeWidth={selected ? 2.5 : 1.5}
                      />
                      <text
                        x={pt.x}
                        y={pt.y + 3.5}
                        textAnchor="middle"
                        className={`font-mono text-[9px] font-semibold ${activeFill > 0.55 ? 'fill-white' : 'fill-slate-700 dark:fill-slate-200'}`}
                      >
                        H{j + 1}
                      </text>
                    </g>
                  );
                })}

                {/* Output class neurons */}
                {neuralLayout.cCoords.map((pt, c) => {
                  const cand: HoverTarget = { type: 'neuron', layer: 'c', index: c };
                  const selected = isTargetMatch(cand);
                  const spec = activePreset.classes[c];
                  return (
                    <g
                      key={`c-${c}`}
                      className="cursor-pointer"
                      onMouseEnter={() => setHovered(cand)}
                      onClick={() => handleTogglePin(cand)}
                    >
                      <circle
                        cx={pt.x}
                        cy={pt.y}
                        r={selected ? 14 : 12}
                        fill={spec.color}
                        opacity={0.25 + forwardPass.probs[c] * 0.75}
                        stroke={selected ? '#0F172A' : spec.color}
                        strokeWidth={selected ? 2.5 : 1.5}
                      />
                      <text
                        x={pt.x + 20}
                        y={pt.y - 1}
                        className="fill-slate-900 text-[11.5px] font-semibold dark:fill-slate-100"
                      >
                        {spec.label}
                      </text>
                      <text
                        x={pt.x + 20}
                        y={pt.y + 13}
                        className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                      >
                        {(forwardPass.probs[c] * 100).toFixed(1)}%
                      </text>
                    </g>
                  );
                })}

                {/* Risk output neuron */}
                <g
                  className="cursor-pointer"
                  onMouseEnter={() => setHovered({ type: 'neuron', layer: 'r', index: 0 })}
                  onClick={() => handleTogglePin({ type: 'neuron', layer: 'r', index: 0 })}
                >
                  <circle
                    cx={neuralLayout.rCoord.x}
                    cy={neuralLayout.rCoord.y}
                    r={isTargetMatch({ type: 'neuron', layer: 'r', index: 0 }) ? 15 : 13}
                    fill="#D97706"
                    opacity={0.3 + forwardPass.risk * 0.7}
                    stroke="#B45309"
                    strokeWidth={isTargetMatch({ type: 'neuron', layer: 'r', index: 0 }) ? 2.5 : 1.5}
                  />
                  <text x={neuralLayout.rCoord.x + 20} y={neuralLayout.rCoord.y - 1} className="fill-slate-900 text-[11.5px] font-semibold dark:fill-slate-100">
                    Indice di rischio
                  </text>
                  <text x={neuralLayout.rCoord.x + 20} y={neuralLayout.rCoord.y + 13} className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400">
                    {(forwardPass.risk * 100).toFixed(1)}% (Sigmoid)
                  </text>
                </g>

                {/* Layer column titles */}
                <text x={neuralLayout.inCoords[0].x} y={18} textAnchor="middle" className="fill-slate-500 text-[11px] font-medium dark:fill-slate-400">
                  Input (16)
                </text>
                <text x={neuralLayout.hCoords[0].x} y={18} textAnchor="middle" className="fill-slate-500 text-[11px] font-medium dark:fill-slate-400">
                  Hidden ReLU (12)
                </text>
                <text x={neuralLayout.cCoords[0].x} y={18} textAnchor="middle" className="fill-slate-500 text-[11px] font-medium dark:fill-slate-400">
                  Output (4 + 1)
                </text>
              </svg>
            )}
          </div>
        </section>

        {/* Right sticky details card */}
        <aside className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3 dark:border-slate-800">
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              Dettaglio elemento
            </span>
            {pinned && (
              <button
                type="button"
                onClick={() => setPinned(null)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-accent hover:underline"
              >
                <PinOff className="h-3 w-3" />
                <span>Sblocca</span>
              </button>
            )}
            {!pinned && target && (
              <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                <Pin className="h-3 w-3" />
                <span>Clic per fissare</span>
              </span>
            )}
          </div>

          <div className="flex-1 p-5">{renderDetailsContent()}</div>
        </aside>
      </div>

      {/* Initializers / Weight tensor stats table */}
      {inspected && inspected.initializers.length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Tensori e pesi estratti dal file binario .onnx
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Statistiche reali calcolate direttamente sugli array <code className="font-mono">float32</code> interni al grafo
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="px-5 py-2.5 font-medium">Tensore</th>
                  <th className="px-3 py-2.5 font-medium">Shape</th>
                  <th className="px-3 py-2.5 text-right font-medium">Parametri</th>
                  <th className="px-3 py-2.5 text-right font-medium">Min / Max</th>
                  <th className="px-3 py-2.5 text-right font-medium">Media / Std</th>
                  <th className="px-3 py-2.5 text-right font-medium">Norma L2</th>
                  <th className="px-5 py-2.5 text-right font-medium">Sparsità</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {inspected.initializers.map((init) => {
                  const selected = isTargetMatch({ type: 'init', name: init.name });
                  return (
                    <tr
                      key={init.name}
                      onMouseEnter={() => setHovered({ type: 'init', name: init.name })}
                      onMouseLeave={() => setHovered(null)}
                      onClick={() => handleTogglePin({ type: 'init', name: init.name })}
                      className={`cursor-pointer transition-colors ${
                        selected ? 'bg-accent-soft' : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="px-5 py-2.5 font-mono font-semibold text-slate-900 dark:text-slate-100">
                        {init.name}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-slate-600 tabular-nums dark:text-slate-300">
                        {fmtShape(init.dims)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-700 tabular-nums dark:text-slate-300">
                        {init.stats.count}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-700 tabular-nums dark:text-slate-300">
                        {fmtNum(init.stats.min, 2)} / {fmtNum(init.stats.max, 2)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-700 tabular-nums dark:text-slate-300">
                        {fmtNum(init.stats.mean, 2)} / {fmtNum(init.stats.std, 2)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-700 tabular-nums dark:text-slate-300">
                        {fmtNum(init.stats.l2Norm, 2)}
                      </td>
                      <td className="px-5 py-2.5 text-right font-mono text-slate-700 tabular-nums dark:text-slate-300">
                        {init.stats.sparsityPct.toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
