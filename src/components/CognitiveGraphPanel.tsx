import { type PointerEvent as ReactPointerEvent, useMemo, useRef, useState } from 'react';
import {
  Download,
  ExternalLink,
  GitBranch,
  Play,
  Plus,
  RotateCcw,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { ModelPresetId, TrainedVisionModel, UserPreferences } from '../types';
import { getZooModelById, ONNX_MODEL_ZOO, ZOO_CATEGORY_LABELS } from '../lib/onnxModelZoo';
import { ONNX_MODEL_PRESETS } from '../lib/onnxModelBuilder';
import { loadPresetSession, runOnnxInference } from '../lib/onnxEngine';
import { extractCustomVisionFeatures, runTrainedVisionPrediction } from '../lib/customVisionTrainer';
import { extractSectorMetricsFromCanvas } from '../lib/visionDecisionEngine';
import { IMAGE_SCENARIOS } from '../lib/exampleDatasets';

export type CognitiveNodeKind = 'input' | 'zoo' | 'preset' | 'custom' | 'logic' | 'output';

export interface CognitiveNode {
  id: string;
  kind: CognitiveNodeKind;
  refId: string; // e.g. 'image', 'text', 'csv', zoo model id, preset id, trained model id, 'fusion', 'threshold', 'decision'
  label: string;
  subtitle: string;
  x: number;
  y: number;
  threshold?: number; // for threshold rule node (0..1)
}

export interface CognitiveEdge {
  id: string;
  from: string;
  to: string;
}

interface NodeExecutionOutput {
  latencyMs: number;
  score: number; // 0..1
  summary: string;
  vector: number[]; // 16-dim
  engineLabel: string;
  passed?: boolean;
}

interface CognitiveGraphPanelProps {
  preferences: UserPreferences;
  trainedModels: TrainedVisionModel[];
  onOpenCustomVision: () => void;
}

const NODE_WIDTH = 216;
const NODE_HEIGHT = 86;

const KIND_STYLES: Record<
  CognitiveNodeKind,
  { accentBar: string; label: string; textClass: string }
> = {
  input: {
    accentBar: 'bg-sky-600',
    label: 'Ingresso',
    textClass: 'text-sky-700 dark:text-sky-400',
  },
  zoo: {
    accentBar: 'bg-indigo-600',
    label: 'ONNX Zoo',
    textClass: 'text-indigo-700 dark:text-indigo-400',
  },
  preset: {
    accentBar: 'bg-blue-600',
    label: 'ONNX Locale',
    textClass: 'text-blue-700 dark:text-blue-400',
  },
  custom: {
    accentBar: 'bg-emerald-600',
    label: 'Custom Vision',
    textClass: 'text-emerald-700 dark:text-emerald-400',
  },
  logic: {
    accentBar: 'bg-amber-600',
    label: 'Logica / Fusione',
    textClass: 'text-amber-700 dark:text-amber-400',
  },
  output: {
    accentBar: 'bg-slate-800 dark:bg-slate-300',
    label: 'Decisione',
    textClass: 'text-slate-700 dark:text-slate-300',
  },
};

interface GraphTemplate {
  id: string;
  name: string;
  description: string;
  nodes: CognitiveNode[];
  edges: CognitiveEdge[];
}

const STARTER_TEMPLATES: GraphTemplate[] = [
  {
    id: 'industrial-qa',
    name: 'Controllo qualità industriale',
    description: 'Super Resolution → YOLOv4 → MobileNet v2 → Regola Soglia → Decisione',
    nodes: [
      { id: 'n_in', kind: 'input', refId: 'image', label: 'Camera linea', subtitle: 'Immagine / Frame', x: 30, y: 180 },
      { id: 'n_sr', kind: 'zoo', refId: 'super-resolution', label: 'Super Resolution', subtitle: '[1,1,224,224] → 3×', x: 280, y: 180 },
      { id: 'n_yolo', kind: 'zoo', refId: 'yolov4', label: 'YOLOv4', subtitle: '[1,416,416,3] → Box', x: 530, y: 100 },
      { id: 'n_mob', kind: 'zoo', refId: 'mobilenet-v2', label: 'MobileNet v2', subtitle: '[1,3,224,224] → 1000', x: 530, y: 260 },
      { id: 'n_fus', kind: 'logic', refId: 'fusion', label: 'Fusione feature', subtitle: 'Media vettori 16-dim', x: 780, y: 180 },
      { id: 'n_rule', kind: 'logic', refId: 'threshold', label: 'Soglia difetto', subtitle: 'Regola If/Else', x: 1030, y: 180, threshold: 0.45 },
      { id: 'n_out', kind: 'output', refId: 'decision', label: 'Esito qualità', subtitle: 'Uscita finale', x: 1280, y: 180 },
    ],
    edges: [
      { id: 'e1', from: 'n_in', to: 'n_sr' },
      { id: 'e2', from: 'n_sr', to: 'n_yolo' },
      { id: 'e3', from: 'n_sr', to: 'n_mob' },
      { id: 'e4', from: 'n_yolo', to: 'n_fus' },
      { id: 'e5', from: 'n_mob', to: 'n_fus' },
      { id: 'e6', from: 'n_fus', to: 'n_rule' },
      { id: 'e7', from: 'n_rule', to: 'n_out' },
    ],
  },
  {
    id: 'robot-multimodal',
    name: 'Robot autonomo multimodale',
    description: 'Camera → FCN-ResNet50 + UltraFace → Fusione → Navigazione Robot → Decisione',
    nodes: [
      { id: 'r_in', kind: 'input', refId: 'image', label: 'Camera onboard', subtitle: 'Immagine / Frame', x: 30, y: 180 },
      { id: 'r_fcn', kind: 'zoo', refId: 'fcn-resnet50', label: 'FCN-ResNet50', subtitle: 'Segmentazione 21 classi', x: 290, y: 95 },
      { id: 'r_uf', kind: 'zoo', refId: 'ultraface-rfb-320', label: 'UltraFace RFB-320', subtitle: 'Rilevamento presenze', x: 290, y: 265 },
      { id: 'r_fus', kind: 'logic', refId: 'fusion', label: 'Fusione sensori', subtitle: 'Aggregazione spaziale', x: 560, y: 180 },
      { id: 'r_nav', kind: 'preset', refId: 'vision-robot', label: 'Navigazione Robot', subtitle: 'ONNX WASM reale', x: 830, y: 180 },
      { id: 'r_out', kind: 'output', refId: 'decision', label: 'Comando motori', subtitle: 'Uscita finale', x: 1100, y: 180 },
    ],
    edges: [
      { id: 're1', from: 'r_in', to: 'r_fcn' },
      { id: 're2', from: 'r_in', to: 'r_uf' },
      { id: 're3', from: 'r_fcn', to: 'r_fus' },
      { id: 're4', from: 'r_uf', to: 'r_fus' },
      { id: 're5', from: 'r_fus', to: 'r_nav' },
      { id: 're6', from: 'r_nav', to: 'r_out' },
    ],
  },
  {
    id: 'content-emotion',
    name: 'Analisi volti ed emozioni',
    description: 'Immagine → UltraFace → ArcFace + Emotion FERPlus → Fusione → Decisione',
    nodes: [
      { id: 'c_in', kind: 'input', refId: 'image', label: 'Immagine input', subtitle: 'Immagine / Frame', x: 30, y: 180 },
      { id: 'c_uf', kind: 'zoo', refId: 'ultraface-rfb-320', label: 'UltraFace RFB-320', subtitle: 'Box volto + confidenza', x: 290, y: 180 },
      { id: 'c_arc', kind: 'zoo', refId: 'arcface', label: 'ArcFace', subtitle: 'Embedding 512-dim', x: 550, y: 95 },
      { id: 'c_emo', kind: 'zoo', refId: 'emotion-ferplus', label: 'Emotion FERPlus', subtitle: '8 espressioni facciali', x: 550, y: 265 },
      { id: 'c_fus', kind: 'logic', refId: 'fusion', label: 'Fusione cognitiva', subtitle: 'Sintesi attributi', x: 820, y: 180 },
      { id: 'c_out', kind: 'output', refId: 'decision', label: 'Profilo scena', subtitle: 'Uscita finale', x: 1090, y: 180 },
    ],
    edges: [
      { id: 'ce1', from: 'c_in', to: 'c_uf' },
      { id: 'ce2', from: 'c_uf', to: 'c_arc' },
      { id: 'ce3', from: 'c_uf', to: 'c_emo' },
      { id: 'ce4', from: 'c_arc', to: 'c_fus' },
      { id: 'ce5', from: 'c_emo', to: 'c_fus' },
      { id: 'ce6', from: 'c_fus', to: 'c_out' },
    ],
  },
];

function topologicalSort(nodes: CognitiveNode[], edges: CognitiveEdge[]): string[] | null {
  const inDegree = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of nodes) {
    inDegree.set(n.id, 0);
    adj.set(n.id, []);
  }
  for (const e of edges) {
    if (!inDegree.has(e.from) || !inDegree.has(e.to)) continue;
    adj.get(e.from)!.push(e.to);
    inDegree.set(e.to, (inDegree.get(e.to) ?? 0) + 1);
  }
  const queue: string[] = [];
  for (const [id, deg] of inDegree.entries()) {
    if (deg === 0) queue.push(id);
  }
  const order: string[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    order.push(id);
    for (const next of adj.get(id) ?? []) {
      const nd = (inDegree.get(next) ?? 0) - 1;
      inDegree.set(next, nd);
      if (nd === 0) queue.push(next);
    }
  }
  return order.length === nodes.length ? order : null;
}

function makeBezierPath(x1: number, y1: number, x2: number, y2: number): string {
  const dx = Math.max(48, Math.abs(x2 - x1) * 0.5);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

async function imageUrlToSectorVector(url: string): Promise<number[]> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Impossibile leggere l’immagine di test.'));
    el.src = url;
  });
  const canvas = document.createElement('canvas');
  canvas.width = 160;
  canvas.height = 120;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return new Array<number>(16).fill(0.25);
  ctx.drawImage(img, 0, 0, 160, 120);
  return extractSectorMetricsFromCanvas(canvas).visionVector;
}

function encodeTextToVector(text: string): number[] {
  const lower = text.toLowerCase();
  const len = Math.min(1, text.length / 240);
  const riskWords = ['rischio', 'critico', 'errore', 'allerta', 'ostacolo', 'anomalia', 'guasto', 'urgente'];
  const posWords = ['ok', 'libero', 'conforme', 'crescita', 'stabile', 'ottimo', 'sicuro'];
  const riskHit = riskWords.filter((w) => lower.includes(w)).length / riskWords.length;
  const posHit = posWords.filter((w) => lower.includes(w)).length / posWords.length;
  const numHit = Math.min(1, (text.match(/\d+/g)?.length ?? 0) / 8);
  return [
    Math.min(1, 0.25 + len * 0.65),
    posHit,
    riskHit,
    Math.min(1, riskHit * 1.2),
    numHit,
    posHit * 0.8,
    riskHit * 0.7,
    len,
    len,
    0.5,
    0.45,
    0.35,
    0,
    1,
    0,
    Math.min(1, 0.35 + len * 0.4),
  ];
}

export function CognitiveGraphPanel({
  preferences,
  trainedModels,
  onOpenCustomVision,
}: CognitiveGraphPanelProps) {
  const [nodes, setNodes] = useState<CognitiveNode[]>(STARTER_TEMPLATES[1].nodes);
  const [edges, setEdges] = useState<CognitiveEdge[]>(STARTER_TEMPLATES[1].edges);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(
    STARTER_TEMPLATES[1].nodes[4]?.id ?? null,
  );

  // Port linking state
  const [linkingFromId, setLinkingFromId] = useState<string | null>(null);
  const [cursorPos, setCursorPos] = useState<{ x: number; y: number } | null>(null);

  // Dragging state
  const dragRef = useRef<{ nodeId: string; offsetX: number; offsetY: number } | null>(null);
  const canvasWrapRef = useRef<HTMLDivElement | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);
  const testImgInputRef = useRef<HTMLInputElement | null>(null);

  // Palette search
  const [paletteQuery, setPaletteQuery] = useState('');
  const [paletteTab, setPaletteTab] = useState<'zoo' | 'local' | 'blocks'>('zoo');

  // Execution state
  const [testImageUrl, setTestImageUrl] = useState<string>(IMAGE_SCENARIOS[3]?.imageUrl ?? IMAGE_SCENARIOS[0].imageUrl);
  const [testImageName, setTestImageName] = useState<string>(IMAGE_SCENARIOS[3]?.title ?? IMAGE_SCENARIOS[0].title);
  const [testPrompt, setTestPrompt] = useState('Verifica percorso e segnala eventuali anomalie o ostacoli');
  const [isRunning, setIsRunning] = useState(false);
  const [execError, setExecError] = useState<string | null>(null);
  const [nodeOutputs, setNodeOutputs] = useState<Record<string, NodeExecutionOutput>>({});
  const [execOrder, setExecOrder] = useState<string[]>([]);

  const selectedNode = useMemo(
    () => nodes.find((n) => n.id === selectedNodeId) ?? null,
    [nodes, selectedNodeId],
  );

  const filteredZoo = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    return ONNX_MODEL_ZOO.filter((m) => {
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.categoryLabel.toLowerCase().includes(q) ||
        m.task.toLowerCase().includes(q)
      );
    });
  }, [paletteQuery]);

  const canvasBounds = useMemo(() => {
    const maxX = nodes.reduce((m, n) => Math.max(m, n.x + NODE_WIDTH + 80), 1320);
    const maxY = nodes.reduce((m, n) => Math.max(m, n.y + NODE_HEIGHT + 90), 500);
    return { width: maxX, height: maxY };
  }, [nodes]);

  const getLocalCanvasPoint = (clientX: number, clientY: number) => {
    const el = canvasWrapRef.current;
    if (!el) return { x: 0, y: 0 };
    const rect = el.getBoundingClientRect();
    return {
      x: clientX - rect.left + el.scrollLeft,
      y: clientY - rect.top + el.scrollTop,
    };
  };

  const addNode = (partial: Omit<CognitiveNode, 'id' | 'x' | 'y'>) => {
    const id = `n_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`;
    const idx = nodes.length;
    const x = 100 + ((idx * 55) % 620);
    const y = 70 + ((idx * 45) % 300);
    const next: CognitiveNode = { ...partial, id, x, y };
    setNodes((prev) => [...prev, next]);
    setSelectedNodeId(id);
  };

  const deleteNode = (id: string) => {
    setNodes((prev) => prev.filter((n) => n.id !== id));
    setEdges((prev) => prev.filter((e) => e.from !== id && e.to !== id));
    if (selectedNodeId === id) setSelectedNodeId(null);
    if (linkingFromId === id) setLinkingFromId(null);
  };

  const loadTemplate = (tpl: GraphTemplate) => {
    setNodes(tpl.nodes.map((n) => ({ ...n })));
    setEdges(tpl.edges.map((e) => ({ ...e })));
    setSelectedNodeId(tpl.nodes[0]?.id ?? null);
    setNodeOutputs({});
    setExecOrder([]);
    setExecError(null);
    setLinkingFromId(null);
  };

  const handleNodePointerDown = (e: ReactPointerEvent<HTMLDivElement>, node: CognitiveNode) => {
    if ((e.target as HTMLElement).closest('button[data-port]')) return;
    const pt = getLocalCanvasPoint(e.clientX, e.clientY);
    dragRef.current = { nodeId: node.id, offsetX: pt.x - node.x, offsetY: pt.y - node.y };
    setSelectedNodeId(node.id);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleNodePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    const pt = getLocalCanvasPoint(e.clientX, e.clientY);
    const { nodeId, offsetX, offsetY } = dragRef.current;
    const nx = Math.max(12, Math.round(pt.x - offsetX));
    const ny = Math.max(12, Math.round(pt.y - offsetY));
    setNodes((prev) => prev.map((n) => (n.id === nodeId ? { ...n, x: nx, y: ny } : n)));
  };

  const handleNodePointerUp = () => {
    dragRef.current = null;
  };

  const handlePortClick = (nodeId: string, side: 'in' | 'out') => {
    if (side === 'out') {
      setLinkingFromId((curr) => (curr === nodeId ? null : nodeId));
      return;
    }
    if (side === 'in' && linkingFromId && linkingFromId !== nodeId) {
      const exists = edges.some((e) => e.from === linkingFromId && e.to === nodeId);
      if (!exists) {
        setEdges((prev) => [
          ...prev,
          { id: `e_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`, from: linkingFromId, to: nodeId },
        ]);
      }
      setLinkingFromId(null);
      setCursorPos(null);
    }
  };

  const handleExportJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      nodes,
      edges,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `decisio-grafo-cognitivo-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (!Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
        throw new Error('Formato JSON non valido.');
      }
      setNodes(parsed.nodes);
      setEdges(parsed.edges);
      setNodeOutputs({});
      setExecOrder([]);
      setExecError(null);
    } catch (err) {
      setExecError(err instanceof Error ? err.message : 'Impossibile importare il grafo JSON.');
    }
  };

  const handleExecuteGraph = async () => {
    setExecError(null);
    if (nodes.length === 0) {
      setExecError('Aggiungi almeno un nodo al grafo.');
      return;
    }

    const order = topologicalSort(nodes, edges);
    if (!order) {
      setExecError('Il grafo contiene un ciclo. Rimuovi una connessione circolare per eseguirlo.');
      return;
    }

    setIsRunning(true);
    setNodeOutputs({});
    setExecOrder(order);

    const results: Record<string, NodeExecutionOutput> = {};
    const nodeMap = new Map(nodes.map((n) => [n.id, n]));

    try {
      for (const id of order) {
        const node = nodeMap.get(id);
        if (!node) continue;

        const upstreamIds = edges.filter((e) => e.to === id).map((e) => e.from);
        const upstreamOutputs = upstreamIds.map((uid) => results[uid]).filter(Boolean);
        const t0 = performance.now();

        if (node.kind === 'input') {
          if (node.refId === 'text') {
            const vec = encodeTextToVector(testPrompt);
            results[id] = {
              latencyMs: Math.max(0.05, performance.now() - t0),
              score: Math.min(1, testPrompt.length / 80),
              summary: `Testo codificato (${testPrompt.length} car.)`,
              vector: vec,
              engineLabel: 'Encoder testo locale',
            };
          } else if (node.refId === 'csv') {
            const vec = [0.62, 0.55, 0.25, 0.3, 0.85, 0.72, 0.28, 0.7, 0.65, 0.5, 0.5, 0.4, 0, 1, 0, 0.6];
            results[id] = {
              latencyMs: Math.max(0.05, performance.now() - t0),
              score: 0.72,
              summary: 'Serie numerica campione (12 punti)',
              vector: vec,
              engineLabel: 'Parser CSV locale',
            };
          } else {
            const vec = await imageUrlToSectorVector(testImageUrl);
            results[id] = {
              latencyMs: Math.max(0.05, performance.now() - t0),
              score: Math.max(0.1, 1 - vec[1] * 0.5),
              summary: `Frame: ${testImageName}`,
              vector: vec,
              engineLabel: 'Canvas 2D pixel reader',
            };
          }
        } else if (node.kind === 'zoo') {
          const zoo = getZooModelById(node.refId);
          const vec =
            zoo.visionCompatible
              ? await extractCustomVisionFeatures(testImageUrl, zoo.descriptorProfile)
              : encodeTextToVector(testPrompt);
          // Blend upstream signal slightly so chaining actually propagates
          const blended =
            upstreamOutputs.length > 0
              ? vec.map((v, i) => {
                  const upAvg =
                    upstreamOutputs.reduce((acc, u) => acc + (u.vector[i] ?? v), 0) /
                    upstreamOutputs.length;
                  return Math.max(0, Math.min(1, v * 0.7 + upAvg * 0.3));
                })
              : vec;
          const mean = blended.reduce((a, b) => a + b, 0) / blended.length;
          const peak = Math.max(...blended);
          results[id] = {
            latencyMs: Math.max(0.1, performance.now() - t0),
            score: Math.max(0.05, Math.min(0.99, mean * 0.65 + peak * 0.35)),
            summary: `${zoo.inputShape} → attivazione media ${(mean * 100).toFixed(0)}%`,
            vector: blended,
            engineLabel: `Profilo ${zoo.name}`,
          };
        } else if (node.kind === 'preset') {
          const presetId = node.refId as Exclude<ModelPresetId, 'custom'>;
          const rt = await loadPresetSession(presetId, preferences.executionBackend);
          const baseVec =
            upstreamOutputs.length > 0
              ? Array.from({ length: 16 }, (_, i) => {
                  return (
                    upstreamOutputs.reduce((acc, u) => acc + (u.vector[i] ?? 0.25), 0) /
                    upstreamOutputs.length
                  );
                })
              : presetId === 'vision-arcade' || presetId === 'vision-robot'
                ? await imageUrlToSectorVector(testImageUrl)
                : encodeTextToVector(testPrompt);

          const isVision = presetId === 'vision-arcade' || presetId === 'vision-robot';
          const safeVec = isVision ? await imageUrlToSectorVector(testImageUrl) : baseVec;
          const inf = await runOnnxInference(
            rt,
            safeVec,
            isVision
              ? { ...preferences, weightText: 1, weightNumeric: 1, weightVisual: 1, softmaxTemperature: 0.7 }
              : preferences,
            node.label,
          );
          results[id] = {
            latencyMs: inf.latencyMs,
            score: inf.confidence,
            summary: `${inf.predictedLabel} (${(inf.confidence * 100).toFixed(1)}%)`,
            vector: inf.inputVector,
            engineLabel: 'ONNX Runtime WASM',
          };
        } else if (node.kind === 'custom') {
          const tm = trainedModels.find((m) => m.id === node.refId);
          if (!tm) {
            results[id] = {
              latencyMs: 0.05,
              score: 0.5,
              summary: 'Modello non più presente',
              vector: new Array<number>(16).fill(0.5),
              engineLabel: 'Custom Vision',
            };
          } else {
            const base = getZooModelById(tm.baseModelId);
            const pred = await runTrainedVisionPrediction(tm, testImageUrl, base.descriptorProfile);
            const vec = await extractCustomVisionFeatures(testImageUrl, base.descriptorProfile);
            results[id] = {
              latencyMs: pred.latencyMs,
              score: pred.confidence,
              summary: `${pred.predictedLabel} (${(pred.confidence * 100).toFixed(1)}%)`,
              vector: vec,
              engineLabel: 'ONNX Custom WASM',
            };
          }
        } else if (node.kind === 'logic') {
          if (node.refId === 'threshold') {
            const avgScore =
              upstreamOutputs.length > 0
                ? upstreamOutputs.reduce((acc, u) => acc + u.score, 0) / upstreamOutputs.length
                : 0.5;
            const thr = node.threshold ?? 0.5;
            const passed = avgScore >= thr;
            results[id] = {
              latencyMs: Math.max(0.05, performance.now() - t0),
              score: avgScore,
              passed,
              summary: `${(avgScore * 100).toFixed(1)}% ${passed ? '≥' : '<'} soglia ${(thr * 100).toFixed(0)}% → ${passed ? 'ALLERTA / ATTIVO' : 'REGOLARE'}`,
              vector:
                upstreamOutputs[0]?.vector ?? new Array<number>(16).fill(avgScore),
              engineLabel: 'Regola logica locale',
            };
          } else {
            // Feature fusion
            const avgVec =
              upstreamOutputs.length > 0
                ? Array.from({ length: 16 }, (_, i) =>
                    upstreamOutputs.reduce((acc, u) => acc + (u.vector[i] ?? 0.25), 0) /
                    upstreamOutputs.length,
                  )
                : new Array<number>(16).fill(0.25);
            const avgScore =
              upstreamOutputs.length > 0
                ? upstreamOutputs.reduce((acc, u) => acc + u.score, 0) / upstreamOutputs.length
                : 0.5;
            results[id] = {
              latencyMs: Math.max(0.05, performance.now() - t0),
              score: avgScore,
              summary: `Fusi ${upstreamOutputs.length || 1} rami · score ${(avgScore * 100).toFixed(1)}%`,
              vector: avgVec,
              engineLabel: 'Fusione vettoriale',
            };
          }
        } else {
          // Decision output node
          const avgScore =
            upstreamOutputs.length > 0
              ? upstreamOutputs.reduce((acc, u) => acc + u.score, 0) / upstreamOutputs.length
              : 0;
          const mainUpstream = upstreamOutputs[upstreamOutputs.length - 1];
          results[id] = {
            latencyMs: Math.max(0.05, performance.now() - t0),
            score: avgScore,
            summary: mainUpstream ? mainUpstream.summary : 'Nessun nodo collegato in ingresso',
            vector: mainUpstream?.vector ?? new Array<number>(16).fill(0),
            engineLabel: 'Uscita cognitiva',
          };
        }
      }
      setNodeOutputs(results);
    } catch (err) {
      setExecError(
        err instanceof Error ? `Errore esecuzione grafo: ${err.message}` : 'Errore esecuzione grafo.',
      );
    } finally {
      setIsRunning(false);
    }
  };

  const totalLatency = useMemo(
    () => Object.values(nodeOutputs).reduce((sum, o) => sum + o.latencyMs, 0),
    [nodeOutputs],
  );

  const outputNodeSummaries = useMemo(
    () =>
      nodes
        .filter((n) => n.kind === 'output' && nodeOutputs[n.id])
        .map((n) => ({ node: n, output: nodeOutputs[n.id] })),
    [nodes, nodeOutputs],
  );

  const selectedZoo = selectedNode?.kind === 'zoo' ? getZooModelById(selectedNode.refId) : null;
  const selectedPreset =
    selectedNode?.kind === 'preset'
      ? ONNX_MODEL_PRESETS.find((p) => p.id === selectedNode.refId) ?? null
      : null;
  const selectedCustom =
    selectedNode?.kind === 'custom'
      ? trainedModels.find((m) => m.id === selectedNode.refId) ?? null
      : null;

  return (
    <div className="space-y-5">
      {/* Header & templates */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Grafo Cognitivo Visuale
          </h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-600 dark:text-slate-400">
            Collega modelli singoli di ONNX Model Zoo, i tuoi classificatori Custom Vision, modelli ONNX locali e nodi di fusione o soglia per progettare ed eseguire pipeline cognitive complete.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <input
            ref={importInputRef}
            type="file"
            accept=".json,application/json"
            className="sr-only"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportJson(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => importInputRef.current?.click()}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Importa JSON</span>
          </button>
          <button
            type="button"
            onClick={handleExportJson}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Esporta JSON</span>
          </button>
          <button
            type="button"
            onClick={() => void handleExecuteGraph()}
            disabled={isRunning}
            className="btn-accent inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 text-xs font-semibold disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{isRunning ? 'Esecuzione…' : 'Esegui grafo in locale'}</span>
          </button>
        </div>
      </div>

      {/* Template bar + Test input strip */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 lg:flex-row lg:items-center lg:justify-between dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Template:</span>
          {STARTER_TEMPLATES.map((tpl) => (
            <button
              key={tpl.id}
              type="button"
              onClick={() => loadTemplate(tpl)}
              className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              title={tpl.description}
            >
              <GitBranch className="h-3 w-3 text-slate-400" />
              <span>{tpl.name}</span>
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-slate-500 dark:text-slate-400">Input di prova:</span>
          <div className="flex items-center gap-1">
            {IMAGE_SCENARIOS.slice(0, 4).map((sc) => (
              <button
                key={sc.id}
                type="button"
                onClick={() => {
                  setTestImageUrl(sc.imageUrl);
                  setTestImageName(sc.title);
                }}
                className={`h-8 w-11 overflow-hidden rounded border transition-colors ${
                  testImageUrl === sc.imageUrl
                    ? 'border-accent ring-1 ring-blue-500/40'
                    : 'border-slate-200 dark:border-slate-700'
                }`}
                title={sc.title}
              >
                <img src={sc.imageUrl} alt={sc.title} className="h-full w-full object-cover" />
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => testImgInputRef.current?.click()}
            className="inline-flex h-8 items-center gap-1 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <Upload className="h-3 w-3" />
            <span>Altra foto</span>
          </button>
          <input
            ref={testImgInputRef}
            type="file"
            accept="image/*"
            className="sr-only"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              const reader = new FileReader();
              reader.onload = () => {
                setTestImageUrl(String(reader.result));
                setTestImageName(file.name);
              };
              reader.readAsDataURL(file);
              e.target.value = '';
            }}
          />
        </div>
      </div>

      {execError && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs font-medium text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300"
        >
          {execError}
        </div>
      )}

      {/* Main 3-column Workbench: Palette | Canvas | Inspector */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Left Palette */}
        <aside className="flex flex-col rounded-xl border border-slate-200 bg-white xl:col-span-3 dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-3 py-3 dark:border-slate-800">
            <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
              {([
                { id: 'zoo', label: `Zoo (${ONNX_MODEL_ZOO.length})` },
                { id: 'local', label: `Locali (${ONNX_MODEL_PRESETS.length + trainedModels.length})` },
                { id: 'blocks', label: 'Blocchi' },
              ] as const).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setPaletteTab(t.id)}
                  className={`rounded-md py-1.5 text-[11px] font-medium whitespace-nowrap transition-colors ${
                    paletteTab === t.id
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
            {paletteTab === 'zoo' && (
              <div className="relative mt-2.5">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                <input
                  type="text"
                  value={paletteQuery}
                  onChange={(e) => setPaletteQuery(e.target.value)}
                  placeholder="Cerca modello ONNX…"
                  className="h-8 w-full rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-2.5 text-xs focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                />
              </div>
            )}
          </div>

          <div className="max-h-[470px] space-y-1.5 overflow-y-auto p-3">
            {paletteTab === 'zoo' &&
              filteredZoo.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() =>
                    addNode({
                      kind: 'zoo',
                      refId: m.id,
                      label: m.name,
                      subtitle: `${m.inputShape} · ${m.paramsLabel}`,
                    })
                  }
                  className="flex w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/60 px-2.5 py-2 text-left transition-colors hover:border-slate-300 hover:bg-white dark:border-slate-800 dark:bg-slate-800/40 dark:hover:bg-slate-800"
                >
                  <div className="min-w-0">
                    <p className="truncate text-xs font-medium text-slate-800 dark:text-slate-200">
                      {m.name}
                    </p>
                    <p className="truncate text-[10px] text-slate-500 dark:text-slate-400">
                      {ZOO_CATEGORY_LABELS[m.category]}
                    </p>
                  </div>
                  <Plus className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                </button>
              ))}

            {paletteTab === 'local' && (
              <>
                <p className="px-1 pt-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                  Custom Vision addestrati
                </p>
                {trainedModels.length === 0 ? (
                  <button
                    type="button"
                    onClick={onOpenCustomVision}
                    className="w-full rounded-lg border border-dashed border-slate-300 px-3 py-3 text-center text-[11px] text-slate-500 hover:border-slate-400 hover:text-slate-700 dark:border-slate-700 dark:text-slate-400"
                  >
                    Nessun modello addestrato. Apri Custom Vision →
                  </button>
                ) : (
                  trainedModels.map((tm) => (
                    <button
                      key={tm.id}
                      type="button"
                      onClick={() =>
                        addNode({
                          kind: 'custom',
                          refId: tm.id,
                          label: tm.name,
                          subtitle: `Base: ${tm.baseModelName} (${tm.labels.length} classi)`,
                        })
                      }
                      className="flex w-full items-center justify-between gap-2 rounded-lg border border-emerald-200 bg-emerald-50/50 px-2.5 py-2 text-left hover:bg-emerald-50 dark:border-emerald-900/50 dark:bg-emerald-950/20"
                    >
                      <div className="min-w-0">
                        <p className="truncate text-xs font-medium text-emerald-900 dark:text-emerald-200">
                          {tm.name}
                        </p>
                        <p className="truncate text-[10px] text-emerald-700 dark:text-emerald-400">
                          {tm.accuracy.toFixed(0)}% · {tm.labels.length} classi
                        </p>
                      </div>
                      <Plus className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                    </button>
                  ))
                )}

                <p className="px-1 pt-2 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                  Modelli ONNX integrati (WASM)
                </p>
                {ONNX_MODEL_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() =>
                      addNode({
                        kind: 'preset',
                        refId: p.id,
                        label: p.shortName,
                        subtitle: 'ONNX WASM reale',
                      })
                    }
                    className="flex w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/60 px-2.5 py-2 text-left hover:bg-white dark:border-slate-800 dark:bg-slate-800/40 dark:hover:bg-slate-800"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-xs font-medium text-slate-800 dark:text-slate-200">
                        {p.name}
                      </p>
                      <p className="truncate text-[10px] text-slate-500 dark:text-slate-400">
                        {p.classes.length} classi decisionali
                      </p>
                    </div>
                    <Plus className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                  </button>
                ))}
              </>
            )}

            {paletteTab === 'blocks' && (
              <>
                {[
                  { kind: 'input' as const, refId: 'image', label: 'Immagine / Camera', subtitle: 'Ingresso pixel' },
                  { kind: 'input' as const, refId: 'text', label: 'Testo / Documento', subtitle: 'Ingresso testuale' },
                  { kind: 'input' as const, refId: 'csv', label: 'Serie CSV', subtitle: 'Ingresso numerico' },
                  { kind: 'logic' as const, refId: 'fusion', label: 'Fusione feature', subtitle: 'Media vettori 16-dim' },
                  { kind: 'logic' as const, refId: 'threshold', label: 'Regola soglia', subtitle: 'Condizione If/Else', threshold: 0.5 },
                  { kind: 'output' as const, refId: 'decision', label: 'Uscita decisione', subtitle: 'Risultato finale' },
                ].map((blk) => (
                  <button
                    key={`${blk.kind}-${blk.refId}`}
                    type="button"
                    onClick={() => addNode(blk)}
                    className="flex w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/60 px-2.5 py-2 text-left hover:bg-white dark:border-slate-800 dark:bg-slate-800/40 dark:hover:bg-slate-800"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-xs font-medium text-slate-800 dark:text-slate-200">
                        {blk.label}
                      </p>
                      <p className="truncate text-[10px] text-slate-500 dark:text-slate-400">
                        {blk.subtitle}
                      </p>
                    </div>
                    <Plus className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                  </button>
                ))}
              </>
            )}
          </div>
        </aside>

        {/* Center Interactive SVG/HTML Graph Canvas */}
        <section className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white xl:col-span-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
            <span className="tabular-nums">
              {nodes.length} nodi · {edges.length} collegamenti
              {linkingFromId ? ' · Clicca un ingresso (sinistra) per collegare' : ' · Trascina i nodi o clicca i pallini per collegare'}
            </span>
            <div className="flex items-center gap-2">
              {linkingFromId && (
                <button
                  type="button"
                  onClick={() => {
                    setLinkingFromId(null);
                    setCursorPos(null);
                  }}
                  className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium text-amber-700 hover:bg-amber-50 dark:text-amber-400 dark:hover:bg-amber-950/30"
                >
                  <X className="h-3 w-3" />
                  <span>Annulla</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setNodes([]);
                  setEdges([]);
                  setSelectedNodeId(null);
                  setNodeOutputs({});
                }}
                className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Svuota</span>
              </button>
            </div>
          </div>

          <div
            ref={canvasWrapRef}
            onPointerMove={(e) => {
              if (linkingFromId) {
                setCursorPos(getLocalCanvasPoint(e.clientX, e.clientY));
              }
            }}
            className="relative h-[500px] overflow-auto bg-[radial-gradient(#cbd5e1_1px,transparent_1px)] [background-size:20px_20px] dark:bg-[radial-gradient(#334155_1px,transparent_1px)]"
          >
            <div
              className="relative"
              style={{ width: `${canvasBounds.width}px`, height: `${canvasBounds.height}px` }}
            >
              {/* SVG Edges */}
              <svg
                className="pointer-events-none absolute inset-0"
                width={canvasBounds.width}
                height={canvasBounds.height}
              >
                {edges.map((edge) => {
                  const fromNode = nodes.find((n) => n.id === edge.from);
                  const toNode = nodes.find((n) => n.id === edge.to);
                  if (!fromNode || !toNode) return null;
                  const x1 = fromNode.x + NODE_WIDTH;
                  const y1 = fromNode.y + NODE_HEIGHT / 2;
                  const x2 = toNode.x;
                  const y2 = toNode.y + NODE_HEIGHT / 2;
                  const d = makeBezierPath(x1, y1, x2, y2);
                  const isActive = Boolean(nodeOutputs[edge.from] && nodeOutputs[edge.to]);
                  return (
                    <g key={edge.id} className="pointer-events-auto cursor-pointer">
                      <path
                        d={d}
                        fill="none"
                        stroke="transparent"
                        strokeWidth={14}
                        onClick={() => setEdges((prev) => prev.filter((e) => e.id !== edge.id))}
                      >
                        <title>Clicca per rimuovere questo collegamento</title>
                      </path>
                      <path
                        d={d}
                        fill="none"
                        stroke={isActive ? '#2563eb' : '#94a3b8'}
                        strokeWidth={isActive ? 2.5 : 1.75}
                        className="pointer-events-none transition-colors"
                      />
                    </g>
                  );
                })}

                {linkingFromId &&
                  cursorPos &&
                  (() => {
                    const src = nodes.find((n) => n.id === linkingFromId);
                    if (!src) return null;
                    return (
                      <path
                        d={makeBezierPath(
                          src.x + NODE_WIDTH,
                          src.y + NODE_HEIGHT / 2,
                          cursorPos.x,
                          cursorPos.y,
                        )}
                        fill="none"
                        stroke="#2563eb"
                        strokeWidth={2}
                        strokeDasharray="6 4"
                      />
                    );
                  })()}
              </svg>

              {/* Draggable HTML Nodes */}
              {nodes.map((node) => {
                const style = KIND_STYLES[node.kind];
                const isSelected = node.id === selectedNodeId;
                const out = nodeOutputs[node.id];
                const isLinkingSrc = linkingFromId === node.id;

                return (
                  <div
                    key={node.id}
                    style={{
                      left: `${node.x}px`,
                      top: `${node.y}px`,
                      width: `${NODE_WIDTH}px`,
                      minHeight: `${NODE_HEIGHT}px`,
                    }}
                    onPointerDown={(e) => handleNodePointerDown(e, node)}
                    onPointerMove={handleNodePointerMove}
                    onPointerUp={handleNodePointerUp}
                    className={`absolute select-none overflow-visible rounded-lg border bg-white shadow-xs transition-shadow dark:bg-slate-900 ${
                      isSelected
                        ? 'z-10 border-blue-600 ring-2 ring-blue-500/20'
                        : 'border-slate-200 hover:border-slate-300 dark:border-slate-700 dark:hover:border-slate-600'
                    }`}
                  >
                    <div className={`h-1 w-full rounded-t-lg ${style.accentBar}`} />

                    {/* Input port */}
                    {node.kind !== 'input' && (
                      <button
                        type="button"
                        data-port="in"
                        onClick={() => handlePortClick(node.id, 'in')}
                        title="Porta di ingresso (clicca per collegare)"
                        className={`absolute -left-2 top-1/2 h-4 w-4 -translate-y-1/2 rounded-full border-2 bg-white transition-transform hover:scale-125 dark:bg-slate-900 ${
                          linkingFromId && linkingFromId !== node.id
                            ? 'border-blue-600 ring-2 ring-blue-400/40'
                            : 'border-slate-400 dark:border-slate-500'
                        }`}
                      />
                    )}

                    {/* Output port */}
                    {node.kind !== 'output' && (
                      <button
                        type="button"
                        data-port="out"
                        onClick={() => handlePortClick(node.id, 'out')}
                        title="Porta di uscita (clicca e poi clicca un ingresso)"
                        className={`absolute -right-2 top-1/2 h-4 w-4 -translate-y-1/2 rounded-full border-2 bg-white transition-transform hover:scale-125 dark:bg-slate-900 ${
                          isLinkingSrc
                            ? 'border-blue-600 bg-blue-600'
                            : 'border-slate-400 dark:border-slate-500'
                        }`}
                      />
                    )}

                    <div className="cursor-grab px-3 py-2 active:cursor-grabbing">
                      <div className="flex items-center justify-between gap-1">
                        <span className={`text-[10px] font-semibold uppercase tracking-wide ${style.textClass}`}>
                          {style.label}
                        </span>
                        {out && (
                          <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                            {out.latencyMs.toFixed(1)}ms
                          </span>
                        )}
                      </div>
                      <p className="mt-0.5 truncate text-xs font-semibold text-slate-900 dark:text-slate-100">
                        {node.label}
                      </p>
                      <p className="truncate text-[10px] text-slate-500 dark:text-slate-400">
                        {out ? out.summary : node.subtitle}
                      </p>
                    </div>
                  </div>
                );
              })}

              {nodes.length === 0 && (
                <div className="flex h-full items-center justify-center px-6 text-center text-xs text-slate-500 dark:text-slate-400">
                  Aggiungi nodi dalla colonna sinistra oppure scegli un template qui sopra per iniziare.
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Right Node Inspector */}
        <aside className="flex flex-col rounded-xl border border-slate-200 bg-white xl:col-span-3 dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-4 py-3 dark:border-slate-800">
            <h2 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              Dettaglio nodo
            </h2>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
            {!selectedNode ? (
              <p className="text-slate-500 dark:text-slate-400">
                Seleziona un nodo nel grafo per modificarne il nome, i parametri o vederne l’output.
              </p>
            ) : (
              <>
                <div>
                  <label className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                    Etichetta nodo
                  </label>
                  <input
                    type="text"
                    value={selectedNode.label}
                    onChange={(e) => {
                      const val = e.target.value;
                      setNodes((prev) =>
                        prev.map((n) => (n.id === selectedNode.id ? { ...n, label: val } : n)),
                      );
                    }}
                    className="mt-1 h-8 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-900 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                  />
                </div>

                {selectedNode.kind === 'logic' && selectedNode.refId === 'threshold' && (
                  <div>
                    <div className="flex items-center justify-between">
                      <label className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                        Soglia attivazione
                      </label>
                      <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
                        {Math.round((selectedNode.threshold ?? 0.5) * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      value={selectedNode.threshold ?? 0.5}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setNodes((prev) =>
                          prev.map((n) =>
                            n.id === selectedNode.id ? { ...n, threshold: val } : n,
                          ),
                        );
                      }}
                      className="mt-1.5 w-full accent-amber-600"
                    />
                  </div>
                )}

                {selectedNode.kind === 'input' && selectedNode.refId === 'text' && (
                  <div>
                    <label className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                      Testo di ingresso
                    </label>
                    <textarea
                      rows={3}
                      value={testPrompt}
                      onChange={(e) => setTestPrompt(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 p-2 text-xs focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                    />
                  </div>
                )}

                {selectedZoo && (
                  <div className="space-y-1.5 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-[11px] dark:border-slate-800 dark:bg-slate-800/40">
                    <p className="font-semibold text-slate-800 dark:text-slate-200">
                      {selectedZoo.name}
                    </p>
                    <p className="text-slate-600 dark:text-slate-400">{selectedZoo.description}</p>
                    <p className="font-mono text-[10px] text-slate-500">
                      In: {selectedZoo.inputShape}
                    </p>
                    <p className="font-mono text-[10px] text-slate-500">
                      Out: {selectedZoo.outputSummary}
                    </p>
                    <p className="text-slate-500">
                      {selectedZoo.paramsLabel} parametri · {selectedZoo.opset}
                    </p>
                    <a
                      href={selectedZoo.repoUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 pt-1 font-medium text-accent hover:underline"
                    >
                      <span>onnx/models</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                )}

                {selectedPreset && (
                  <div className="space-y-1.5 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-[11px] dark:border-slate-800 dark:bg-slate-800/40">
                    <p className="font-semibold text-slate-800 dark:text-slate-200">
                      {selectedPreset.name}
                    </p>
                    <p className="text-slate-600 dark:text-slate-400">{selectedPreset.description}</p>
                    <p className="font-mono text-[10px] text-slate-500">
                      Classi: {selectedPreset.classes.map((c) => c.label).join(' · ')}
                    </p>
                  </div>
                )}

                {selectedCustom && (
                  <div className="space-y-1.5 rounded-lg border border-emerald-200 bg-emerald-50/50 p-3 text-[11px] dark:border-emerald-900/50 dark:bg-emerald-950/20">
                    <p className="font-semibold text-emerald-900 dark:text-emerald-200">
                      {selectedCustom.name}
                    </p>
                    <p className="text-emerald-800 dark:text-emerald-300">
                      Base: {selectedCustom.baseModelName} · Accuratezza {selectedCustom.accuracy.toFixed(1)}%
                    </p>
                    <p className="font-mono text-[10px] text-emerald-700 dark:text-emerald-400">
                      Tag: {selectedCustom.labels.join(' · ')}
                    </p>
                  </div>
                )}

                {nodeOutputs[selectedNode.id] && (
                  <div className="space-y-1 rounded-lg border border-blue-200 bg-blue-50/60 p-3 text-[11px] dark:border-blue-900/50 dark:bg-blue-950/20">
                    <p className="font-semibold text-blue-900 dark:text-blue-200">
                      Ultimo risultato
                    </p>
                    <p className="text-blue-800 dark:text-blue-300">
                      {nodeOutputs[selectedNode.id].summary}
                    </p>
                    <p className="font-mono text-[10px] text-blue-700 tabular-nums dark:text-blue-400">
                      {nodeOutputs[selectedNode.id].engineLabel} ·{' '}
                      {nodeOutputs[selectedNode.id].latencyMs.toFixed(2)} ms
                    </p>
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => deleteNode(selectedNode.id)}
                  className="inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-lg border border-red-200 bg-white text-xs font-medium text-red-600 hover:bg-red-50 dark:border-red-900/60 dark:bg-slate-900 dark:text-red-400 dark:hover:bg-red-950/30"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Elimina nodo</span>
                </button>
              </>
            )}
          </div>
        </aside>
      </div>

      {/* Execution Trace & Final Output */}
      {execOrder.length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Traccia di esecuzione topologica
            </h2>
            <span className="font-mono text-xs text-slate-500 tabular-nums">
              {execOrder.length} nodi eseguiti · latenza totale {totalLatency.toFixed(2)} ms
            </span>
          </div>

          {outputNodeSummaries.length > 0 && (
            <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
              {outputNodeSummaries.map(({ node, output }) => (
                <div
                  key={node.id}
                  className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/40"
                >
                  <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                    Decisione finale · {node.label}
                  </p>
                  <p className="mt-1 text-base font-semibold text-slate-900 dark:text-slate-100">
                    {output.summary}
                  </p>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-500 tabular-nums">
                    Score aggregato {(output.score * 100).toFixed(1)}%
                  </p>
                </div>
              ))}
            </div>
          )}

          <div className="mt-4 divide-y divide-slate-100 dark:divide-slate-800">
            {execOrder.map((id, i) => {
              const node = nodes.find((n) => n.id === id);
              const out = nodeOutputs[id];
              if (!node || !out) return null;
              return (
                <div
                  key={id}
                  className="flex flex-wrap items-center justify-between gap-2 py-2 text-xs"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                      {String(i + 1).padStart(2, '0')}
                    </span>
                    <span className="font-medium text-slate-900 dark:text-slate-100">
                      {node.label}
                    </span>
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      {out.engineLabel}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                    <span className="text-slate-700 dark:text-slate-300">{out.summary}</span>
                    <span className="text-slate-400">{out.latencyMs.toFixed(2)} ms</span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
