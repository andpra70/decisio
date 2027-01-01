import * as ort from 'onnxruntime-web/wasm';
import { TrainedVisionModel } from '../types';
import { LocalDescriptorProfile } from './onnxModelZoo';
import { buildOnnxModelBytes } from './onnxModelBuilder';
import { ensureLocalWasmReady } from './onnxEngine';

export interface TaggedTrainingImage {
  id: string;
  name: string;
  dataUrl: string;
  tag: string;
  width: number;
  height: number;
}

export interface TrainingEpochLog {
  epoch: number;
  loss: number;
  accuracy: number; // 0..100
}

export interface CustomVisionTrainResult {
  model: TrainedVisionModel;
  history: TrainingEpochLog[];
  finalTestPredictions: Array<{ imageId: string; predictedLabel: string; confidence: number; correct: boolean }>;
}

const INPUT_DIM = 16;
const HIDDEN_DIM = 12;

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
}

/**
 * Extracts a real 16-dimensional visual descriptor vector from any image on a
 * local HTML5 canvas, gently weighting descriptor channels according to the
 * chosen ONNX Model Zoo base model profile.
 */
export async function extractCustomVisionFeatures(
  imageUrl: string,
  profile: LocalDescriptorProfile = 'balanced_cnn',
): Promise<number[]> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Impossibile leggere i pixel dell’immagine.'));
    el.src = imageUrl;
  });

  const w = 96;
  const h = 96;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return new Array<number>(INPUT_DIM).fill(0.25);

  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const lums = new Float32Array(w * h);
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let lumSum = 0;
  let warmCount = 0;
  let coolCount = 0;
  let darkCount = 0;
  let brightCount = 0;
  const lumHist = new Array<number>(16).fill(0);

  // 3 spatial columns + 2 vertical halves
  let leftOcc = 0;
  let centerOcc = 0;
  let rightOcc = 0;
  let leftN = 0;
  let centerN = 0;
  let rightN = 0;
  let topLum = 0;
  let botLum = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = data[i] / 255;
      const g = data[i + 1] / 255;
      const b = data[i + 2] / 255;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      lums[y * w + x] = lum;

      rSum += r;
      gSum += g;
      bSum += b;
      lumSum += lum;
      lumHist[Math.min(15, Math.floor(lum * 16))]++;

      const warm = r > 0.5 && r - g > 0.12 && r - b > 0.18;
      if (warm) warmCount++;
      if (b > r + 0.08 && b > 0.35) coolCount++;
      if (lum < 0.24) darkCount++;
      if (lum > 0.78) brightCount++;

      if (y < h / 2) topLum += lum;
      else botLum += lum;

      const occSignal = (warm ? 1 : 0) + (lum < 0.22 ? 0.8 : 0);
      if (x < w / 3) {
        leftOcc += occSignal;
        leftN++;
      } else if (x < (w * 2) / 3) {
        centerOcc += occSignal;
        centerN++;
      } else {
        rightOcc += occSignal;
        rightN++;
      }
    }
  }

  const n = w * h;
  const meanLum = lumSum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) varSum += (lums[i] - meanLum) ** 2;
  const contrast = clamp01(Math.sqrt(varSum / n) * 2.5);

  let edgeH = 0;
  let edgeV = 0;
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      edgeH += Math.abs(lums[y * w + x] - lums[y * w + x + 1]);
      edgeV += Math.abs(lums[y * w + x] - lums[(y + 1) * w + x]);
    }
  }
  const edgeDensityH = clamp01((edgeH / n) * 6);
  const edgeDensityV = clamp01((edgeV / n) * 6);

  let entropy = 0;
  for (const c of lumHist) {
    if (c === 0) continue;
    const p = c / n;
    entropy -= p * Math.log2(p);
  }
  entropy = clamp01(entropy / 4);

  const aspect = clamp01((img.naturalWidth || w) / Math.max(1, img.naturalHeight || h) / 2.2);

  // Build base 16-dim feature descriptor
  const base = [
    rSum / n, // 0 mean R
    gSum / n, // 1 mean G
    bSum / n, // 2 mean B
    meanLum, // 3 brightness
    contrast, // 4 contrast
    edgeDensityH, // 5 horizontal edges
    edgeDensityV, // 6 vertical edges
    entropy, // 7 visual entropy
    clamp01((warmCount / n) * 3.0), // 8 warm/hazard ratio
    clamp01((coolCount / n) * 2.5), // 9 cool/sky/corridor ratio
    clamp01((darkCount / n) * 1.8), // 10 dark barrier ratio
    clamp01((brightCount / n) * 2.0), // 11 bright open area ratio
    clamp01(leftOcc / Math.max(1, leftN)), // 12 left sector occupancy
    clamp01(centerOcc / Math.max(1, centerN)), // 13 center sector occupancy
    clamp01(rightOcc / Math.max(1, rightN)), // 14 right sector occupancy
    clamp01(0.5 + (topLum - botLum) / Math.max(1, n / 2) + (aspect - 0.5) * 0.2), // 15 vertical balance
  ];

  // Apply gentle architectural emphasis matching the selected base model profile
  const profileMult: Record<LocalDescriptorProfile, number[]> = {
    balanced_cnn: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    spatial_grid: [0.8, 0.8, 0.8, 1, 1.1, 1.2, 1.2, 0.9, 1.3, 0.9, 1.2, 1.1, 1.4, 1.4, 1.4, 1.1],
    edge_heavy: [0.7, 0.7, 0.7, 0.9, 1.3, 1.5, 1.5, 1.2, 0.9, 0.8, 1.1, 0.9, 1.1, 1.1, 1.1, 1.0],
    color_emotion: [1.3, 1.2, 1.2, 1.2, 1.2, 0.8, 0.8, 1.1, 1.3, 1.2, 0.9, 1.1, 0.8, 1.1, 0.8, 1.0],
    texture_style: [1.1, 1.1, 1.1, 0.9, 1.3, 1.4, 1.4, 1.5, 1.1, 1.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    compact_fast: [1, 1, 1, 1.1, 1.1, 1.0, 1.0, 1.0, 1.2, 1.0, 1.1, 1.0, 1.1, 1.1, 1.1, 0.9],
    text_semantic: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  };

  const mult = profileMult[profile];
  return base.map((v, i) => clamp01(v * mult[i]));
}

function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/**
 * Deterministic seeded PRNG so training runs are reproducible and smooth.
 */
function seededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Minimal pure-TS Protobuf encoder for arbitrary K-class MLP ONNX IR v8 opset 13
 * models produced by the local Custom Vision trainer.
 */
export function buildDynamicClassifierOnnxBytes(params: {
  name: string;
  description: string;
  inputDim: number;
  hiddenDim: number;
  numClasses: number;
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  wr: number[];
  br: number[];
}): Uint8Array {
  if (params.numClasses === 4) {
    return buildOnnxModelBytes({
      id: 'risk-compliance',
      name: params.name,
      shortName: params.name,
      description: params.description,
      classes: [
        { id: 'c0', label: 'Classe 1', color: '#2563EB', description: '' },
        { id: 'c1', label: 'Classe 2', color: '#16A34A', description: '' },
        { id: 'c2', label: 'Classe 3', color: '#D97706', description: '' },
        { id: 'c3', label: 'Classe 4', color: '#DC2626', description: '' },
      ],
      inputDim: params.inputDim,
      hiddenDim: params.hiddenDim,
      w1: params.w1,
      b1: params.b1,
      w2: params.w2,
      b2: params.b2,
      wr: params.wr,
      br: params.br,
      featureLabels: [],
    });
  }

  // Generic K-class protobuf encoder
  const pushVarint = (arr: number[], value: number) => {
    let v = BigInt(value);
    while (v > 0x7fn) {
      arr.push(Number((v & 0x7fn) | 0x80n));
      v >>= 7n;
    }
    arr.push(Number(v & 0x7fn));
  };
  const tag = (arr: number[], field: number, wire: number) => pushVarint(arr, (field << 3) | wire);
  const wBytes = (arr: number[], field: number, data: Uint8Array) => {
    tag(arr, field, 2);
    pushVarint(arr, data.length);
    for (let i = 0; i < data.length; i++) arr.push(data[i]);
  };
  const wStr = (arr: number[], field: number, s: string) => wBytes(arr, field, new TextEncoder().encode(s));
  const wInt = (arr: number[], field: number, v: number) => {
    tag(arr, field, 0);
    pushVarint(arr, v);
  };
  const wTensor = (name: string, dims: number[], floats: number[]): Uint8Array => {
    const t: number[] = [];
    dims.forEach((d) => wInt(t, 1, d));
    wInt(t, 2, 1); // FLOAT
    wStr(t, 8, name);
    const f32 = new Float32Array(floats);
    wBytes(t, 9, new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength));
    return new Uint8Array(t);
  };
  const wVi = (name: string, dims: number[]): Uint8Array => {
    const shape: number[] = [];
    dims.forEach((d) => {
      const dim: number[] = [];
      wInt(dim, 1, d);
      wBytes(shape, 1, new Uint8Array(dim));
    });
    const tt: number[] = [];
    wInt(tt, 1, 1);
    wBytes(tt, 2, new Uint8Array(shape));
    const tp: number[] = [];
    wBytes(tp, 1, new Uint8Array(tt));
    const vi: number[] = [];
    wStr(vi, 1, name);
    wBytes(vi, 2, new Uint8Array(tp));
    return new Uint8Array(vi);
  };
  const wNode = (op: string, inputs: string[], outputs: string[], name: string): Uint8Array => {
    const n: number[] = [];
    inputs.forEach((s) => wStr(n, 1, s));
    outputs.forEach((s) => wStr(n, 2, s));
    wStr(n, 3, name);
    wStr(n, 4, op);
    return new Uint8Array(n);
  };

  const g: number[] = [];
  wBytes(g, 1, wNode('MatMul', ['input', 'W1'], ['h1_mm'], 'mm_hidden'));
  wBytes(g, 1, wNode('Add', ['h1_mm', 'b1'], ['h1_add'], 'add_hidden'));
  wBytes(g, 1, wNode('Relu', ['h1_add'], ['h1'], 'relu_hidden'));
  wBytes(g, 1, wNode('MatMul', ['h1', 'W2'], ['logits_mm'], 'mm_logits'));
  wBytes(g, 1, wNode('Add', ['logits_mm', 'b2'], ['logits'], 'add_logits'));
  wBytes(g, 1, wNode('MatMul', ['h1', 'Wr'], ['risk_mm'], 'mm_risk'));
  wBytes(g, 1, wNode('Add', ['risk_mm', 'br'], ['risk_raw'], 'add_risk'));
  wBytes(g, 1, wNode('Sigmoid', ['risk_raw'], ['risk_score'], 'sigmoid_risk'));
  wStr(g, 2, `custom_${params.name.toLowerCase().replace(/[^a-z0-9]+/g, '_')}`);
  wBytes(g, 5, wTensor('W1', [params.inputDim, params.hiddenDim], params.w1));
  wBytes(g, 5, wTensor('b1', [params.hiddenDim], params.b1));
  wBytes(g, 5, wTensor('W2', [params.hiddenDim, params.numClasses], params.w2));
  wBytes(g, 5, wTensor('b2', [params.numClasses], params.b2));
  wBytes(g, 5, wTensor('Wr', [params.hiddenDim, 1], params.wr));
  wBytes(g, 5, wTensor('br', [1], params.br));
  wBytes(g, 11, wVi('input', [1, params.inputDim]));
  wBytes(g, 12, wVi('logits', [1, params.numClasses]));
  wBytes(g, 12, wVi('risk_score', [1, 1]));

  const opset: number[] = [];
  wStr(opset, 1, '');
  wInt(opset, 2, 13);

  const m: number[] = [];
  wInt(m, 1, 8);
  wStr(m, 2, 'Decisio Custom Vision Trainer');
  wStr(m, 3, '1.0');
  wInt(m, 5, 1);
  wStr(m, 6, params.description);
  wBytes(m, 7, new Uint8Array(g));
  wBytes(m, 8, new Uint8Array(opset));
  return new Uint8Array(m);
}

export async function trainCustomVisionOnnxModel(params: {
  modelName: string;
  baseModelId: string;
  baseModelName: string;
  profile: LocalDescriptorProfile;
  images: TaggedTrainingImage[];
  epochs: number;
  learningRate: number;
  onEpoch?: (log: TrainingEpochLog) => void;
}): Promise<CustomVisionTrainResult> {
  const labels = Array.from(new Set(params.images.map((i) => i.tag.trim()).filter(Boolean))).sort();
  if (labels.length < 2) {
    throw new Error('Servono almeno 2 tag/classi diverse per addestrare il modello.');
  }
  const numClasses = labels.length;
  const labelToIdx = new Map(labels.map((l, i) => [l, i]));

  // Extract real feature vectors for all tagged images
  const dataset: Array<{ x: number[]; y: number; id: string }> = [];
  for (const img of params.images) {
    const labelIdx = labelToIdx.get(img.tag.trim());
    if (labelIdx === undefined) continue;
    const x = await extractCustomVisionFeatures(img.dataUrl, params.profile);
    dataset.push({ x, y: labelIdx, id: img.id });
  }

  // Initialize MLP weights (Xavier-like initialization)
  const rand = seededRandom(42 + dataset.length * 13);
  const w1 = Array.from({ length: INPUT_DIM * HIDDEN_DIM }, () => (rand() - 0.5) * 0.6);
  const b1 = new Array<number>(HIDDEN_DIM).fill(0.05);
  const w2 = Array.from({ length: HIDDEN_DIM * numClasses }, () => (rand() - 0.5) * 0.6);
  const b2 = new Array<number>(numClasses).fill(0);

  const history: TrainingEpochLog[] = [];
  const lr = Math.max(0.01, Math.min(0.5, params.learningRate));
  const totalEpochs = Math.max(10, Math.min(120, params.epochs));

  for (let epoch = 1; epoch <= totalEpochs; epoch++) {
    let totalLoss = 0;
    let correct = 0;

    const dw1 = new Array<number>(INPUT_DIM * HIDDEN_DIM).fill(0);
    const db1 = new Array<number>(HIDDEN_DIM).fill(0);
    const dw2 = new Array<number>(HIDDEN_DIM * numClasses).fill(0);
    const db2 = new Array<number>(numClasses).fill(0);

    for (const sample of dataset) {
      // Forward
      const hPre = new Array<number>(HIDDEN_DIM).fill(0);
      const h = new Array<number>(HIDDEN_DIM).fill(0);
      for (let j = 0; j < HIDDEN_DIM; j++) {
        let sum = b1[j];
        for (let i = 0; i < INPUT_DIM; i++) sum += sample.x[i] * w1[i * HIDDEN_DIM + j];
        hPre[j] = sum;
        h[j] = sum > 0 ? sum : 0;
      }

      const logits = new Array<number>(numClasses).fill(0);
      for (let c = 0; c < numClasses; c++) {
        let sum = b2[c];
        for (let j = 0; j < HIDDEN_DIM; j++) sum += h[j] * w2[j * numClasses + c];
        logits[c] = sum;
      }

      const probs = softmax(logits);
      const pTarget = Math.max(1e-7, probs[sample.y]);
      totalLoss += -Math.log(pTarget);
      const pred = probs.indexOf(Math.max(...probs));
      if (pred === sample.y) correct++;

      // Backprop (cross-entropy + softmax)
      const dLogits = probs.map((p, c) => p - (c === sample.y ? 1 : 0));
      for (let c = 0; c < numClasses; c++) {
        db2[c] += dLogits[c];
        for (let j = 0; j < HIDDEN_DIM; j++) {
          dw2[j * numClasses + c] += h[j] * dLogits[c];
        }
      }

      for (let j = 0; j < HIDDEN_DIM; j++) {
        if (hPre[j] <= 0) continue;
        let dh = 0;
        for (let c = 0; c < numClasses; c++) dh += dLogits[c] * w2[j * numClasses + c];
        db1[j] += dh;
        for (let i = 0; i < INPUT_DIM; i++) {
          dw1[i * HIDDEN_DIM + j] += sample.x[i] * dh;
        }
      }
    }

    const invN = 1 / Math.max(1, dataset.length);
    const l2 = 0.002;
    for (let k = 0; k < w1.length; k++) w1[k] -= lr * (dw1[k] * invN + l2 * w1[k]);
    for (let k = 0; k < b1.length; k++) b1[k] -= lr * db1[k] * invN;
    for (let k = 0; k < w2.length; k++) w2[k] -= lr * (dw2[k] * invN + l2 * w2[k]);
    for (let k = 0; k < b2.length; k++) b2[k] -= lr * db2[k] * invN;

    const log: TrainingEpochLog = {
      epoch,
      loss: totalLoss * invN,
      accuracy: (correct / Math.max(1, dataset.length)) * 100,
    };
    history.push(log);
    if (params.onEpoch && (epoch === 1 || epoch % 2 === 0 || epoch === totalEpochs)) {
      params.onEpoch(log);
      // Yield to browser paint loop for live chart animation
      await new Promise((r) => window.setTimeout(r, 12));
    }
  }

  // Calibrate auxiliary risk head inversely proportional to top-class confidence variance
  const wr = new Array<number>(HIDDEN_DIM).fill(0);
  for (let j = 0; j < HIDDEN_DIM; j++) {
    let sum = 0;
    for (let c = 0; c < numClasses; c++) sum += w2[j * numClasses + c] * (c === numClasses - 1 ? 0.5 : -0.2);
    wr[j] = sum;
  }
  const br = [-0.2];

  const onnxBytes = buildDynamicClassifierOnnxBytes({
    name: params.modelName,
    description: `Custom Vision ONNX addestrato localmente su base ${params.baseModelName} (${labels.join(', ')})`,
    inputDim: INPUT_DIM,
    hiddenDim: HIDDEN_DIM,
    numClasses,
    w1,
    b1,
    w2,
    b2,
    wr,
    br,
  });

  // Validate trained binary immediately with real ONNX Runtime Web
  await ensureLocalWasmReady();
  const session = await ort.InferenceSession.create(onnxBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  const finalTestPredictions: CustomVisionTrainResult['finalTestPredictions'] = [];
  for (const sample of dataset) {
    const inp = new ort.Tensor('float32', new Float32Array(sample.x), [1, INPUT_DIM]);
    const out = await session.run({ input: inp });
    const logits = Array.from((out['logits'] ?? out[session.outputNames[0]]).data as Float32Array);
    const probs = softmax(logits);
    const predIdx = probs.indexOf(Math.max(...probs));
    finalTestPredictions.push({
      imageId: sample.id,
      predictedLabel: labels[predIdx] ?? '?',
      confidence: probs[predIdx] ?? 0,
      correct: predIdx === sample.y,
    });
  }

  const lastLog = history[history.length - 1];
  const model: TrainedVisionModel = {
    id: `cv_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    name: params.modelName.trim() || `Custom-${params.baseModelName}`,
    baseModelId: params.baseModelId,
    baseModelName: params.baseModelName,
    labels,
    createdAt: Date.now(),
    accuracy: lastLog?.accuracy ?? 0,
    finalLoss: lastLog?.loss ?? 0,
    sampleCount: dataset.length,
    onnxBytes,
    inputDim: INPUT_DIM,
    hiddenDim: HIDDEN_DIM,
  };

  return { model, history, finalTestPredictions };
}

export async function runTrainedVisionPrediction(
  model: TrainedVisionModel,
  imageUrl: string,
  profile: LocalDescriptorProfile,
): Promise<{
  predictedLabel: string;
  confidence: number;
  probabilities: Array<{ label: string; prob: number }>;
  latencyMs: number;
}> {
  const vec = await extractCustomVisionFeatures(imageUrl, profile);
  await ensureLocalWasmReady();
  const session = await ort.InferenceSession.create(model.onnxBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const start = performance.now();
  const out = await session.run({
    input: new ort.Tensor('float32', new Float32Array(vec), [1, model.inputDim]),
  });
  const latencyMs = Math.max(0.05, performance.now() - start);
  const logits = Array.from((out['logits'] ?? out[session.outputNames[0]]).data as Float32Array);
  const probs = softmax(logits);
  const bestIdx = probs.indexOf(Math.max(...probs));
  return {
    predictedLabel: model.labels[bestIdx] ?? '?',
    confidence: probs[bestIdx] ?? 0,
    probabilities: model.labels.map((label, i) => ({ label, prob: probs[i] ?? 0 })),
    latencyMs,
  };
}
