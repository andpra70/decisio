import * as ort from 'onnxruntime-web/wasm';
import { ensureLocalWasmReady } from './onnxEngine';
import { inspectOnnxBinary, InspectedValueInfo } from './onnxGraphInspector';

export interface RealTensorSummary {
  name: string;
  type: string;
  dims: number[];
  elementCount: number;
  min: number;
  max: number;
  mean: number;
  topValues: Array<{ index: number; value: number; label: string }>;
}

export interface RealOnnxRunResult {
  backend: string;
  latencyMs: number;
  sessionCreateMs: number;
  inputSummary: Array<{ name: string; dims: number[]; type: string }>;
  outputs: RealTensorSummary[];
  topPredictions: Array<{ index: number; label: string; score: number; prob: number }>;
  outputImageDataUrl?: string;
  outputImageDims?: [number, number];
  isImageOutput: boolean;
  isClassification: boolean;
  rawSummaryText: string;
}

const EMOTION_FERPLUS_LABELS = [
  'Neutro',
  'Gioia',
  'Sorpresa',
  'Tristezza',
  'Rabbia',
  'Disgusto',
  'Paura',
  'Disprezzo',
];

const MNIST_LABELS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

const AGE_GOOGLENET_LABELS = [
  '0–2 anni',
  '4–6 anni',
  '8–12 anni',
  '15–20 anni',
  '25–32 anni',
  '38–43 anni',
  '48–53 anni',
  '60+ anni',
];

const VOC_20_LABELS = [
  'aereo', 'bicicletta', 'uccello', 'barca', 'bottiglia',
  'autobus', 'auto', 'gatto', 'sedia', 'mucca',
  'tavolo', 'cane', 'cavallo', 'moto', 'persona',
  'pianta', 'pecora', 'divano', 'treno', 'tv/monitor',
];

const sessionCache = new Map<string, { size: number; session: ort.InferenceSession }>();

function labelForIndex(zooId: string | undefined, totalClasses: number, idx: number): string {
  if (zooId === 'mnist' && totalClasses === 10) return `Cifra ${MNIST_LABELS[idx] ?? idx}`;
  if (zooId === 'emotion-ferplus' && totalClasses === 8) return EMOTION_FERPLUS_LABELS[idx] ?? `Emozione ${idx}`;
  if (zooId === 'age-gender-googlenet' && totalClasses === 8) return AGE_GOOGLENET_LABELS[idx] ?? `Fascia ${idx}`;
  if (totalClasses === 20) return VOC_20_LABELS[idx] ?? `Classe #${idx}`;
  if (totalClasses === 1000) return `ImageNet #${idx}`;
  if (totalClasses === 91 || totalClasses === 80) return `COCO #${idx}`;
  return `Classe #${idx}`;
}

function softmax(arr: number[]): number[] {
  if (arr.length === 0) return [];
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(Math.max(-50, Math.min(50, v - max))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function resolveDims(dims: number[], zooId?: string): number[] {
  // Replace dynamic dims (-1 or 0) with sensible defaults for real models
  return dims.map((d, idx) => {
    if (d > 0) return d;
    if (idx === 0) return 1;
    if (zooId === 'ultraface-rfb-320') return idx === 2 ? 240 : idx === 3 ? 320 : 3;
    if (zooId === 'tiny-yolov2' || zooId === 'yolov2' || zooId === 'yolov3' || zooId === 'yolov4') return 416;
    if (zooId === 'ssd-mobilenetv1') return idx === 3 ? 3 : 300;
    if (zooId === 'fcn-resnet50') return idx === 1 ? 3 : 224;
    if (zooId === 'mnist') return idx === 1 ? 1 : 28;
    if (zooId === 'emotion-ferplus') return idx === 1 ? 1 : 64;
    if (idx === 1 && dims.length === 4) return 3;
    return 224;
  });
}

async function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Impossibile leggere l’immagine di ingresso.'));
    img.src = src;
  });
}

function buildImageTensor(
  img: HTMLImageElement,
  inputInfo: InspectedValueInfo,
  zooId?: string,
): ort.Tensor {
  const dims = resolveDims(inputInfo.dims.length > 0 ? inputInfo.dims : [1, 3, 224, 224], zooId);
  const dtype = inputInfo.dataType;

  // Detect NCHW vs NHWC vs CHW
  let channels = 3;
  let height = 224;
  let width = 224;
  let isNHWC = false;

  if (dims.length === 4) {
    if (dims[3] === 3 || dims[3] === 1) {
      isNHWC = true;
      height = dims[1];
      width = dims[2];
      channels = dims[3];
    } else {
      channels = dims[1];
      height = dims[2];
      width = dims[3];
    }
  } else if (dims.length === 3) {
    channels = dims[0];
    height = dims[1];
    width = dims[2];
  }

  const safeW = Math.max(8, Math.min(1200, width));
  const safeH = Math.max(8, Math.min(1200, height));
  const finalDims = dims.length === 4
    ? isNHWC ? [1, safeH, safeW, channels] : [1, channels, safeH, safeW]
    : [channels, safeH, safeW];

  const canvas = document.createElement('canvas');
  canvas.width = safeW;
  canvas.height = safeH;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D non disponibile per preparare il tensore immagine.');
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, safeW, safeH);
  ctx.drawImage(img, 0, 0, safeW, safeH);
  const pixels = ctx.getImageData(0, 0, safeW, safeH).data;

  // UINT8 models (e.g., ssd_mobilenet_v1_12)
  if (dtype === 'UINT8') {
    const out = new Uint8Array(safeW * safeH * channels);
    for (let y = 0; y < safeH; y++) {
      for (let x = 0; x < safeW; x++) {
        const pIdx = (y * safeW + x) * 4;
        for (let c = 0; c < channels; c++) {
          const val = channels === 1
            ? Math.round(0.299 * pixels[pIdx] + 0.587 * pixels[pIdx + 1] + 0.114 * pixels[pIdx + 2])
            : pixels[pIdx + c];
          if (isNHWC) {
            out[(y * safeW + x) * channels + c] = val;
          } else {
            out[c * safeH * safeW + y * safeW + x] = val;
          }
        }
      }
    }
    return new ort.Tensor('uint8', out, finalDims);
  }

  // Normalization profile matching official ONNX Model Zoo preprocessing
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const out = new Float32Array(safeW * safeH * channels);

  for (let y = 0; y < safeH; y++) {
    for (let x = 0; x < safeW; x++) {
      const pIdx = (y * safeW + x) * 4;
      for (let c = 0; c < channels; c++) {
        let v: number;
        if (channels === 1) {
          const lum = 0.299 * pixels[pIdx] + 0.587 * pixels[pIdx + 1] + 0.114 * pixels[pIdx + 2];
          v = zooId === 'emotion-ferplus' ? lum : lum / 255;
        } else {
          const px = pixels[pIdx + c];
          if (zooId === 'ultraface-rfb-320') {
            v = (px - 127) / 128;
          } else if (zooId === 'fast-neural-style-candy' || zooId === 'fast-neural-style-mosaic' || zooId === 'tiny-yolov2' || zooId === 'yolov2' || zooId === 'yolov3') {
            v = px;
          } else if (zooId === 'efficientnet-lite4') {
            v = (px - 127.0) / 128.0;
          } else if (zooId === 'googlenet' || zooId === 'vgg-16' || zooId === 'vgg-19' || zooId === 'alexnet' || zooId === 'caffenet' || zooId === 'age-gender-googlenet') {
            const bgrMean = [123.68, 116.779, 103.939];
            v = px - bgrMean[c];
          } else {
            v = (px / 255 - mean[c]) / std[c];
          }
        }
        if (isNHWC) {
          out[(y * safeW + x) * channels + c] = v;
        } else {
          out[c * safeH * safeW + y * safeW + x] = v;
        }
      }
    }
  }
  return new ort.Tensor('float32', out, finalDims);
}

function buildFallbackTensor(inputInfo: InspectedValueInfo, textSeed: string, zooId?: string): ort.Tensor {
  const dims = resolveDims(inputInfo.dims.length > 0 ? inputInfo.dims : [1, 16], zooId).map((d) =>
    Math.max(1, Math.min(256, d)),
  );
  const count = dims.reduce((a, b) => a * b, 1);
  if (inputInfo.dataType === 'INT64') {
    const data = new BigInt64Array(count);
    const words = textSeed.trim().split(/\s+/).filter(Boolean);
    for (let i = 0; i < count; i++) {
      if (inputInfo.name.toLowerCase().includes('mask')) {
        data[i] = i < Math.max(1, words.length) ? 1n : 0n;
      } else if (inputInfo.name.toLowerCase().includes('type')) {
        data[i] = 0n;
      } else {
        const w = words[i % Math.max(1, words.length)] ?? 'a';
        let h = 101;
        for (let k = 0; k < w.length; k++) h = (h * 31 + w.charCodeAt(k)) % 30000;
        data[i] = BigInt(100 + h);
      }
    }
    return new ort.Tensor('int64', data, dims);
  }
  if (inputInfo.dataType === 'INT32') {
    const data = new Int32Array(count);
    for (let i = 0; i < count; i++) data[i] = (i % 7) + 1;
    return new ort.Tensor('int32', data, dims);
  }
  if (inputInfo.dataType === 'UINT8') {
    const data = new Uint8Array(count);
    for (let i = 0; i < count; i++) data[i] = (i * 19) % 255;
    return new ort.Tensor('uint8', data, dims);
  }
  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    data[i] = ((i * 37) % 100) / 100;
  }
  return new ort.Tensor('float32', data, dims);
}

function renderImageOutputTensor(tensor: ort.Tensor): { dataUrl: string; dims: [number, number] } | null {
  const dims = tensor.dims as number[];
  const raw = tensor.data;
  if (!(raw instanceof Float32Array) && !(raw instanceof Uint8Array)) return null;

  let c = 1;
  let h = 0;
  let w = 0;
  if (dims.length === 4 && dims[0] === 1 && (dims[1] === 1 || dims[1] === 3) && dims[2] >= 32 && dims[3] >= 32) {
    c = dims[1];
    h = dims[2];
    w = dims[3];
  } else {
    return null;
  }

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const imgData = ctx.createImageData(w, h);

  // Detect scale (0..1 vs 0..255)
  let maxVal = -Infinity;
  const step = Math.max(1, Math.floor(raw.length / 4096));
  for (let i = 0; i < raw.length; i += step) {
    const v = Number(raw[i]);
    if (v > maxVal) maxVal = v;
  }
  const scale = maxVal <= 2.5 ? 255 : 1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const p = idx * 4;
      if (c === 1) {
        const g = Math.max(0, Math.min(255, Math.round(Number(raw[idx]) * scale)));
        imgData.data[p] = g;
        imgData.data[p + 1] = g;
        imgData.data[p + 2] = g;
        imgData.data[p + 3] = 255;
      } else {
        const r = Math.max(0, Math.min(255, Math.round(Number(raw[idx]) * scale)));
        const g = Math.max(0, Math.min(255, Math.round(Number(raw[h * w + idx]) * scale)));
        const b = Math.max(0, Math.min(255, Math.round(Number(raw[2 * h * w + idx]) * scale)));
        imgData.data[p] = r;
        imgData.data[p + 1] = g;
        imgData.data[p + 2] = b;
        imgData.data[p + 3] = 255;
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
  return { dataUrl: canvas.toDataURL('image/png'), dims: [w, h] };
}

export async function runRealOnnxInference(options: {
  cacheKey: string;
  onnxBytes: Uint8Array;
  zooId?: string;
  imageUrl?: string;
  textInput?: string;
  onProgress?: (stage: string, percent: number) => void;
}): Promise<RealOnnxRunResult> {
  const { cacheKey, onnxBytes, zooId, imageUrl, textInput = '', onProgress } = options;

  onProgress?.('Inizializzazione runtime WASM locale…', 15);
  await ensureLocalWasmReady();

  onProgress?.('Lettura signature reali dal file .onnx…', 28);
  const inspected = inspectOnnxBinary(onnxBytes);

  let sessionCreateMs = 0;
  let cached = sessionCache.get(cacheKey);
  if (!cached || cached.size !== onnxBytes.byteLength) {
    onProgress?.('Compilazione grafo ONNX reale in WebAssembly…', 45);
    const tCreate = performance.now();
    const session = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'basic',
    });
    sessionCreateMs = Math.max(0.1, performance.now() - tCreate);
    // Keep cache small (max 2 heavy sessions)
    if (sessionCache.size >= 2) {
      const oldest = sessionCache.keys().next().value;
      if (oldest) sessionCache.delete(oldest);
    }
    cached = { size: onnxBytes.byteLength, session };
    sessionCache.set(cacheKey, cached);
  }

  const session = cached.session;
  const feeds: Record<string, ort.Tensor> = {};
  const inputSummary: RealOnnxRunResult['inputSummary'] = [];

  onProgress?.('Preparazione tensori di ingresso…', 65);
  let loadedImg: HTMLImageElement | null = null;
  for (const inputName of session.inputNames) {
    const info: InspectedValueInfo =
      inspected.inputs.find((i) => i.name === inputName) ?? {
        name: inputName,
        dims: [1, 3, 224, 224],
        dataType: 'FLOAT32',
      };

    let tensor: ort.Tensor;
    const isImgTensor =
      (info.dims.length === 4 && (info.dims[1] === 1 || info.dims[1] === 3 || info.dims[3] === 1 || info.dims[3] === 3)) ||
      (info.dims.length === 3 && (info.dims[0] === 3 || info.dims[0] === 1));

    if (isImgTensor && imageUrl) {
      if (!loadedImg) loadedImg = await loadImageElement(imageUrl);
      tensor = buildImageTensor(loadedImg, info, zooId);
    } else {
      tensor = buildFallbackTensor(info, textInput, zooId);
    }

    feeds[inputName] = tensor;
    inputSummary.push({
      name: inputName,
      dims: [...(tensor.dims as number[])],
      type: tensor.type,
    });
  }

  onProgress?.('Esecuzione inferenza reale in corso…', 82);
  const tRun = performance.now();
  const outputMap = await session.run(feeds);
  const latencyMs = Math.max(0.1, performance.now() - tRun);

  onProgress?.('Analisi tensori di uscita…', 94);
  const outputs: RealTensorSummary[] = [];
  let outputImageDataUrl: string | undefined;
  let outputImageDims: [number, number] | undefined;
  let topPredictions: RealOnnxRunResult['topPredictions'] = [];

  for (const outName of session.outputNames) {
    const tensor = outputMap[outName];
    if (!tensor) continue;
    const dims = [...(tensor.dims as number[])];
    const data = tensor.data;
    const len = data.length;

    let min = 0;
    let max = 0;
    let sum = 0;
    let sampled = 0;
    const stride = Math.max(1, Math.floor(len / 4096));
    if (len > 0) {
      min = Number(data[0]);
      max = min;
      for (let i = 0; i < len; i += stride) {
        const v = Number(data[i]);
        if (!Number.isFinite(v)) continue;
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
        sampled++;
      }
    }

    // Check image-to-image output
    if (!outputImageDataUrl && dims.length === 4 && dims[2] >= 32 && dims[3] >= 32) {
      const rendered = renderImageOutputTensor(tensor);
      if (rendered) {
        outputImageDataUrl = rendered.dataUrl;
        outputImageDims = rendered.dims;
      }
    }

    // Compute top values for 1D/2D classification logits or small output vectors
    const topValues: RealTensorSummary['topValues'] = [];
    if (len > 0 && len <= 2500) {
      const indexed = Array.from({ length: len }, (_, i) => ({
        index: i,
        value: Number(data[i]),
      }))
        .filter((x) => Number.isFinite(x.value))
        .sort((a, b) => b.value - a.value)
        .slice(0, 10);

      for (const item of indexed) {
        topValues.push({
          index: item.index,
          value: item.value,
          label: labelForIndex(zooId, len, item.index),
        });
      }

      if (topPredictions.length === 0 && (len >= 2 && len <= 1024)) {
        const allNums = Array.from({ length: len }, (_, i) => Number(data[i]) || 0);
        const sumNums = allNums.reduce((a, b) => a + b, 0);
        const alreadyProbs = min >= 0 && max <= 1.01 && Math.abs(sumNums - 1) < 0.08;
        const probs = alreadyProbs ? allNums : softmax(allNums);
        topPredictions = indexed.slice(0, 8).map((item) => ({
          index: item.index,
          label: labelForIndex(zooId, len, item.index),
          score: item.value,
          prob: probs[item.index] ?? 0,
        }));
      }
    }

    outputs.push({
      name: outName,
      type: tensor.type,
      dims,
      elementCount: len,
      min,
      max,
      mean: sampled > 0 ? sum / sampled : 0,
      topValues,
    });
  }

  onProgress?.('Completato', 100);

  return {
    backend: 'onnxruntime-web / wasm (modello reale)',
    latencyMs,
    sessionCreateMs,
    inputSummary,
    outputs,
    topPredictions,
    outputImageDataUrl,
    outputImageDims,
    isImageOutput: Boolean(outputImageDataUrl),
    isClassification: topPredictions.length > 0 && !outputImageDataUrl,
    rawSummaryText: `${outputs.length} output · ${outputs.map((o) => `${o.name} [${o.dims.join('×')}]`).join(', ')}`,
  };
}
