import * as ort from 'onnxruntime-web/wasm';
import { ensureLocalWasmReady } from './onnxEngine';
import { inspectOnnxBinary, InspectedValueInfo } from './onnxGraphInspector';
import {
  getModelOutputContract,
  LoadedOutputDataset,
  loadOutputDataset,
  ModelOutputVisualKind,
} from './zooOutputDatasets';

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

export interface DetectedBox {
  x1: number; // normalized 0..1
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
  label: string;
  color: string;
}

export interface SegmentStat {
  classId: number;
  label: string;
  color: string;
  pixelCount: number;
  percent: number;
}

export interface RealOnnxRunResult {
  backend: string;
  visualKind: ModelOutputVisualKind;
  dataset: LoadedOutputDataset;
  latencyMs: number;
  sessionCreateMs: number;
  inputSummary: Array<{ name: string; dims: number[]; type: string }>;
  outputs: RealTensorSummary[];
  topPredictions: Array<{ index: number; label: string; score: number; prob: number; color: string }>;
  detections: DetectedBox[];
  segments: SegmentStat[];
  segmentationMaskDataUrl?: string;
  segmentationDims?: [number, number];
  outputImageDataUrl?: string;
  outputImageDims?: [number, number];
  outputHistogram?: { bins: string[]; r: number[]; g: number[]; b: number[]; lum: number[] };
  embeddingStats?: { dim: number; l2Norm: number; mean: number; std: number; sparsityPct: number; bins: string[]; counts: number[] };
  tokenCurves?: { tokens: string[]; startProbs: number[]; endProbs: number[]; extractedSpan: string };
  isImageOutput: boolean;
  isClassification: boolean;
  rawSummaryText: string;
}

const sessionCache = new Map<string, { size: number; session: ort.InferenceSession }>();

function labelFromDataset(dataset: LoadedOutputDataset, totalClasses: number, idx: number): string {
  if (idx >= 0 && idx < dataset.labels.length) return dataset.labels[idx];
  if (totalClasses === 1000) return `ImageNet #${idx}`;
  return `Classe #${idx}`;
}

function colorFromDataset(dataset: LoadedOutputDataset, idx: number): string {
  if (dataset.colors.length > 0) return dataset.colors[Math.abs(idx) % dataset.colors.length];
  return '#2563eb';
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [37, 99, 235];
  return [
    parseInt(clean.slice(0, 2), 16) || 0,
    parseInt(clean.slice(2, 4), 16) || 0,
    parseInt(clean.slice(4, 6), 16) || 0,
  ];
}

function softmax(arr: number[]): number[] {
  if (arr.length === 0) return [];
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(Math.max(-50, Math.min(50, v - max))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, x))));
}

function iou(a: DetectedBox, b: DetectedBox): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

function runNms(boxes: DetectedBox[], iouThreshold = 0.45, maxKeep = 25): DetectedBox[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: DetectedBox[] = [];
  for (const cand of sorted) {
    if (kept.length >= maxKeep) break;
    if (kept.every((k) => k.classId !== cand.classId || iou(k, cand) < iouThreshold)) {
      kept.push(cand);
    }
  }
  return kept;
}

function resolveDims(dims: number[], zooId?: string): number[] {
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
  const finalDims =
    dims.length === 4
      ? isNHWC
        ? [1, safeH, safeW, channels]
        : [1, channels, safeH, safeW]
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

  if (dtype === 'UINT8') {
    const out = new Uint8Array(safeW * safeH * channels);
    for (let y = 0; y < safeH; y++) {
      for (let x = 0; x < safeW; x++) {
        const pIdx = (y * safeW + x) * 4;
        for (let c = 0; c < channels; c++) {
          const val =
            channels === 1
              ? Math.round(0.299 * pixels[pIdx] + 0.587 * pixels[pIdx + 1] + 0.114 * pixels[pIdx + 2])
              : pixels[pIdx + c];
          if (isNHWC) out[(y * safeW + x) * channels + c] = val;
          else out[c * safeH * safeW + y * safeW + x] = val;
        }
      }
    }
    return new ort.Tensor('uint8', out, finalDims);
  }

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
          if (zooId === 'ultraface-rfb-320' || zooId === 'efficientnet-lite4') {
            v = (px - 127.0) / 128.0;
          } else if (
            zooId === 'fast-neural-style-candy' ||
            zooId === 'fast-neural-style-mosaic' ||
            zooId === 'tiny-yolov2' ||
            zooId === 'yolov2' ||
            zooId === 'yolov3'
          ) {
            v = px;
          } else if (
            zooId === 'googlenet' ||
            zooId === 'vgg-16' ||
            zooId === 'vgg-19' ||
            zooId === 'alexnet' ||
            zooId === 'caffenet' ||
            zooId === 'age-gender-googlenet'
          ) {
            const bgrMean = [123.68, 116.779, 103.939];
            v = px - bgrMean[c];
          } else {
            v = (px / 255 - mean[c]) / std[c];
          }
        }
        if (isNHWC) out[(y * safeW + x) * channels + c] = v;
        else out[c * safeH * safeW + y * safeW + x] = v;
      }
    }
  }
  return new ort.Tensor('float32', out, finalDims);
}

function buildFallbackTensor(inputInfo: InspectedValueInfo, textSeed: string, zooId?: string): ort.Tensor {
  const dims = resolveDims(inputInfo.dims.length > 0 ? inputInfo.dims : [1, 16], zooId).map((d) =>
    Math.max(1, Math.min(128, d)),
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
        for (let k = 0; k < w.length; k++) h = (h * 31 + w.charCodeAt(k)) % 28000;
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
  for (let i = 0; i < count; i++) data[i] = ((i * 37) % 100) / 100;
  return new ort.Tensor('float32', data, dims);
}

function renderImageOutputTensor(tensor: ort.Tensor): {
  dataUrl: string;
  dims: [number, number];
  histogram: { bins: string[]; r: number[]; g: number[]; b: number[]; lum: number[] };
} | null {
  const dims = tensor.dims as number[];
  const raw = tensor.data;
  if (!(raw instanceof Float32Array) && !(raw instanceof Uint8Array)) return null;
  if (dims.length !== 4 || dims[0] !== 1 || (dims[1] !== 1 && dims[1] !== 3) || dims[2] < 32 || dims[3] < 32) {
    return null;
  }

  const c = dims[1];
  const h = dims[2];
  const w = dims[3];
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const imgData = ctx.createImageData(w, h);

  let maxVal = -Infinity;
  const step = Math.max(1, Math.floor(raw.length / 4096));
  for (let i = 0; i < raw.length; i += step) {
    const v = Number(raw[i]);
    if (v > maxVal) maxVal = v;
  }
  const scale = maxVal <= 2.5 ? 255 : 1;

  const rHist = new Array<number>(16).fill(0);
  const gHist = new Array<number>(16).fill(0);
  const bHist = new Array<number>(16).fill(0);
  const lHist = new Array<number>(16).fill(0);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const p = idx * 4;
      let rv = 0;
      let gv = 0;
      let bv = 0;
      if (c === 1) {
        rv = gv = bv = Math.max(0, Math.min(255, Math.round(Number(raw[idx]) * scale)));
      } else {
        rv = Math.max(0, Math.min(255, Math.round(Number(raw[idx]) * scale)));
        gv = Math.max(0, Math.min(255, Math.round(Number(raw[h * w + idx]) * scale)));
        bv = Math.max(0, Math.min(255, Math.round(Number(raw[2 * h * w + idx]) * scale)));
      }
      imgData.data[p] = rv;
      imgData.data[p + 1] = gv;
      imgData.data[p + 2] = bv;
      imgData.data[p + 3] = 255;

      if (idx % 4 === 0) {
        rHist[Math.min(15, rv >> 4)]++;
        gHist[Math.min(15, gv >> 4)]++;
        bHist[Math.min(15, bv >> 4)]++;
        const lv = Math.round(0.299 * rv + 0.587 * gv + 0.114 * bv);
        lHist[Math.min(15, lv >> 4)]++;
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
  const norm = (arr: number[]) => {
    const tot = arr.reduce((a, b) => a + b, 0) || 1;
    return arr.map((v) => Number(((v / tot) * 100).toFixed(1)));
  };
  return {
    dataUrl: canvas.toDataURL('image/png'),
    dims: [w, h],
    histogram: {
      bins: Array.from({ length: 16 }, (_, i) => `${i * 16}`),
      r: norm(rHist),
      g: norm(gHist),
      b: norm(bHist),
      lum: norm(lHist),
    },
  };
}

function decodeSegmentationOutput(
  tensor: ort.Tensor,
  dataset: LoadedOutputDataset,
): { maskDataUrl: string; dims: [number, number]; segments: SegmentStat[] } | null {
  const dims = tensor.dims as number[];
  const data = tensor.data;
  if (!(data instanceof Float32Array)) return null;
  if (dims.length !== 4 || dims[0] !== 1 || dims[1] < 2 || dims[2] < 8 || dims[3] < 8) return null;

  const classes = dims[1];
  const h = dims[2];
  const w = dims[3];
  const hw = h * w;

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const imgData = ctx.createImageData(w, h);

  const counts = new Int32Array(classes);
  const rgbPalette = Array.from({ length: classes }, (_, c) => hexToRgb(colorFromDataset(dataset, c)));

  for (let i = 0; i < hw; i++) {
    let bestC = 0;
    let bestV = data[i];
    for (let c = 1; c < classes; c++) {
      const v = data[c * hw + i];
      if (v > bestV) {
        bestV = v;
        bestC = c;
      }
    }
    counts[bestC]++;
    const [r, g, b] = rgbPalette[bestC];
    const p = i * 4;
    imgData.data[p] = r;
    imgData.data[p + 1] = g;
    imgData.data[p + 2] = b;
    imgData.data[p + 3] = bestC === 0 && dataset.id === 'voc-21' ? 60 : 210;
  }

  ctx.putImageData(imgData, 0, 0);

  const segments: SegmentStat[] = [];
  for (let c = 0; c < classes; c++) {
    if (counts[c] > 0) {
      segments.push({
        classId: c,
        label: labelFromDataset(dataset, classes, c),
        color: colorFromDataset(dataset, c),
        pixelCount: counts[c],
        percent: Number(((counts[c] / hw) * 100).toFixed(2)),
      });
    }
  }
  segments.sort((a, b) => b.percent - a.percent);
  return { maskDataUrl: canvas.toDataURL('image/png'), dims: [w, h], segments };
}

function decodeDetections(
  outputMap: ort.InferenceSession.OnnxValueMapType,
  outputNames: readonly string[],
  zooId: string | undefined,
  dataset: LoadedOutputDataset,
): DetectedBox[] {
  const candidates: DetectedBox[] = [];

  // 1. UltraFace RFB-320: scores [1, N, 2], boxes [1, N, 4]
  if (zooId === 'ultraface-rfb-320' && outputNames.length >= 2) {
    const scoresT = outputMap['scores'] ?? outputMap[outputNames[0]];
    const boxesT = outputMap['boxes'] ?? outputMap[outputNames[1]];
    if (scoresT && boxesT && scoresT.dims.length === 3 && boxesT.dims.length === 3) {
      const n = scoresT.dims[1] as number;
      const sc = scoresT.data;
      const bx = boxesT.data;
      for (let i = 0; i < n; i++) {
        const faceScore = Number(sc[i * 2 + 1]);
        if (faceScore >= 0.25) {
          candidates.push({
            x1: Math.max(0, Math.min(1, Number(bx[i * 4 + 0]))),
            y1: Math.max(0, Math.min(1, Number(bx[i * 4 + 1]))),
            x2: Math.max(0, Math.min(1, Number(bx[i * 4 + 2]))),
            y2: Math.max(0, Math.min(1, Number(bx[i * 4 + 3]))),
            score: faceScore,
            classId: 1,
            label: labelFromDataset(dataset, 2, 1),
            color: '#2563eb',
          });
        }
      }
      return runNms(candidates, 0.35, 20);
    }
  }

  // 2. SSD-MobileNetV1: detection_boxes [1, N, 4], detection_classes [1, N], detection_scores [1, N]
  const detBoxes = outputMap['detection_boxes'];
  const detClasses = outputMap['detection_classes'];
  const detScores = outputMap['detection_scores'];
  if (detBoxes && detClasses && detScores) {
    const n = detScores.data.length;
    for (let i = 0; i < n; i++) {
      const score = Number(detScores.data[i]);
      if (score >= 0.15) {
        const clsId = Math.max(0, Math.round(Number(detClasses.data[i])) - (dataset.id === 'coco-91' ? 1 : 0));
        const y1 = Number(detBoxes.data[i * 4 + 0]);
        const x1 = Number(detBoxes.data[i * 4 + 1]);
        const y2 = Number(detBoxes.data[i * 4 + 2]);
        const x2 = Number(detBoxes.data[i * 4 + 3]);
        candidates.push({
          x1: Math.max(0, Math.min(1, x1)),
          y1: Math.max(0, Math.min(1, y1)),
          x2: Math.max(0, Math.min(1, x2)),
          y2: Math.max(0, Math.min(1, y2)),
          score,
          classId: clsId,
          label: labelFromDataset(dataset, dataset.labels.length, clsId),
          color: colorFromDataset(dataset, clsId),
        });
      }
    }
    return runNms(candidates, 0.45, 25);
  }

  // 3. Faster R-CNN / Mask R-CNN / SSD / RetinaNet: boxes [N,4], labels [N], scores [N]
  const boxesKey = outputNames.find((k) => k.toLowerCase().includes('box'));
  const labelsKey = outputNames.find((k) => k.toLowerCase().includes('label'));
  const scoresKey = outputNames.find((k) => k.toLowerCase().includes('score'));
  if (boxesKey && labelsKey && scoresKey) {
    const bt = outputMap[boxesKey];
    const lt = outputMap[labelsKey];
    const st = outputMap[scoresKey];
    const n = st.data.length;
    // Detect if pixel coordinates (>1.5) vs normalized (0..1)
    let maxCoord = 0;
    for (let i = 0; i < Math.min(40, bt.data.length); i++) {
      maxCoord = Math.max(maxCoord, Math.abs(Number(bt.data[i])));
    }
    const denom = maxCoord > 1.5 ? Math.max(maxCoord, 300) : 1;
    for (let i = 0; i < n; i++) {
      const score = Number(st.data[i]);
      if (score >= 0.15) {
        const clsId = Math.max(0, Number(lt.data[i]));
        candidates.push({
          x1: Math.max(0, Math.min(1, Number(bt.data[i * 4 + 0]) / denom)),
          y1: Math.max(0, Math.min(1, Number(bt.data[i * 4 + 1]) / denom)),
          x2: Math.max(0, Math.min(1, Number(bt.data[i * 4 + 2]) / denom)),
          y2: Math.max(0, Math.min(1, Number(bt.data[i * 4 + 3]) / denom)),
          score,
          classId: clsId,
          label: labelFromDataset(dataset, dataset.labels.length, clsId),
          color: colorFromDataset(dataset, clsId),
        });
      }
    }
    return runNms(candidates, 0.45, 25);
  }

  // 4. Tiny YOLOv2 [1, 125, 13, 13] -> 5 anchors x (5 + 20 classes VOC)
  if (zooId === 'tiny-yolov2') {
    const t = outputMap[outputNames[0]];
    if (t && t.dims.length === 4 && t.dims[1] === 125) {
      const anchors = [
        [1.08, 1.19], [3.42, 4.41], [6.63, 11.38], [9.42, 5.11], [16.62, 10.52],
      ];
      const gh = t.dims[2] as number;
      const gw = t.dims[3] as number;
      const hw = gh * gw;
      const d = t.data;
      for (let cy = 0; cy < gh; cy++) {
        for (let cx = 0; cx < gw; cx++) {
          for (let a = 0; a < 5; a++) {
            const base = a * 25;
            const tx = Number(d[(base + 0) * hw + cy * gw + cx]);
            const ty = Number(d[(base + 1) * hw + cy * gw + cx]);
            const tw = Number(d[(base + 2) * hw + cy * gw + cx]);
            const th = Number(d[(base + 3) * hw + cy * gw + cx]);
            const obj = sigmoid(Number(d[(base + 4) * hw + cy * gw + cx]));
            if (obj < 0.2) continue;
            const clsLogits: number[] = [];
            for (let c = 0; c < 20; c++) clsLogits.push(Number(d[(base + 5 + c) * hw + cy * gw + cx]));
            const probs = softmax(clsLogits);
            let bestC = 0;
            for (let c = 1; c < 20; c++) if (probs[c] > probs[bestC]) bestC = c;
            const conf = obj * probs[bestC];
            if (conf < 0.15) continue;
            const bx = (cx + sigmoid(tx)) / gw;
            const by = (cy + sigmoid(ty)) / gh;
            const bw = (anchors[a][0] * Math.exp(Math.min(4, tw))) / gw;
            const bh = (anchors[a][1] * Math.exp(Math.min(4, th))) / gh;
            candidates.push({
              x1: Math.max(0, bx - bw / 2),
              y1: Math.max(0, by - bh / 2),
              x2: Math.min(1, bx + bw / 2),
              y2: Math.min(1, by + bh / 2),
              score: conf,
              classId: bestC,
              label: labelFromDataset(dataset, 20, bestC),
              color: colorFromDataset(dataset, bestC),
            });
          }
        }
      }
      return runNms(candidates, 0.45, 25);
    }
  }

  return candidates;
}

function buildEmbeddingStats(data: ArrayLike<number | bigint>): RealOnnxRunResult['embeddingStats'] {
  const dim = data.length;
  if (dim === 0) return undefined;
  let sum = 0;
  let sumSq = 0;
  let zeros = 0;
  const nums: number[] = [];
  for (let i = 0; i < dim; i++) {
    const v = Number(data[i]);
    if (!Number.isFinite(v)) continue;
    nums.push(v);
    sum += v;
    sumSq += v * v;
    if (Math.abs(v) < 0.01) zeros++;
  }
  const n = Math.max(1, nums.length);
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  const min = Math.min(...nums);
  const max = Math.max(...nums);
  const span = Math.max(1e-6, max - min);
  const binCount = 16;
  const counts = new Array<number>(binCount).fill(0);
  for (const v of nums) {
    const bi = Math.min(binCount - 1, Math.floor(((v - min) / span) * binCount));
    counts[bi]++;
  }
  const bins = Array.from({ length: binCount }, (_, i) => (min + (i / binCount) * span).toFixed(2));
  return {
    dim,
    l2Norm: Math.sqrt(sumSq),
    mean,
    std: Math.sqrt(variance),
    sparsityPct: (zeros / n) * 100,
    bins,
    counts,
  };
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

  const contract = zooId
    ? getModelOutputContract(zooId)
    : { datasetId: 'none' as const, visualKind: 'classification' as const };

  onProgress?.('Download / verifica dataset classi di output…', 10);
  const dataset = await loadOutputDataset(contract.datasetId);

  onProgress?.('Inizializzazione runtime WASM locale…', 20);
  await ensureLocalWasmReady();

  onProgress?.('Lettura signature reali dal file .onnx…', 32);
  const inspected = inspectOnnxBinary(onnxBytes);

  let sessionCreateMs = 0;
  let cached = sessionCache.get(cacheKey);
  if (!cached || cached.size !== onnxBytes.byteLength) {
    onProgress?.('Compilazione grafo ONNX reale in WebAssembly…', 46);
    const tCreate = performance.now();
    const session = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'basic',
    });
    sessionCreateMs = Math.max(0.1, performance.now() - tCreate);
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

  onProgress?.('Preparazione tensori di ingresso…', 64);
  let loadedImg: HTMLImageElement | null = null;
  for (const inputName of session.inputNames) {
    const info: InspectedValueInfo = inspected.inputs.find((i) => i.name === inputName) ?? {
      name: inputName,
      dims: [1, 3, 224, 224],
      dataType: 'FLOAT32',
    };
    const isImgTensor =
      (info.dims.length === 4 &&
        (info.dims[1] === 1 || info.dims[1] === 3 || info.dims[3] === 1 || info.dims[3] === 3)) ||
      (info.dims.length === 3 && (info.dims[0] === 3 || info.dims[0] === 1));

    let tensor: ort.Tensor;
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

  onProgress?.('Decodifica output nel formato specifico del modello…', 93);
  const outputs: RealTensorSummary[] = [];
  let outputImageDataUrl: string | undefined;
  let outputImageDims: [number, number] | undefined;
  let outputHistogram: RealOnnxRunResult['outputHistogram'];
  let segmentationMaskDataUrl: string | undefined;
  let segmentationDims: [number, number] | undefined;
  let segments: SegmentStat[] = [];
  let detections: DetectedBox[] = [];
  let embeddingStats: RealOnnxRunResult['embeddingStats'];
  let tokenCurves: RealOnnxRunResult['tokenCurves'];
  let topPredictions: RealOnnxRunResult['topPredictions'] = [];

  // Infer visualKind if an uploaded/unknown model matches a known shape
  let visualKind = contract.visualKind;
  if (visualKind === 'detection') {
    detections = decodeDetections(outputMap, session.outputNames, zooId, dataset);
  }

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

    // Segmentation mask decoding
    if (
      (visualKind === 'segmentation' || (dims.length === 4 && dims[1] >= 10 && dims[1] <= 30 && dims[2] >= 16)) &&
      !segmentationMaskDataUrl
    ) {
      const seg = decodeSegmentationOutput(tensor, dataset);
      if (seg) {
        visualKind = 'segmentation';
        segmentationMaskDataUrl = seg.maskDataUrl;
        segmentationDims = seg.dims;
        segments = seg.segments;
      }
    }

    // Image-to-image decoding (Style transfer / Super Resolution)
    if (
      !outputImageDataUrl &&
      !segmentationMaskDataUrl &&
      dims.length === 4 &&
      (dims[1] === 1 || dims[1] === 3) &&
      dims[2] >= 32 &&
      dims[3] >= 32
    ) {
      const rendered = renderImageOutputTensor(tensor);
      if (rendered) {
        visualKind = 'image_out';
        outputImageDataUrl = rendered.dataUrl;
        outputImageDims = rendered.dims;
        outputHistogram = rendered.histogram;
      }
    }

    // Face Embedding stats
    if (visualKind === 'embedding' && !embeddingStats && !Array.isArray(data) && len >= 64 && len <= 4096) {
      embeddingStats = buildEmbeddingStats(data as ArrayLike<number | bigint>);
    }

    // Top-K predictions for classifiers / NLP
    const topValues: RealTensorSummary['topValues'] = [];
    if (len > 0 && len <= 2500) {
      const indexed = Array.from({ length: len }, (_, i) => ({
        index: i,
        value: Number(data[i]),
      }))
        .filter((x) => Number.isFinite(x.value))
        .sort((a, b) => b.value - a.value)
        .slice(0, 12);

      for (const item of indexed) {
        topValues.push({
          index: item.index,
          value: item.value,
          label: labelFromDataset(dataset, len, item.index),
        });
      }

      if (
        topPredictions.length === 0 &&
        (visualKind === 'classification' || visualKind === 'nlp_class') &&
        len >= 2 &&
        len <= 1024
      ) {
        const allNums = Array.from({ length: len }, (_, i) => Number(data[i]) || 0);
        const sumNums = allNums.reduce((a, b) => a + b, 0);
        const alreadyProbs = min >= 0 && max <= 1.01 && Math.abs(sumNums - 1) < 0.08;
        const probs = alreadyProbs ? allNums : softmax(allNums);
        topPredictions = indexed.slice(0, 10).map((item) => ({
          index: item.index,
          label: labelFromDataset(dataset, len, item.index),
          score: item.value,
          prob: probs[item.index] ?? 0,
          color: colorFromDataset(dataset, item.index),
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

  // NLP QA start/end span curves if present
  if (visualKind === 'nlp_qa' && session.outputNames.length >= 2) {
    const startT = outputMap[session.outputNames[0]];
    const endT = outputMap[session.outputNames[1]];
    if (startT && endT) {
      const words = textInput.trim().split(/\s+/).filter(Boolean).slice(0, 32);
      const n = Math.max(1, Math.min(words.length || 16, startT.data.length, endT.data.length));
      const sArr = softmax(Array.from({ length: n }, (_, i) => Number(startT.data[i]) || 0));
      const eArr = softmax(Array.from({ length: n }, (_, i) => Number(endT.data[i]) || 0));
      let sBest = 0;
      let eBest = 0;
      for (let i = 1; i < n; i++) if (sArr[i] > sArr[sBest]) sBest = i;
      for (let i = sBest; i < n; i++) if (eArr[i] > eArr[eBest]) eBest = i;
      tokenCurves = {
        tokens: words.length > 0 ? words.slice(0, n) : Array.from({ length: n }, (_, i) => `t${i}`),
        startProbs: sArr.map((v) => Number((v * 100).toFixed(2))),
        endProbs: eArr.map((v) => Number((v * 100).toFixed(2))),
        extractedSpan: words.length > 0 ? words.slice(sBest, Math.max(sBest + 1, eBest + 1)).join(' ') : `Span [${sBest}..${eBest}]`,
      };
    }
  }

  onProgress?.('Completato', 100);

  return {
    backend: 'onnxruntime-web / wasm (modello reale)',
    visualKind,
    dataset,
    latencyMs,
    sessionCreateMs,
    inputSummary,
    outputs,
    topPredictions,
    detections,
    segments,
    segmentationMaskDataUrl,
    segmentationDims,
    outputImageDataUrl,
    outputImageDims,
    outputHistogram,
    embeddingStats,
    tokenCurves,
    isImageOutput: Boolean(outputImageDataUrl),
    isClassification: topPredictions.length > 0 && !outputImageDataUrl && !segmentationMaskDataUrl,
    rawSummaryText: `${outputs.length} output · ${dataset.labels.length > 0 ? `${dataset.labels.length} classi (${dataset.id})` : visualKind}`,
  };
}
