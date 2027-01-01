import { InferenceResult, UserPreferences } from '../types';
import { loadPresetSession, runOnnxInference } from './onnxEngine';

export interface SectorMetrics {
  name: 'Sinistra' | 'Centro' | 'Destra';
  brightness: number; // 0..1
  edgeDensity: number; // 0..1
  hazardRatio: number; // 0..1 (red/orange/amber alert pixels)
  darkWallRatio: number; // 0..1 (very dark blocking wall pixels)
  occupancy: number; // 0..1 combined obstacle likelihood
  clearance: number; // 0..1 free space likelihood
}

export interface VisionAnalysisResult {
  sectors: [SectorMetrics, SectorMetrics, SectorMetrics];
  globalContrast: number;
  visionVector: number[]; // 16-dim tensor for vision-arcade / vision-robot ONNX models
  inference: InferenceResult;
  explanation: string;
}

function clamp01(val: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(val) ? val : 0));
}

export function extractSectorMetricsFromCanvas(canvas: HTMLCanvasElement): {
  sectors: [SectorMetrics, SectorMetrics, SectorMetrics];
  globalContrast: number;
  visionVector: number[];
} {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx || w === 0 || h === 0) {
    const empty: SectorMetrics = {
      name: 'Centro',
      brightness: 0.5,
      edgeDensity: 0,
      hazardRatio: 0,
      darkWallRatio: 0,
      occupancy: 0.2,
      clearance: 0.8,
    };
    return {
      sectors: [{ ...empty, name: 'Sinistra' }, empty, { ...empty, name: 'Destra' }],
      globalContrast: 0.3,
      visionVector: new Array<number>(16).fill(0.25),
    };
  }

  const { data } = ctx.getImageData(0, 0, w, h);

  // Focus on the navigation band (18% to 82% vertically) to ignore ceiling/sky and robot hood edges
  const yStart = Math.floor(h * 0.18);
  const yEnd = Math.floor(h * 0.82);

  // Precompute luminance for edge gradient & global contrast
  const lums = new Float32Array(w * h);
  let lumTotal = 0;
  let lumCount = 0;
  for (let y = yStart; y < yEnd; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const lum = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
      lums[y * w + x] = lum;
      lumTotal += lum;
      lumCount++;
    }
  }
  const meanLum = lumTotal / Math.max(1, lumCount);
  let varSum = 0;
  for (let y = yStart; y < yEnd; y++) {
    for (let x = 0; x < w; x++) {
      varSum += (lums[y * w + x] - meanLum) ** 2;
    }
  }
  const globalContrast = clamp01(Math.sqrt(varSum / Math.max(1, lumCount)) * 2.4);

  const third = Math.floor(w / 3);
  const sectorBounds: Array<{ name: SectorMetrics['name']; x0: number; x1: number }> = [
    { name: 'Sinistra', x0: 0, x1: third },
    { name: 'Centro', x0: third, x1: third * 2 },
    { name: 'Destra', x0: third * 2, x1: w },
  ];

  const sectors = sectorBounds.map(({ name, x0, x1 }) => {
    let count = 0;
    let lumSum = 0;
    let edgeSum = 0;
    let hazardCount = 0;
    let darkCount = 0;

    for (let y = yStart; y < yEnd - 1; y++) {
      for (let x = x0; x < x1 - 1; x++) {
        const pIdx = (y * w + x) * 4;
        const r = data[pIdx];
        const g = data[pIdx + 1];
        const b = data[pIdx + 2];
        const lum = lums[y * w + x];

        count++;
        lumSum += lum;

        // Edge magnitude
        const dx = Math.abs(lum - lums[y * w + x + 1]);
        const dy = Math.abs(lum - lums[(y + 1) * w + x]);
        edgeSum += dx + dy;

        // Detect red / orange / crimson hazard obstacles strongly
        const isWarmHazard = r > 140 && r - g > 42 && r - b > 60;
        const isCrimsonHazard = r > 120 && r > g * 1.9 && r > b * 1.45;
        if (isWarmHazard || isCrimsonHazard) {
          hazardCount++;
        }

        // Dark matte wall or solid dark barrier
        if (lum < 0.24 && r < 95 && g < 95 && b < 110) {
          darkCount++;
        }
      }
    }

    const brightness = lumSum / Math.max(1, count);
    const edgeDensity = clamp01((edgeSum / Math.max(1, count)) * 4.2);
    const hazardRatio = clamp01((hazardCount / Math.max(1, count)) * 3.2);
    const darkWallRatio = clamp01((darkCount / Math.max(1, count)) * 1.45);

    const occupancy = clamp01(
      hazardRatio * 0.72 + darkWallRatio * 0.5 + edgeDensity * 0.32,
    );
    const clearance = clamp01(
      (1 - hazardRatio * 0.9) * 0.5 + brightness * 0.38 + (1 - edgeDensity * 0.6) * 0.22 - darkWallRatio * 0.38,
    );

    return {
      name,
      brightness,
      edgeDensity,
      hazardRatio,
      darkWallRatio,
      occupancy,
      clearance,
    };
  }) as [SectorMetrics, SectorMetrics, SectorMetrics];

  const [left, center, right] = sectors;
  const diffLR = clamp01(0.5 + (left.occupancy - right.occupancy + (left.darkWallRatio - right.darkWallRatio) * 0.7) * 0.85);
  const diffRL = clamp01(0.5 + (right.occupancy - left.occupancy + (right.darkWallRatio - left.darkWallRatio) * 0.7) * 0.85);
  const alertCenter = clamp01(center.hazardRatio * 0.95 + center.occupancy * 0.45);

  const visionVector = [
    left.occupancy,
    center.occupancy,
    right.occupancy,
    left.hazardRatio,
    center.hazardRatio,
    right.hazardRatio,
    left.clearance,
    center.clearance,
    right.clearance,
    left.darkWallRatio,
    right.darkWallRatio,
    center.edgeDensity,
    diffLR,
    diffRL,
    globalContrast,
    alertCenter,
  ];

  return { sectors, globalContrast, visionVector };
}

export async function analyzeImageSourceWithOnnx(
  imageUrl: string,
  domain: 'arcade' | 'robot',
  preferences: UserPreferences,
  sourceLabel?: string,
): Promise<VisionAnalysisResult> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Impossibile leggere i pixel dell’immagine in locale.'));
    el.src = imageUrl;
  });

  const canvas = document.createElement('canvas');
  canvas.width = 160;
  canvas.height = 120;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D non disponibile.');
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  return analyzeCanvasWithOnnx(canvas, domain, preferences, sourceLabel);
}

export async function analyzeCanvasWithOnnx(
  canvas: HTMLCanvasElement,
  domain: 'arcade' | 'robot',
  preferences: UserPreferences,
  sourceLabel?: string,
): Promise<VisionAnalysisResult> {
  const { sectors, globalContrast, visionVector } = extractSectorMetricsFromCanvas(canvas);
  const presetId = domain === 'arcade' ? 'vision-arcade' : 'vision-robot';
  const runtime = await loadPresetSession(presetId, preferences.executionBackend);

  // Neutral modality weights for pure vision models so spatial ratios are preserved faithfully
  const visionPrefs: UserPreferences = {
    ...preferences,
    weightText: 1.0,
    weightNumeric: 1.0,
    weightVisual: 1.0,
    softmaxTemperature: Math.min(preferences.softmaxTemperature, 0.75),
  };

  const inference = await runOnnxInference(runtime, visionVector, visionPrefs, sourceLabel);

  const [left, center, right] = sectors;
  const explanation = `Settori visivi → Sinistra: ingombro ${Math.round(left.occupancy * 100)}% (pericolo ${Math.round(left.hazardRatio * 100)}%, scuro ${Math.round(left.darkWallRatio * 100)}%) · Centro: ingombro ${Math.round(center.occupancy * 100)}% (pericolo ${Math.round(center.hazardRatio * 100)}%) · Destra: ingombro ${Math.round(right.occupancy * 100)}% (spazio libero ${Math.round(right.clearance * 100)}%). Decisione ONNX: ${inference.predictedLabel} (${(inference.confidence * 100).toFixed(1)}%).`;

  return {
    sectors,
    globalContrast,
    visionVector,
    inference,
    explanation,
  };
}
