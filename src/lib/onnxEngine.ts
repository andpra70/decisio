import * as ort from 'onnxruntime-web/wasm';
import {
  CustomModelMeta,
  DecisionClassSpec,
  FEATURE_LABELS,
  FeatureContribution,
  InferenceResult,
  ModelPresetId,
  OnnxModelPreset,
  UserPreferences,
} from '../types';
import { buildOnnxModelBytes, getPresetById } from './onnxModelBuilder';

// Configure ONNX Runtime Web (pure WASM build) to load the local WASM binary
// directly via fetch into `wasmBinary`, avoiding Vite dev `?import` errors on
// files inside /public and avoiding any JSEP/WebGPU or external CDN requests.
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

let wasmBinaryPromise: Promise<void> | null = null;

export async function ensureLocalWasmReady(): Promise<void> {
  if (ort.env.wasm.wasmBinary) return;
  if (!wasmBinaryPromise) {
    wasmBinaryPromise = (async () => {
      const response = await fetch('/ort/ort-wasm-simd-threaded.wasm');
      if (!response.ok) {
        throw new Error(`Impossibile scaricare il runtime WASM locale (HTTP ${response.status}).`);
      }
      const buffer = await response.arrayBuffer();
      ort.env.wasm.wasmBinary = new Uint8Array(buffer);
    })().catch((err) => {
      wasmBinaryPromise = null;
      throw err;
    });
  }
  await wasmBinaryPromise;
}

export interface LoadedOnnxRuntime {
  session: ort.InferenceSession;
  preset: OnnxModelPreset | null;
  customMeta: CustomModelMeta | null;
  modelBytes: Uint8Array;
  backend: string;
}

const sessionCache = new Map<string, LoadedOnnxRuntime>();

export function softmaxWithTemp(logits: number[], temperature: number): number[] {
  const safeTemp = Math.max(0.15, Math.min(3, temperature));
  const scaled = logits.map((v) => v / safeTemp);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

function getDefaultCustomClasses(count: number, customLabels?: string[]): DecisionClassSpec[] {
  const palette = ['#16A34A', '#2563EB', '#D97706', '#DC2626', '#7C3AED', '#0D9488', '#DB2777', '#4F46E5'];
  return Array.from({ length: count }, (_, idx) => ({
    id: `class_${idx}`,
    label: customLabels?.[idx] ?? `Classe ${idx + 1}`,
    color: palette[idx % palette.length],
    description: 'Output generato dal modello ONNX locale.',
  }));
}

export async function loadPresetSession(
  presetId: Exclude<ModelPresetId, 'custom'>,
  preferredBackend: UserPreferences['executionBackend'] = 'wasm',
): Promise<LoadedOnnxRuntime> {
  const cacheKey = `${presetId}:${preferredBackend}`;
  const cached = sessionCache.get(cacheKey);
  if (cached) return cached;

  const preset = getPresetById(presetId);
  const bytes = buildOnnxModelBytes(preset);

  await ensureLocalWasmReady();

  const providers: ort.InferenceSession.ExecutionProviderConfig[] =
    preferredBackend === 'auto' ? ['wasm'] : ['wasm'];

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: providers,
    graphOptimizationLevel: 'all',
  });

  const runtime: LoadedOnnxRuntime = {
    session,
    preset,
    customMeta: null,
    modelBytes: bytes,
    backend: 'WebAssembly SIMD locale',
  };

  sessionCache.set(cacheKey, runtime);
  return runtime;
}

export async function loadCustomOnnxSession(
  fileName: string,
  bytes: Uint8Array,
  metaOverride?: {
    modelDisplayName?: string;
    classLabels?: string[];
    featureLabels?: string[];
    cacheKey?: string;
  },
): Promise<LoadedOnnxRuntime> {
  await ensureLocalWasmReady();

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  const inputNames = [...session.inputNames];
  const outputNames = [...session.outputNames];

  const runtime: LoadedOnnxRuntime = {
    session,
    preset: null,
    customMeta: {
      fileName,
      sizeBytes: bytes.byteLength,
      inputNames,
      outputNames,
      inputShape: [1, 16],
      loadedAt: Date.now(),
      modelDisplayName: metaOverride?.modelDisplayName,
      classLabels: metaOverride?.classLabels,
      featureLabels: metaOverride?.featureLabels,
    },
    modelBytes: bytes,
    backend: 'WebAssembly SIMD locale',
  };

  sessionCache.set('custom', runtime);
  if (metaOverride?.cacheKey) {
    sessionCache.set(metaOverride.cacheKey, runtime);
  }
  return runtime;
}

export function getCustomRuntime(): LoadedOnnxRuntime | null {
  return sessionCache.get('custom') ?? null;
}

export function clearCustomRuntime(): void {
  sessionCache.delete('custom');
}

function adaptVectorLength(vector: number[], targetLen: number): Float32Array {
  const out = new Float32Array(targetLen);
  for (let i = 0; i < targetLen; i++) {
    out[i] = i < vector.length ? vector[i] : 0;
  }
  return out;
}

function computeAnalyticContributions(
  preset: OnnxModelPreset,
  inputVector: number[],
  predictedClassIndex: number,
  temperature: number,
): FeatureContribution[] {
  // Fast local finite-difference attribution over the exact MLP weights (no extra WASM round-trip overhead)
  const forwardLogits = (vec: number[]): number[] => {
    const h = new Array<number>(preset.hiddenDim).fill(0);
    for (let j = 0; j < preset.hiddenDim; j++) {
      let sum = preset.b1[j];
      for (let i = 0; i < preset.inputDim; i++) {
        sum += vec[i] * preset.w1[i * preset.hiddenDim + j];
      }
      h[j] = sum > 0 ? sum : 0;
    }
    const out = new Array<number>(preset.classes.length).fill(0);
    for (let c = 0; c < preset.classes.length; c++) {
      let sum = preset.b2[c];
      for (let j = 0; j < preset.hiddenDim; j++) {
        sum += h[j] * preset.w2[j * preset.classes.length + c];
      }
      out[c] = sum;
    }
    return out;
  };

  const baseProb = softmaxWithTemp(forwardLogits(inputVector), temperature)[predictedClassIndex];
  const contributions: FeatureContribution[] = [];

  for (let i = 0; i < preset.inputDim; i++) {
    const perturbed = [...inputVector];
    perturbed[i] = 0;
    const pertProb = softmaxWithTemp(forwardLogits(perturbed), temperature)[predictedClassIndex];
    contributions.push({
      index: i,
      label: preset.featureLabels[i] ?? FEATURE_LABELS[i] ?? `Feature ${i + 1}`,
      value: inputVector[i],
      impact: baseProb - pertProb,
    });
  }

  return contributions.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
}

export async function runOnnxInference(
  runtime: LoadedOnnxRuntime,
  rawFeatures: number[],
  preferences: UserPreferences,
  sourceLabel?: string,
): Promise<InferenceResult> {
  // Apply user-configured modality weights before inference
  const weighted = rawFeatures.slice(0, 16).map((v, idx) => {
    let w = 1;
    if (idx <= 3 || idx === 7 || idx === 8 || idx === 12 || idx === 13) w = preferences.weightText;
    if (idx === 4 || idx === 5 || idx === 6) w = preferences.weightNumeric;
    if (idx === 9 || idx === 10 || idx === 11 || idx === 14) w = preferences.weightVisual;
    return Math.max(0, Math.min(1.5, v * w));
  });

  const inputName = runtime.session.inputNames[0] ?? 'input';
  const inputDim = runtime.preset?.inputDim ?? 16;
  const inputData = adaptVectorLength(weighted, inputDim);
  const inputTensor = new ort.Tensor('float32', inputData, [1, inputDim]);

  const start = performance.now();
  const outputs = await runtime.session.run({ [inputName]: inputTensor });
  const latencyMs = Math.max(0.05, performance.now() - start);

  let logits: number[] = [];
  let riskScore = 0.5;
  let classes: DecisionClassSpec[] = [];

  if (runtime.preset) {
    const logitsTensor = outputs['logits'] ?? outputs[runtime.session.outputNames[0]];
    const riskTensor = outputs['risk_score'];
    logits = Array.from(logitsTensor.data as Float32Array);
    riskScore = riskTensor ? Number((riskTensor.data as Float32Array)[0]) : 0.5;
    classes = runtime.preset.classes;
  } else {
    const firstOutName = runtime.session.outputNames.includes('logits')
      ? 'logits'
      : runtime.session.outputNames[0];
    const firstOut = outputs[firstOutName];
    const rawValues = Array.from(firstOut.data as Float32Array | Int32Array | Float64Array, Number);
    const maxClasses = Math.max(2, runtime.customMeta?.classLabels?.length ?? 12);
    logits = rawValues.length > 0 ? rawValues.slice(0, maxClasses) : [0.5, 0.5];
    if (logits.length === 1) {
      const p = 1 / (1 + Math.exp(-logits[0]));
      logits = [Math.log(Math.max(1e-4, 1 - p)), Math.log(Math.max(1e-4, p))];
    }
    classes = getDefaultCustomClasses(logits.length, runtime.customMeta?.classLabels);
    const riskTensor = outputs['risk_score'];
    if (riskTensor) {
      riskScore = Math.max(0, Math.min(1, Number((riskTensor.data as Float32Array)[0])));
    } else {
      const maxLogitProb = Math.max(...softmaxWithTemp(logits, preferences.softmaxTemperature));
      riskScore = Math.max(0, Math.min(1, 1 - maxLogitProb * 0.6));
    }
  }

  const probabilities = softmaxWithTemp(logits, preferences.softmaxTemperature);
  let predictedIndex = 0;
  for (let i = 1; i < probabilities.length; i++) {
    if (probabilities[i] > probabilities[predictedIndex]) {
      predictedIndex = i;
    }
  }

  const predictedClass = classes[predictedIndex] ?? {
    id: 'unknown',
    label: `Classe ${predictedIndex + 1}`,
    color: '#2563EB',
    description: '',
  };

  const confidence = probabilities[predictedIndex] ?? 0;

  const customFeatLabels = runtime.customMeta?.featureLabels;
  const contributions: FeatureContribution[] = runtime.preset
    ? computeAnalyticContributions(runtime.preset, weighted, predictedIndex, preferences.softmaxTemperature)
    : weighted
        .map((val, index) => ({
          index,
          label: customFeatLabels?.[index] ?? FEATURE_LABELS[index] ?? `Feature ${index + 1}`,
          value: val,
          impact: val * (index === predictedIndex ? 0.35 : 0.1) - (index % 3 === 0 ? 0.04 : 0),
        }))
        .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  return {
    timestamp: Date.now(),
    modelId: runtime.preset?.id ?? 'custom',
    modelName:
      runtime.preset?.name ??
      runtime.customMeta?.modelDisplayName ??
      runtime.customMeta?.fileName ??
      'Modello ONNX personalizzato',
    backendUsed: runtime.backend,
    latencyMs,
    inputVector: weighted,
    logits,
    probabilities,
    predictedIndex,
    predictedLabel: predictedClass.label,
    predictedColor: predictedClass.color,
    confidence,
    riskScore,
    aboveThreshold: confidence >= preferences.confidenceThreshold,
    contributions,
    sourceLabel,
    isCustomModel: !runtime.preset,
  };
}

export function downloadOnnxModelBytes(bytes: Uint8Array, filename: string): void {
  const blob = new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
    type: 'application/octet-stream',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename.endsWith('.onnx') ? filename : `${filename}.onnx`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
