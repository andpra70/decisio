export type DocumentKind = 'pdf' | 'image' | 'text' | 'csv' | 'json';

export type ModelPresetId = 'risk-compliance' | 'demand-forecast' | 'doc-priority' | 'vision-arcade' | 'vision-robot' | 'custom';

export type AccentTheme = 'cobalt' | 'teal' | 'slate' | 'amber';
export type DensityMode = 'compact' | 'standard' | 'comfortable';
export type ChartViewMode = 'realtime' | 'distribution' | 'features' | 'trend';
export type DistributionChartType = 'bar' | 'radar' | 'doughnut';
export type AnswerStyle = 'concise' | 'balanced' | 'detailed';
export type ExecutionBackend = 'wasm' | 'auto';
export type NavSection =
  | 'overview'
  | 'models'
  | 'inspector'
  | 'player'
  | 'train'
  | 'cache'
  | 'documents'
  | 'vision'
  | 'custom-vision'
  | 'graph-builder'
  | 'charts'
  | 'preferences';

export type ModelInputModality = 'image' | 'text' | 'tabular' | 'audio';
export type ModelOutputKind = 'classification' | 'detection' | 'manipulation' | 'qa_nlp' | 'asr_audio';

export interface TrainedVisionModel {
  id: string;
  name: string;
  baseModelId: string;
  baseModelName: string;
  labels: string[];
  createdAt: number;
  accuracy: number;
  finalLoss: number;
  sampleCount: number;
  onnxBytes: Uint8Array;
  inputDim: number;
  hiddenDim: number;
  modality?: ModelInputModality;
  outputKind?: ModelOutputKind;
}

export interface ImageVisualMetrics {
  width: number;
  height: number;
  brightness: number; // 0..1
  contrast: number; // 0..1
  edgeDensity: number; // 0..1
  entropy: number; // 0..1
  dominantColors: string[];
  rgbHistogram: {
    r: number[];
    g: number[];
    b: number[];
  };
}

export interface NumericSeriesPoint {
  label: string;
  value: number;
}

export interface ParsedDocument {
  id: string;
  name: string;
  kind: DocumentKind;
  sizeBytes: number;
  uploadedAt: number;
  isSample?: boolean;
  pageCount?: number;
  wordCount: number;
  charCount: number;
  lineCount: number;
  textContent: string;
  excerpt: string;
  keywords: string[];
  numericValues: number[];
  numericSeries: NumericSeriesPoint[];
  imageMetrics?: ImageVisualMetrics;
  thumbnailUrl?: string;
  csvHeaders?: string[];
  jsonKeys?: string[];
  featureVector: number[]; // 16-dim normalized 0..1
  lastInference?: InferenceResult;
  parseError?: string;
}

export interface DecisionClassSpec {
  id: string;
  label: string;
  color: string;
  description: string;
}

export interface OnnxModelPreset {
  id: Exclude<ModelPresetId, 'custom'>;
  name: string;
  shortName: string;
  description: string;
  classes: DecisionClassSpec[];
  inputDim: number;
  hiddenDim: number;
  w1: number[]; // [16 * 12] row-major
  b1: number[]; // [12]
  w2: number[]; // [12 * 4] row-major
  b2: number[]; // [4]
  wr: number[]; // [12 * 1] row-major
  br: number[]; // [1]
  featureLabels: string[];
}

export interface FeatureContribution {
  index: number;
  label: string;
  value: number; // 0..1 input feature
  impact: number; // signed impact on predicted class probability
}

export interface InferenceResult {
  timestamp: number;
  modelId: ModelPresetId;
  modelName: string;
  backendUsed: string;
  latencyMs: number;
  inputVector: number[];
  logits: number[];
  probabilities: number[];
  predictedIndex: number;
  predictedLabel: string;
  predictedColor: string;
  confidence: number; // 0..1
  riskScore: number; // 0..1
  aboveThreshold: boolean;
  contributions: FeatureContribution[];
  sourceLabel?: string;
  isCustomModel?: boolean;
}

export interface LiveMetricPoint {
  id: string;
  timestamp: number;
  label: string;
  confidence: number; // 0..100
  riskScore: number; // 0..100
  latencyMs: number;
  coherence: number; // 0..100
  source: 'inference' | 'query' | 'monitor' | 'upload';
}

export interface QueryCitation {
  docId: string;
  docName: string;
  kind: DocumentKind;
  relevance: number; // 0..1
  snippet: string;
}

export interface TrendForecast {
  slope: number;
  intercept: number;
  rSquared: number;
  historical: NumericSeriesPoint[];
  projected: NumericSeriesPoint[];
  unitLabel: string;
}

export interface QaMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  timestamp: number;
  inference?: InferenceResult;
  citations?: QueryCitation[];
  forecast?: TrendForecast | null;
  highlights?: Array<{ label: string; value: string }>;
}

export interface UserPreferences {
  theme: 'light' | 'dark';
  accent: AccentTheme;
  density: DensityMode;
  activeModelId: ModelPresetId;
  executionBackend: ExecutionBackend;
  confidenceThreshold: number; // 0.30..0.95
  softmaxTemperature: number; // 0.30..2.00
  weightText: number; // 0.2..2.0
  weightNumeric: number; // 0.2..2.0
  weightVisual: number; // 0.2..2.0
  defaultChartView: ChartViewMode;
  distributionChartType: DistributionChartType;
  liveMonitorEnabled: boolean;
  liveIntervalMs: number; // 1000 | 2000 | 5000 | 0
  showChartGrid: boolean;
  showChartLegend: boolean;
  smoothAnimations: boolean;
  answerStyle: AnswerStyle;
  maxCitations: number; // 1..6
  persistHistory: boolean;
  autoAnalyzeOnUpload: boolean;
}

export const DEFAULT_PREFERENCES: UserPreferences = {
  theme: 'light',
  accent: 'cobalt',
  density: 'standard',
  activeModelId: 'risk-compliance',
  executionBackend: 'wasm',
  confidenceThreshold: 0.62,
  softmaxTemperature: 0.9,
  weightText: 1.0,
  weightNumeric: 1.15,
  weightVisual: 0.95,
  defaultChartView: 'realtime',
  distributionChartType: 'bar',
  liveMonitorEnabled: true,
  liveIntervalMs: 2500,
  showChartGrid: true,
  showChartLegend: true,
  smoothAnimations: true,
  answerStyle: 'balanced',
  maxCitations: 3,
  persistHistory: true,
  autoAnalyzeOnUpload: true,
};

export const FEATURE_LABELS: string[] = [
  'Densità lessicale',
  'Termini positivi',
  'Indicatori di rischio',
  'Urgenza operativa',
  'Densità numerica',
  'Tendenza serie',
  'Volatilità dati',
  'Struttura documento',
  'Volume informativo',
  'Luminosità visiva',
  'Contrasto immagine',
  'Densità bordi',
  'Presenza PDF',
  'Presenza testo/CSV',
  'Presenza immagini',
  'Rilevanza domanda',
];

export interface CustomModelMeta {
  fileName: string;
  sizeBytes: number;
  inputNames: string[];
  outputNames: string[];
  inputShape: number[];
  loadedAt: number;
  modelDisplayName?: string;
  classLabels?: string[];
  featureLabels?: string[];
}
