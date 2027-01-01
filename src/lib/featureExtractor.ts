import { DocumentKind, ImageVisualMetrics, NumericSeriesPoint, ParsedDocument, TrendForecast } from '../types';

const POSITIVE_TERMS = new Set([
  'approvato', 'approvazione', 'conforme', 'conformita', 'crescita', 'miglioramento',
  'aumento', 'positivo', 'stabile', 'solidita', 'solido', 'ottimo', 'ottimale',
  'efficienza', 'risparmio', 'utile', 'ricavi', 'successo', 'obiettivo', 'raggiunto',
  'riduzione', 'sicuro', 'sicurezza', 'certificato', 'verificato', 'normale', 'regolare',
  'approved', 'compliant', 'growth', 'increase', 'positive', 'stable', 'profit', 'revenue',
  'success', 'target', 'safe', 'verified', 'optimal', 'efficiency', 'gain', 'strong',
]);

const RISK_TERMS = new Set([
  'rischio', 'critico', 'critica', 'anomalia', 'anomalie', 'errore', 'errori',
  'guasto', 'ritardo', 'ritardi', 'penale', 'non', 'deficit', 'perdita', 'perdite',
  'calo', 'crollo', 'attenzione', 'verifica', 'revisione', 'problema', 'problemi',
  'vulnerabilita', 'esposizione', 'blocco', 'scostamento', 'incidente', 'allerta',
  'sanzione', 'violazione', 'insufficiente', 'degrado', 'inadempienza', 'instabile',
  'risk', 'critical', 'anomaly', 'error', 'failure', 'delay', 'loss', 'decline',
  'warning', 'alert', 'issue', 'breach', 'violation', 'defect', 'unstable', 'audit',
]);

const URGENCY_TERMS = new Set([
  'urgente', 'immediato', 'immediata', 'scadenza', 'entro', 'oggi', 'subito',
  'priorita', 'prioritario', 'escalation', 'tempestivo', 'critico', 'bloccante',
  'inderogabile', 'tassativo', 'emergenza', 'urgent', 'immediate', 'deadline',
  'asap', 'priority', 'emergency', 'overdue', 'critical', 'action', 'required',
]);

export const IT_EN_STOPWORDS = new Set([
  'il', 'lo', 'la', 'i', 'gli', 'le', 'un', 'uno', 'una', 'di', 'a', 'da', 'in',
  'con', 'su', 'per', 'tra', 'fra', 'e', 'ed', 'o', 'od', 'che', 'chi', 'cui',
  'non', 'piu', 'meno', 'ma', 'se', 'come', 'quando', 'dove', 'perche', 'quale',
  'quali', 'del', 'dello', 'della', 'dei', 'degli', 'delle', 'al', 'allo', 'alla',
  'ai', 'agli', 'alle', 'dal', 'dallo', 'dalla', 'dai', 'dagli', 'dalle', 'nel',
  'nello', 'nella', 'nei', 'negli', 'nelle', 'sul', 'sullo', 'sulla', 'sui', 'sugli',
  'sulle', 'sono', 'essere', 'stato', 'stata', 'stati', 'state', 'ha', 'hanno',
  'aveva', 'questo', 'questa', 'questi', 'queste', 'quello', 'quella', 'sono',
  'anche', 'solo', 'molto', 'tutti', 'tutte', 'ogni', 'altro', 'altra', 'altri',
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her',
  'was', 'one', 'our', 'out', 'with', 'that', 'this', 'from', 'have', 'been',
  'quale', 'qual', 'cosa', 'fare', 'file', 'dati', 'dato', 'documento', 'documenti',
]);

export function normalizeTextToken(raw: string): string {
  return raw
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]/g, '');
}

export function tokenize(text: string): string[] {
  return text
    .split(/[\s,.;:!?()[\]{}"'\/\\|<>+=*~`]+/)
    .map(normalizeTextToken)
    .filter((t) => t.length >= 2);
}

export function extractKeywords(text: string, limit = 8): string[] {
  const counts = new Map<string, number>();
  for (const token of tokenize(text)) {
    if (token.length < 4 || IT_EN_STOPWORDS.has(token) || /^\d+$/.test(token)) continue;
    counts.set(token, (counts.get(token) ?? 0) + 1);
  }
  return Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([word]) => word);
}

export function extractNumericValues(text: string): number[] {
  const matches = text.match(/-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?/g) ?? [];
  const nums: number[] = [];
  for (const m of matches) {
    // Skip obvious years unless few numbers exist
    let cleaned = m;
    if (cleaned.includes('.') && cleaned.includes(',')) {
      cleaned = cleaned.replace(/\./g, '').replace(',', '.');
    } else if (cleaned.includes(',') && /,\d{1,2}$/.test(cleaned)) {
      cleaned = cleaned.replace(',', '.');
    } else {
      cleaned = cleaned.replace(/,/g, '');
    }
    const val = Number.parseFloat(cleaned);
    if (Number.isFinite(val) && Math.abs(val) < 1e9) {
      if (val >= 1990 && val <= 2035 && Number.isInteger(val)) continue;
      nums.push(val);
    }
  }
  return nums.slice(0, 120);
}

export function computeLinearRegression(points: NumericSeriesPoint[]): TrendForecast | null {
  if (points.length < 3) return null;
  const n = points.length;
  let sumX = 0;
  let sumY = 0;
  let sumXY = 0;
  let sumXX = 0;

  for (let i = 0; i < n; i++) {
    const y = points[i].value;
    sumX += i;
    sumY += y;
    sumXY += i * y;
    sumXX += i * i;
  }

  const denom = n * sumXX - sumX * sumX;
  const slope = denom !== 0 ? (n * sumXY - sumX * sumY) / denom : 0;
  const intercept = (sumY - slope * sumX) / n;

  const meanY = sumY / n;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const y = points[i].value;
    const pred = slope * i + intercept;
    ssTot += (y - meanY) ** 2;
    ssRes += (y - pred) ** 2;
  }
  const rSquared = ssTot > 0 ? Math.max(0, Math.min(1, 1 - ssRes / ssTot)) : 0;

  const projected: NumericSeriesPoint[] = [];
  for (let k = 1; k <= 3; k++) {
    const idx = n - 1 + k;
    projected.push({
      label: `Prev. +${k}`,
      value: Number((slope * idx + intercept).toFixed(2)),
    });
  }

  return {
    slope,
    intercept,
    rSquared,
    historical: points,
    projected,
    unitLabel: 'valore',
  };
}

function clamp01(val: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(val) ? val : 0));
}

export function computeFeatureVector(params: {
  kind: DocumentKind;
  text: string;
  numericValues: number[];
  numericSeries: NumericSeriesPoint[];
  pageCount?: number;
  lineCount: number;
  imageMetrics?: ImageVisualMetrics;
  queryRelevance?: number;
}): number[] {
  const tokens = tokenize(params.text);
  const wordCount = Math.max(1, tokens.length);
  const uniqueCount = new Set(tokens).size;

  const lexicalDensity = params.text.trim().length > 0 ? clamp01(uniqueCount / Math.min(wordCount, 260)) : 0.25;

  let posHits = 0;
  let riskHits = 0;
  let urgHits = 0;
  for (const t of tokens) {
    if (POSITIVE_TERMS.has(t)) posHits++;
    if (RISK_TERMS.has(t)) riskHits++;
    if (URGENCY_TERMS.has(t)) urgHits++;
  }

  const normScale = Math.sqrt(Math.max(12, wordCount));
  const positiveRatio = clamp01(posHits / (normScale * 0.45));
  const riskRatio = clamp01(riskHits / (normScale * 0.42));
  const urgencyRatio = clamp01(urgHits / (normScale * 0.3));

  const numDensity = clamp01(params.numericValues.length / Math.max(10, wordCount * 0.35));

  // Trend & volatility from numeric series or values
  const vals =
    params.numericSeries.length >= 2
      ? params.numericSeries.map((p) => p.value)
      : params.numericValues;

  let trendScore = 0.5;
  let volatilityScore = 0.2;
  if (vals.length >= 2) {
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length);
    const cv = Math.abs(mean) > 1e-6 ? std / Math.abs(mean) : 0;
    volatilityScore = clamp01(cv * 1.15);

    const pts = vals.map((value, i) => ({ label: String(i), value }));
    const reg = computeLinearRegression(pts);
    if (reg) {
      const normalizedSlope = Math.abs(mean) > 1e-6 ? reg.slope / Math.abs(mean) : reg.slope * 0.1;
      trendScore = clamp01(0.5 + normalizedSlope * 2.5);
    } else {
      const diff = vals[vals.length - 1] - vals[0];
      const base = Math.max(1, Math.abs(vals[0]));
      trendScore = clamp01(0.5 + (diff / base) * 0.8);
    }
  }

  const structuralComplexity = clamp01(
    (params.lineCount / 80) * 0.5 +
      ((params.pageCount ?? 1) / 8) * 0.25 +
      (params.kind === 'csv' || params.kind === 'json' ? 0.35 : 0.1),
  );

  const volumeScore = clamp01(Math.log10(Math.max(1, params.text.length + (params.imageMetrics ? 1200 : 0))) / 4.2);

  const brightness = params.imageMetrics ? clamp01(params.imageMetrics.brightness) : 0.5;
  const contrast = params.imageMetrics ? clamp01(params.imageMetrics.contrast) : 0.3;
  const edges = params.imageMetrics ? clamp01(params.imageMetrics.edgeDensity) : 0.25;

  const isPdf = params.kind === 'pdf' ? 1 : 0;
  const isText = params.kind === 'text' || params.kind === 'csv' || params.kind === 'json' ? 1 : 0;
  const isImage = params.kind === 'image' ? 1 : 0;

  return [
    lexicalDensity,
    positiveRatio,
    riskRatio,
    urgencyRatio,
    numDensity,
    trendScore,
    volatilityScore,
    structuralComplexity,
    volumeScore,
    brightness,
    contrast,
    edges,
    isPdf,
    isText,
    isImage,
    clamp01(params.queryRelevance ?? 0.35),
  ];
}

export function computeQueryRelevance(query: string, doc: ParsedDocument): number {
  const qTokens = tokenize(query).filter((t) => !IT_EN_STOPWORDS.has(t));
  if (qTokens.length === 0) return 0.5;

  const docText = `${doc.name} ${doc.textContent} ${doc.keywords.join(' ')}`;
  const docTokenSet = new Set(tokenize(docText));
  const docNorm = normalizeTextToken(docText);

  let matches = 0;
  for (const qt of qTokens) {
    if (docTokenSet.has(qt)) {
      matches += 1;
    } else if (qt.length >= 4 && docNorm.includes(qt)) {
      matches += 0.6;
    }
  }

  // Modality intent boost
  const ql = query.toLowerCase();
  if ((ql.includes('immagin') || ql.includes('foto') || ql.includes('visiv') || ql.includes('colore')) && doc.kind === 'image') {
    matches += 1.2;
  }
  if ((ql.includes('pdf') || ql.includes('pagina') || ql.includes('report')) && doc.kind === 'pdf') {
    matches += 0.9;
  }
  if ((ql.includes('csv') || ql.includes('trend') || ql.includes('serie') || ql.includes('preved') || ql.includes('numeri')) && doc.numericSeries.length >= 3) {
    matches += 1.1;
  }

  return clamp01(matches / Math.max(1.5, qTokens.length));
}

export function aggregateFeatureVectors(docs: ParsedDocument[], query = ''): number[] {
  if (docs.length === 0) {
    return new Array<number>(16).fill(0.25);
  }
  const agg = new Array<number>(16).fill(0);
  const relevances = docs.map((d) => (query.trim() ? computeQueryRelevance(query, d) : 1));
  const weights = relevances.map((r) => (query.trim() ? 0.35 + r * 1.4 : 1));
  const totalW = weights.reduce((a, b) => a + b, 0) || 1;

  for (let i = 0; i < docs.length; i++) {
    const vec = docs[i].featureVector;
    const w = weights[i] / totalW;
    for (let f = 0; f < 15; f++) {
      agg[f] += (vec[f] ?? 0) * w;
    }
  }
  agg[15] = query.trim()
    ? clamp01(relevances.reduce((a, b) => Math.max(a, b), 0))
    : 0.4;

  // Ensure modality flags reflect presence across dataset
  agg[12] = docs.some((d) => d.kind === 'pdf') ? Math.max(agg[12], 0.45) : 0;
  agg[13] = docs.some((d) => d.kind === 'text' || d.kind === 'csv' || d.kind === 'json') ? Math.max(agg[13], 0.55) : 0;
  agg[14] = docs.some((d) => d.kind === 'image') ? Math.max(agg[14], 0.45) : 0;

  return agg;
}
