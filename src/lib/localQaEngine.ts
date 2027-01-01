import {
  InferenceResult,
  ParsedDocument,
  QueryCitation,
  TrendForecast,
  UserPreferences,
} from '../types';
import {
  aggregateFeatureVectors,
  computeLinearRegression,
  computeQueryRelevance,
  IT_EN_STOPWORDS,
  tokenize,
} from './featureExtractor';
import { LoadedOnnxRuntime, runOnnxInference } from './onnxEngine';

function findBestSnippet(doc: ParsedDocument, query: string): string {
  if (doc.kind === 'image' && doc.imageMetrics) {
    return `Risoluzione ${doc.imageMetrics.width}×${doc.imageMetrics.height} · Luminosità ${(doc.imageMetrics.brightness * 100).toFixed(0)}% · Contrasto ${(doc.imageMetrics.contrast * 100).toFixed(0)}% · Bordi ${(doc.imageMetrics.edgeDensity * 100).toFixed(0)}%`;
  }
  const qTokens = tokenize(query).filter((t) => !IT_EN_STOPWORDS.has(t));
  const sentences = doc.textContent
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 18);

  if (sentences.length === 0) return doc.excerpt;

  let bestScore = -1;
  let bestSentence = sentences[0];
  for (const s of sentences.slice(0, 60)) {
    const sTokens = tokenize(s);
    let score = 0;
    for (const qt of qTokens) {
      if (sTokens.includes(qt)) score += 2;
      else if (qt.length >= 4 && s.toLowerCase().includes(qt)) score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      bestSentence = s;
    }
  }

  return bestSentence.length > 220 ? `${bestSentence.slice(0, 217).trim()}…` : bestSentence;
}

export function pickPrimaryForecast(docs: ParsedDocument[]): { forecast: TrendForecast | null; docName: string } {
  let bestDoc: ParsedDocument | null = null;
  for (const d of docs) {
    if (d.kind === 'image') continue;
    if (d.numericSeries.length >= 3) {
      if (!bestDoc || d.numericSeries.length > bestDoc.numericSeries.length) {
        bestDoc = d;
      }
    }
  }
  if (!bestDoc) return { forecast: null, docName: '' };
  return {
    forecast: computeLinearRegression(bestDoc.numericSeries),
    docName: bestDoc.name,
  };
}

export interface LocalQaAnswer {
  text: string;
  inference: InferenceResult;
  citations: QueryCitation[];
  forecast: TrendForecast | null;
  highlights: Array<{ label: string; value: string }>;
}

export async function answerQuestionLocally(
  query: string,
  docs: ParsedDocument[],
  runtime: LoadedOnnxRuntime,
  preferences: UserPreferences,
): Promise<LocalQaAnswer> {
  const aggVector = aggregateFeatureVectors(docs, query);
  const inference = await runOnnxInference(runtime, aggVector, preferences, 'Domanda utente');

  const ranked = docs
    .map((doc) => ({
      doc,
      relevance: computeQueryRelevance(query, doc),
    }))
    .sort((a, b) => b.relevance - a.relevance);

  const citations: QueryCitation[] = ranked
    .slice(0, preferences.maxCitations)
    .map(({ doc, relevance }) => ({
      docId: doc.id,
      docName: doc.name,
      kind: doc.kind,
      relevance,
      snippet: findBestSnippet(doc, query),
    }));

  const { forecast, docName: forecastDocName } = pickPrimaryForecast(docs);
  const ql = query.toLowerCase();
  const asksForecast = /preved|trend|andament|futur|cresc|proiezi|serie|numer/.test(ql);
  const asksImage = /immagin|foto|visiv|pixel|contrasto|luminos|colore/.test(ql);
  const asksCompare = /confront|priorit|quale|classifica|ordine|peggior|miglior/.test(ql);

  const confPct = (inference.confidence * 100).toFixed(1);
  const riskPct = (inference.riskScore * 100).toFixed(1);
  const topFactors = inference.contributions
    .slice(0, 3)
    .map((c) => `${c.label.toLowerCase()} (${c.impact >= 0 ? '+' : ''}${(c.impact * 100).toFixed(1)}%)`)
    .join(', ');

  const lines: string[] = [];

  if (docs.length === 0) {
    return {
      text: `Nessun file è attualmente caricato nel dataset locale. Il modello ONNX "${inference.modelName}" ha eseguito l’inferenza di riferimento in ${inference.latencyMs.toFixed(2)} ms restituendo "${inference.predictedLabel}" (${confPct}% di confidenza). Trascina uno o più file PDF, immagini o testi per ottenere risposte basate sui tuoi dati.`,
      inference,
      citations: [],
      forecast: null,
      highlights: [
        { label: 'Classe', value: inference.predictedLabel },
        { label: 'Confidenza', value: `${confPct}%` },
        { label: 'Latenza', value: `${inference.latencyMs.toFixed(2)} ms` },
      ],
    };
  }

  lines.push(
    `Valutazione locale (${inference.modelName}): esito "${inference.predictedLabel}" con confidenza ${confPct}% e indice di rischio ${riskPct}% (${inference.aboveThreshold ? 'sopra la soglia impostata' : 'sotto la soglia — verifica manuale consigliata'}).`,
  );

  if (asksCompare && ranked.length >= 2) {
    const ordered = [...docs]
      .sort((a, b) => (b.lastInference?.riskScore ?? 0) - (a.lastInference?.riskScore ?? 0))
      .slice(0, 4)
      .map(
        (d, idx) =>
          `${idx + 1}. ${d.name} (${d.lastInference?.predictedLabel ?? 'n/d'}, rischio ${((d.lastInference?.riskScore ?? 0) * 100).toFixed(0)}%)`,
      )
      .join(' · ');
    lines.push(`Ordine per livello di attenzione: ${ordered}.`);
  }

  if (asksImage) {
    const imgs = docs.filter((d) => d.kind === 'image' && d.imageMetrics);
    if (imgs.length > 0) {
      const imgSummary = imgs
        .map(
          (im) =>
            `${im.name}: ${im.imageMetrics!.width}×${im.imageMetrics!.height}px, luminosità ${(im.imageMetrics!.brightness * 100).toFixed(0)}%, contrasto ${(im.imageMetrics!.contrast * 100).toFixed(0)}%, densità bordi ${(im.imageMetrics!.edgeDensity * 100).toFixed(0)}%`,
        )
        .join('; ');
      lines.push(`Analisi visiva locale: ${imgSummary}.`);
    } else {
      lines.push('Non ci sono immagini caricate nel dataset attuale per un’analisi visiva.');
    }
  }

  if (forecast && (asksForecast || preferences.answerStyle === 'detailed')) {
    const direction = forecast.slope > 0.05 ? 'in crescita' : forecast.slope < -0.05 ? 'in calo' : 'sostanzialmente stabile';
    const nextVal = forecast.projected[forecast.projected.length - 1]?.value;
    lines.push(
      `Proiezione lineare su "${forecastDocName}": serie ${direction} (pendenza ${forecast.slope >= 0 ? '+' : ''}${forecast.slope.toFixed(2)} per periodo, R² ${(forecast.rSquared * 100).toFixed(0)}%), valore stimato a +3 periodi: ${nextVal}.`,
    );
  }

  if (preferences.answerStyle !== 'concise' && citations[0]) {
    lines.push(`Evidenza principale rilevata in "${citations[0].docName}": "${citations[0].snippet}"`);
  }

  if (preferences.answerStyle === 'detailed') {
    lines.push(`Fattori più influenti nel modello ONNX: ${topFactors}.`);
    lines.push(`Esecuzione completata in ${inference.latencyMs.toFixed(2)} ms via ${inference.backendUsed}, senza chiamate esterne.`);
  }

  const highlights: Array<{ label: string; value: string }> = [
    { label: 'Esito ONNX', value: inference.predictedLabel },
    { label: 'Confidenza', value: `${confPct}%` },
    { label: 'Rischio', value: `${riskPct}%` },
    { label: 'Latenza', value: `${inference.latencyMs.toFixed(2)} ms` },
  ];

  return {
    text: lines.join('\n\n'),
    inference,
    citations,
    forecast,
    highlights,
  };
}
