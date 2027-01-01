import * as pdfjsLib from 'pdfjs-dist';
import { DocumentKind, ImageVisualMetrics, NumericSeriesPoint, ParsedDocument } from '../types';
import { computeFeatureVector, extractKeywords, extractNumericValues, tokenize } from './featureExtractor';

// Point PDF.js worker strictly to the local bundle served from /pdfjs/
pdfjsLib.GlobalWorkerOptions.workerSrc = '/pdfjs/pdf.worker.min.mjs';

function makeExcerpt(text: string, maxLen = 220): string {
  const cleaned = text.replace(/\s+/g, ' ').trim();
  if (cleaned.length <= maxLen) return cleaned;
  return `${cleaned.slice(0, maxLen).trim()}…`;
}

function detectKind(file: File): DocumentKind | null {
  const name = file.name.toLowerCase();
  const type = file.type.toLowerCase();
  if (type === 'application/pdf' || name.endsWith('.pdf')) return 'pdf';
  if (type.startsWith('image/') || /\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(name)) return 'image';
  if (name.endsWith('.csv') || type === 'text/csv') return 'csv';
  if (name.endsWith('.json') || type === 'application/json') return 'json';
  if (type.startsWith('text/') || /\.(txt|md|log|tsv|xml|ini|yaml|yml)$/i.test(name)) return 'text';
  return null;
}

export function isOnnxFile(file: File): boolean {
  return file.name.toLowerCase().endsWith('.onnx');
}

function parseCsvSeries(text: string): { headers: string[]; series: NumericSeriesPoint[] } {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) return { headers: [], series: [] };

  const sep = lines[0].includes(';') ? ';' : lines[0].includes('\t') ? '\t' : ',';
  const headers = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ''));

  const series: NumericSeriesPoint[] = [];
  for (let i = 1; i < Math.min(lines.length, 40); i++) {
    const cols = lines[i].split(sep).map((c) => c.trim().replace(/^"|"$/g, ''));
    const label = cols[0] || `Riga ${i}`;
    let numVal: number | null = null;
    for (let c = 1; c < cols.length; c++) {
      const normalized = cols[c].replace(',', '.');
      const v = Number.parseFloat(normalized);
      if (Number.isFinite(v)) {
        numVal = v;
        break;
      }
    }
    if (numVal !== null) {
      series.push({ label: label.slice(0, 16), value: numVal });
    }
  }

  return { headers, series };
}

function parseJsonSeries(raw: string): { keys: string[]; series: NumericSeriesPoint[]; flattened: string } {
  try {
    const parsed = JSON.parse(raw);
    const series: NumericSeriesPoint[] = [];
    const keys: string[] = [];

    if (Array.isArray(parsed)) {
      const firstObj = parsed.find((item) => item && typeof item === 'object');
      if (firstObj) keys.push(...Object.keys(firstObj).slice(0, 10));
      parsed.slice(0, 30).forEach((item, idx) => {
        if (typeof item === 'number') {
          series.push({ label: `P${idx + 1}`, value: item });
        } else if (item && typeof item === 'object') {
          const entries = Object.entries(item as Record<string, unknown>);
          const labelEntry = entries.find(([, v]) => typeof v === 'string');
          const numEntry = entries.find(([, v]) => typeof v === 'number');
          if (numEntry) {
            series.push({
              label: String(labelEntry ? labelEntry[1] : `P${idx + 1}`).slice(0, 16),
              value: numEntry[1] as number,
            });
          }
        }
      });
    } else if (parsed && typeof parsed === 'object') {
      const entries = Object.entries(parsed as Record<string, unknown>);
      keys.push(...entries.map(([k]) => k).slice(0, 12));
      for (const [k, v] of entries) {
        if (typeof v === 'number') {
          series.push({ label: k.slice(0, 16), value: v });
        }
      }
    }

    return { keys, series, flattened: JSON.stringify(parsed, null, 2) };
  } catch {
    return { keys: [], series: [], flattened: raw };
  }
}

async function analyzeImageBlob(url: string): Promise<{ metrics: ImageVisualMetrics; thumbnailUrl: string }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const w = img.naturalWidth || img.width || 128;
      const h = img.naturalHeight || img.height || 128;

      const sampleW = 96;
      const sampleH = Math.max(48, Math.round((sampleW * h) / Math.max(1, w)));
      const canvas = document.createElement('canvas');
      canvas.width = sampleW;
      canvas.height = sampleH;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Canvas 2D non disponibile'));
        return;
      }

      ctx.drawImage(img, 0, 0, sampleW, sampleH);
      const { data } = ctx.getImageData(0, 0, sampleW, sampleH);

      const lumBins = new Array<number>(32).fill(0);
      const rHist = new Array<number>(8).fill(0);
      const gHist = new Array<number>(8).fill(0);
      const bHist = new Array<number>(8).fill(0);
      const colorBuckets = new Map<string, number>();

      const pixelCount = sampleW * sampleH;
      const lums = new Float32Array(pixelCount);
      let lumSum = 0;

      for (let i = 0; i < pixelCount; i++) {
        const r = data[i * 4];
        const g = data[i * 4 + 1];
        const b = data[i * 4 + 2];
        const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
        lums[i] = lum;
        lumSum += lum;
        lumBins[Math.min(31, Math.floor(lum * 32))]++;
        rHist[Math.min(7, Math.floor(r / 32))]++;
        gHist[Math.min(7, Math.floor(g / 32))]++;
        bHist[Math.min(7, Math.floor(b / 32))]++;

        // Quantized bucket for dominant color extraction
        const qr = Math.min(240, Math.round(r / 32) * 32);
        const qg = Math.min(240, Math.round(g / 32) * 32);
        const qb = Math.min(240, Math.round(b / 32) * 32);
        const hex = `#${qr.toString(16).padStart(2, '0')}${qg.toString(16).padStart(2, '0')}${qb.toString(16).padStart(2, '0')}`;
        colorBuckets.set(hex, (colorBuckets.get(hex) ?? 0) + 1);
      }

      const brightness = lumSum / pixelCount;
      let varSum = 0;
      for (let i = 0; i < pixelCount; i++) {
        varSum += (lums[i] - brightness) ** 2;
      }
      const contrast = Math.min(1, Math.sqrt(varSum / pixelCount) * 2.2);

      // Horizontal + vertical gradient magnitude for edge density
      let edgeSum = 0;
      for (let y = 0; y < sampleH - 1; y++) {
        for (let x = 0; x < sampleW - 1; x++) {
          const idx = y * sampleW + x;
          const dx = Math.abs(lums[idx] - lums[idx + 1]);
          const dy = Math.abs(lums[idx] - lums[idx + sampleW]);
          edgeSum += dx + dy;
        }
      }
      const edgeDensity = Math.min(1, (edgeSum / Math.max(1, (sampleW - 1) * (sampleH - 1))) * 3.8);

      // Shannon entropy on luminance histogram
      let entropy = 0;
      for (const count of lumBins) {
        if (count === 0) continue;
        const p = count / pixelCount;
        entropy -= p * Math.log2(p);
      }
      entropy = Math.min(1, entropy / Math.log2(32));

      const dominantColors = Array.from(colorBuckets.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
        .map(([hex]) => hex);

      // Thumbnail
      const thumbCanvas = document.createElement('canvas');
      const tw = 240;
      const th = Math.max(120, Math.round((tw * h) / Math.max(1, w)));
      thumbCanvas.width = tw;
      thumbCanvas.height = Math.min(180, th);
      const tCtx = thumbCanvas.getContext('2d');
      let thumbnailUrl = url;
      if (tCtx) {
        tCtx.drawImage(img, 0, 0, thumbCanvas.width, thumbCanvas.height);
        thumbnailUrl = thumbCanvas.toDataURL('image/jpeg', 0.78);
      }

      resolve({
        thumbnailUrl,
        metrics: {
          width: w,
          height: h,
          brightness,
          contrast,
          edgeDensity,
          entropy,
          dominantColors,
          rgbHistogram: {
            r: rHist.map((v) => Number(((v / pixelCount) * 100).toFixed(1))),
            g: gHist.map((v) => Number(((v / pixelCount) * 100).toFixed(1))),
            b: bHist.map((v) => Number(((v / pixelCount) * 100).toFixed(1))),
          },
        },
      });
    };
    img.onerror = () => reject(new Error('Impossibile decodificare l’immagine in locale'));
    img.src = url;
  });
}

async function parsePdfFile(file: File): Promise<{ text: string; pageCount: number }> {
  const arrayBuffer = await file.arrayBuffer();
  const loadingTask = pdfjsLib.getDocument({ data: new Uint8Array(arrayBuffer) });
  const pdf = await loadingTask.promise;
  const maxPages = Math.min(pdf.numPages, 25);
  const chunks: string[] = [];

  for (let i = 1; i <= maxPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const pageText = content.items
      .map((item) => ('str' in item ? item.str : ''))
      .join(' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (pageText) {
      chunks.push(`[Pagina ${i}] ${pageText}`);
    }
  }

  return {
    text: chunks.join('\n\n') || 'Documento PDF acquisito (nessun testo selezionabile rilevato; possibile scansione raster).',
    pageCount: pdf.numPages,
  };
}

export async function parseUploadedFile(file: File): Promise<ParsedDocument> {
  const kind = detectKind(file);
  if (!kind) {
    throw new Error(`Formato non supportato: ${file.name}. Usa PDF, immagini, TXT, CSV, JSON o modelli .onnx.`);
  }

  const id = `doc_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

  if (kind === 'image') {
    const objectUrl = URL.createObjectURL(file);
    try {
      const { metrics, thumbnailUrl } = await analyzeImageBlob(objectUrl);
      const syntheticDesc = `Immagine locale ${file.name}. Risoluzione ${metrics.width}x${metrics.height} pixel. Luminosità ${(metrics.brightness * 100).toFixed(0)}%, contrasto ${(metrics.contrast * 100).toFixed(0)}%, densità dei bordi ${(metrics.edgeDensity * 100).toFixed(0)}%, entropia visiva ${(metrics.entropy * 100).toFixed(0)}%. Colori dominanti: ${metrics.dominantColors.join(', ')}.`;
      const numericValues = [
        metrics.width,
        metrics.height,
        Number((metrics.brightness * 100).toFixed(1)),
        Number((metrics.contrast * 100).toFixed(1)),
        Number((metrics.edgeDensity * 100).toFixed(1)),
        Number((metrics.entropy * 100).toFixed(1)),
      ];
      const numericSeries: NumericSeriesPoint[] = [
        { label: 'Lum %', value: Number((metrics.brightness * 100).toFixed(1)) },
        { label: 'Contr %', value: Number((metrics.contrast * 100).toFixed(1)) },
        { label: 'Bordi %', value: Number((metrics.edgeDensity * 100).toFixed(1)) },
        { label: 'Entrop %', value: Number((metrics.entropy * 100).toFixed(1)) },
      ];
      return {
        id,
        name: file.name,
        kind: 'image',
        sizeBytes: file.size,
        uploadedAt: Date.now(),
        wordCount: tokenize(syntheticDesc).length,
        charCount: syntheticDesc.length,
        lineCount: 1,
        textContent: syntheticDesc,
        excerpt: makeExcerpt(syntheticDesc, 190),
        keywords: ['immagine', 'visivo', 'contrasto', 'luminosita', ...metrics.dominantColors.slice(0, 2)],
        numericValues,
        numericSeries,
        imageMetrics: metrics,
        thumbnailUrl,
        featureVector: computeFeatureVector({
          kind: 'image',
          text: syntheticDesc,
          numericValues,
          numericSeries,
          lineCount: 1,
          imageMetrics: metrics,
        }),
      };
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  }

  if (kind === 'pdf') {
    const { text, pageCount } = await parsePdfFile(file);
    const numericValues = extractNumericValues(text);
    const numericSeries = numericValues.slice(0, 12).map((value, idx) => ({
      label: `Val ${idx + 1}`,
      value,
    }));
    const lineCount = text.split(/\r?\n/).length;
    return {
      id,
      name: file.name,
      kind: 'pdf',
      sizeBytes: file.size,
      uploadedAt: Date.now(),
      pageCount,
      wordCount: tokenize(text).length,
      charCount: text.length,
      lineCount,
      textContent: text,
      excerpt: makeExcerpt(text, 220),
      keywords: extractKeywords(text),
      numericValues,
      numericSeries,
      featureVector: computeFeatureVector({
        kind: 'pdf',
        text,
        numericValues,
        numericSeries,
        pageCount,
        lineCount,
      }),
    };
  }

  // Text, CSV, JSON
  const rawText = await file.text();
  let csvHeaders: string[] | undefined;
  let jsonKeys: string[] | undefined;
  let textContent = rawText;
  let numericSeries: NumericSeriesPoint[] = [];

  if (kind === 'csv') {
    const parsedCsv = parseCsvSeries(rawText);
    csvHeaders = parsedCsv.headers;
    numericSeries = parsedCsv.series;
  } else if (kind === 'json') {
    const parsedJson = parseJsonSeries(rawText);
    jsonKeys = parsedJson.keys;
    numericSeries = parsedJson.series;
    textContent = parsedJson.flattened;
  }

  const numericValues =
    numericSeries.length > 0
      ? numericSeries.map((p) => p.value)
      : extractNumericValues(textContent);

  if (numericSeries.length === 0 && numericValues.length >= 3) {
    numericSeries = numericValues.slice(0, 14).map((value, idx) => ({
      label: `V${idx + 1}`,
      value,
    }));
  }

  const lineCount = textContent.split(/\r?\n/).length;
  return {
    id,
    name: file.name,
    kind,
    sizeBytes: file.size,
    uploadedAt: Date.now(),
    wordCount: tokenize(textContent).length,
    charCount: textContent.length,
    lineCount,
    textContent,
    excerpt: makeExcerpt(textContent, 220),
    keywords: extractKeywords(textContent),
    numericValues,
    numericSeries,
    csvHeaders,
    jsonKeys,
    featureVector: computeFeatureVector({
      kind,
      text: textContent,
      numericValues,
      numericSeries,
      lineCount,
    }),
  };
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
