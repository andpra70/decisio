import { ParsedDocument } from '../types';
import { computeFeatureVector, extractKeywords, extractNumericValues, tokenize } from './featureExtractor';

function createSampleChartThumbnail(): string {
  const svg = `
  <svg xmlns="http://www.w3.org/2000/svg" width="320" height="200" viewBox="0 0 320 200">
    <rect width="320" height="200" fill="#F1F5F9"/>
    <g stroke="#CBD5E1" stroke-width="1">
      <line x1="32" y1="40" x2="296" y2="40"/>
      <line x1="32" y1="80" x2="296" y2="80"/>
      <line x1="32" y1="120" x2="296" y2="120"/>
      <line x1="32" y1="160" x2="296" y2="160"/>
    </g>
    <rect x="48" y="108" width="28" height="52" rx="3" fill="#2563EB"/>
    <rect x="92" y="92" width="28" height="68" rx="3" fill="#2563EB"/>
    <rect x="136" y="78" width="28" height="82" rx="3" fill="#0F766E"/>
    <rect x="180" y="64" width="28" height="96" rx="3" fill="#0F766E"/>
    <rect x="224" y="48" width="28" height="112" rx="3" fill="#1D4ED8"/>
    <polyline fill="none" stroke="#D97706" stroke-width="2.5" points="62,100 106,86 150,72 194,58 238,44 278,36"/>
    <text x="32" y="24" font-family="sans-serif" font-size="11" font-weight="600" fill="#334155">Ispezione pannello termico — Campione</text>
    <text x="32" y="182" font-family="sans-serif" font-size="9" fill="#64748B">Lotto A · Lotto B · Lotto C · Lotto D · Lotto E</text>
  </svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

export function createSampleDocuments(): ParsedDocument[] {
  const csvText = `Mese;Domanda_Unita;Scarti_Percento
Gen;420;2.1
Feb;438;2.0
Mar;465;1.8
Apr;490;1.7
Mag;515;1.5
Giu;548;1.4
Lug;572;1.6
Ago;594;1.3`;

  const csvSeries = [
    { label: 'Gen', value: 420 },
    { label: 'Feb', value: 438 },
    { label: 'Mar', value: 465 },
    { label: 'Apr', value: 490 },
    { label: 'Mag', value: 515 },
    { label: 'Giu', value: 548 },
    { label: 'Lug', value: 572 },
    { label: 'Ago', value: 594 },
  ];

  const memoText = `Nota di revisione operativa — Esempio locale.
La verifica trimestrale mostra una crescita regolare delle consegne e una riduzione degli scarti fino all'1,3%.
Tuttavia si segnala un possibile ritardo sulla fornitura secondaria di componenti elettronici con scadenza prevista entro 14 giorni: si raccomanda una revisione prioritaria del contratto e il monitoraggio delle scorte critiche.
I parametri di sicurezza e conformità ISO risultano verificati e approvati per gli impianti principali.`;

  const memoNums = extractNumericValues(memoText);

  const imgText =
    'Immagine campione di ispezione visiva pannello termico (320×200 px). Luminosità 84%, contrasto 42%, densità dei bordi 31%, entropia visiva 58%. Contrasto netto tra barre dei lotti e soglia di riferimento.';

  const docs: ParsedDocument[] = [
    {
      id: 'sample_csv_domanda',
      name: 'serie_domanda_2026.csv',
      kind: 'csv',
      sizeBytes: csvText.length,
      uploadedAt: Date.now() - 1000 * 60 * 12,
      isSample: true,
      wordCount: tokenize(csvText).length,
      charCount: csvText.length,
      lineCount: csvText.split('\n').length,
      textContent: csvText,
      excerpt: 'Serie mensile da gennaio ad agosto: domanda da 420 a 594 unità con scarti in riduzione dal 2,1% all’1,3%.',
      keywords: ['domanda', 'unita', 'scarti', 'mensile', 'crescita'],
      numericValues: csvSeries.map((p) => p.value),
      numericSeries: csvSeries,
      csvHeaders: ['Mese', 'Domanda_Unita', 'Scarti_Percento'],
      featureVector: computeFeatureVector({
        kind: 'csv',
        text: csvText,
        numericValues: csvSeries.map((p) => p.value),
        numericSeries: csvSeries,
        lineCount: csvText.split('\n').length,
      }),
    },
    {
      id: 'sample_txt_audit',
      name: 'nota_conformita_fornitori.txt',
      kind: 'text',
      sizeBytes: memoText.length,
      uploadedAt: Date.now() - 1000 * 60 * 8,
      isSample: true,
      wordCount: tokenize(memoText).length,
      charCount: memoText.length,
      lineCount: memoText.split('\n').length,
      textContent: memoText,
      excerpt: 'Verifica trimestrale positiva e conforme, con segnalazione di possibile ritardo su fornitura secondaria entro 14 giorni.',
      keywords: extractKeywords(memoText, 6),
      numericValues: memoNums,
      numericSeries: memoNums.slice(0, 6).map((value, idx) => ({ label: `V${idx + 1}`, value })),
      featureVector: computeFeatureVector({
        kind: 'text',
        text: memoText,
        numericValues: memoNums,
        numericSeries: [],
        lineCount: memoText.split('\n').length,
      }),
    },
    {
      id: 'sample_img_pannello',
      name: 'ispezione_lotti_campione.svg',
      kind: 'image',
      sizeBytes: 980,
      uploadedAt: Date.now() - 1000 * 60 * 4,
      isSample: true,
      wordCount: tokenize(imgText).length,
      charCount: imgText.length,
      lineCount: 1,
      textContent: imgText,
      excerpt: 'Grafico di controllo lotti A–E con progressione lineare e indicazione soglia termica.',
      keywords: ['immagine', 'lotti', 'termico', 'contrasto', 'controllo'],
      numericValues: [320, 200, 84, 42, 31, 58],
      numericSeries: [
        { label: 'Lum %', value: 84 },
        { label: 'Contr %', value: 42 },
        { label: 'Bordi %', value: 31 },
        { label: 'Entrop %', value: 58 },
      ],
      thumbnailUrl: createSampleChartThumbnail(),
      imageMetrics: {
        width: 320,
        height: 200,
        brightness: 0.84,
        contrast: 0.42,
        edgeDensity: 0.31,
        entropy: 0.58,
        dominantColors: ['#F1F5F9', '#2563EB', '#0F766E', '#D97706'],
        rgbHistogram: {
          r: [12, 8, 10, 14, 10, 8, 14, 24],
          g: [8, 10, 14, 18, 12, 10, 12, 16],
          b: [6, 8, 12, 10, 14, 12, 16, 22],
        },
      },
      featureVector: computeFeatureVector({
        kind: 'image',
        text: imgText,
        numericValues: [84, 42, 31, 58],
        numericSeries: [],
        lineCount: 1,
        imageMetrics: {
          width: 320,
          height: 200,
          brightness: 0.84,
          contrast: 0.42,
          edgeDensity: 0.31,
          entropy: 0.58,
          dominantColors: ['#F1F5F9', '#2563EB', '#0F766E', '#D97706'],
          rgbHistogram: { r: [], g: [], b: [] },
        },
      }),
    },
  ];

  return docs;
}
