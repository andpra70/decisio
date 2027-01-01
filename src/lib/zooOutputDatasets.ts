/**
 * Output dataset / class label catalog & persistent cache for every official
 * ONNX Model Zoo model. Fetches real label lists (ImageNet-1000, COCO-80/81/91,
 * Cityscapes-19 with RGB colors) via `/api/zoo-labels/:datasetId` (or direct
 * verified GitHub raw URL fallback) and caches them in localStorage.
 */

export type OutputDatasetId =
  | 'imagenet-1000'
  | 'coco-80'
  | 'coco-81'
  | 'coco-91'
  | 'cityscapes-19'
  | 'voc-21'
  | 'voc-20'
  | 'mnist-10'
  | 'ferplus-8'
  | 'age-8'
  | 'ultraface-2'
  | 'rcnn-200'
  | 'roberta-2'
  | 'none';

export type ModelOutputVisualKind =
  | 'classification'
  | 'detection'
  | 'segmentation'
  | 'image_out'
  | 'embedding'
  | 'nlp_qa'
  | 'nlp_class'
  | 'audio';

export interface OutputDatasetSpec {
  id: OutputDatasetId;
  name: string;
  description: string;
  expectedCount: number;
  remoteUrl: string | null; // null = small standard bundled label list
  sourceLabel: string;
  kind: 'classes' | 'segmentation' | 'detection' | 'tags' | 'none';
}

export interface LoadedOutputDataset {
  id: OutputDatasetId;
  name: string;
  labels: string[];
  colors: string[];
  source: 'remote-cached' | 'remote-live' | 'bundled';
  fetchedAt: number;
}

export const OUTPUT_DATASETS: Record<OutputDatasetId, OutputDatasetSpec> = {
  'imagenet-1000': {
    id: 'imagenet-1000',
    name: 'ImageNet-1000 (synset.txt)',
    description: '1000 categorie ufficiali ImageNet ILSVRC2012 usate dai classificatori CNN.',
    expectedCount: 1000,
    remoteUrl: 'https://raw.githubusercontent.com/onnx/models/main/validated/vision/classification/synset.txt',
    sourceLabel: 'onnx/models · synset.txt',
    kind: 'classes',
  },
  'coco-80': {
    id: 'coco-80',
    name: 'COCO-80 (coco.names)',
    description: '80 classi oggetti ufficiali COCO usate da YOLO, SSD e RetinaNet.',
    expectedCount: 80,
    remoteUrl: 'https://raw.githubusercontent.com/onnx/models/main/validated/vision/object_detection_segmentation/yolov4/dependencies/coco.names',
    sourceLabel: 'onnx/models · yolov4/coco.names',
    kind: 'detection',
  },
  'coco-81': {
    id: 'coco-81',
    name: 'COCO-81 (Faster/Mask R-CNN)',
    description: '80 classi oggetti COCO + classe 0 sfondo (__background__).',
    expectedCount: 81,
    remoteUrl: 'https://raw.githubusercontent.com/onnx/models/main/validated/vision/object_detection_segmentation/faster-rcnn/dependencies/coco_classes.txt',
    sourceLabel: 'onnx/models · faster-rcnn/coco_classes.txt',
    kind: 'detection',
  },
  'coco-91': {
    id: 'coco-91',
    name: 'COCO-91 (Paper / SSD-MobileNetV1)',
    description: '91 etichette COCO originali usate dai modelli esportati da TensorFlow Object Detection.',
    expectedCount: 91,
    remoteUrl: 'https://raw.githubusercontent.com/amikelive/coco-labels/master/coco-labels-paper.txt',
    sourceLabel: 'coco-labels-paper.txt',
    kind: 'detection',
  },
  'cityscapes-19': {
    id: 'cityscapes-19',
    name: 'Cityscapes-19 (segmentazione)',
    description: '19 categorie urbane ufficiali con palette RGB per segmentazione stradale (DUC).',
    expectedCount: 19,
    remoteUrl: 'https://raw.githubusercontent.com/onnx/models/main/validated/vision/object_detection_segmentation/duc/dependencies/cityscapes_labels.py',
    sourceLabel: 'onnx/models · duc/cityscapes_labels.py',
    kind: 'segmentation',
  },
  'voc-21': {
    id: 'voc-21',
    name: 'Pascal VOC-21 (segmentazione)',
    description: 'Sfondo + 20 categorie semantiche con colori ufficiali Pascal VOC (FCN-ResNet50).',
    expectedCount: 21,
    remoteUrl: null,
    sourceLabel: 'Specifica Pascal VOC 2012',
    kind: 'segmentation',
  },
  'voc-20': {
    id: 'voc-20',
    name: 'Pascal VOC-20 (rilevamento)',
    description: '20 categorie oggetti standard Pascal VOC (Tiny YOLOv2).',
    expectedCount: 20,
    remoteUrl: null,
    sourceLabel: 'Specifica Pascal VOC',
    kind: 'detection',
  },
  'mnist-10': {
    id: 'mnist-10',
    name: 'MNIST-10 (cifre 0–9)',
    description: 'Le 10 cifre manoscritte classificate da MNIST.',
    expectedCount: 10,
    remoteUrl: null,
    sourceLabel: 'Specifica MNIST',
    kind: 'classes',
  },
  'ferplus-8': {
    id: 'ferplus-8',
    name: 'Emotion FERPlus (8 emozioni)',
    description: '8 espressioni facciali della specifica FER+.',
    expectedCount: 8,
    remoteUrl: null,
    sourceLabel: 'Specifica FERPlus',
    kind: 'classes',
  },
  'age-8': {
    id: 'age-8',
    name: 'Age GoogLeNet (8 fasce d’età)',
    description: '8 intervalli anagrafici stimati dal modello Age GoogLeNet.',
    expectedCount: 8,
    remoteUrl: null,
    sourceLabel: 'Specifica Adience',
    kind: 'classes',
  },
  'ultraface-2': {
    id: 'ultraface-2',
    name: 'UltraFace (sfondo / volto)',
    description: 'Classi di rilevamento volti per UltraFace RFB-320.',
    expectedCount: 2,
    remoteUrl: null,
    sourceLabel: 'Specifica UltraFace',
    kind: 'detection',
  },
  'rcnn-200': {
    id: 'rcnn-200',
    name: 'ILSVRC13-200 (regioni)',
    description: '200 categorie regioni ImageNet Detection (R-CNN ILSVRC13).',
    expectedCount: 200,
    remoteUrl: null,
    sourceLabel: 'Specifica ILSVRC13 Detection',
    kind: 'classes',
  },
  'roberta-2': {
    id: 'roberta-2',
    name: 'RoBERTa Sentiment (2 classi)',
    description: 'Polarità binaria (Negativo / Positivo) del modello sequence classification.',
    expectedCount: 2,
    remoteUrl: null,
    sourceLabel: 'Specifica RoBERTa SST-2',
    kind: 'tags',
  },
  none: {
    id: 'none',
    name: 'Output continuo / generativo',
    description: 'Il modello produce tensori continui (immagine, embedding o logit vocabolario).',
    expectedCount: 0,
    remoteUrl: null,
    sourceLabel: 'Nativo del modello',
    kind: 'none',
  },
};

const PALETTE = [
  '#2563eb', '#dc2626', '#16a34a', '#d97706', '#7c3aed',
  '#0891b2', '#db2777', '#65a30d', '#ea580c', '#4f46e5',
  '#0d9488', '#b91c1c', '#1d4ed8', '#ca8a04', '#9333ea',
  '#0284c7', '#be185d', '#4d7c0f', '#c2410c', '#4338ca',
];

export const VOC_21_CLASSES = [
  'sfondo', 'aereo', 'bicicletta', 'uccello', 'barca', 'bottiglia',
  'autobus', 'auto', 'gatto', 'sedia', 'mucca', 'tavolo', 'cane',
  'cavallo', 'moto', 'persona', 'pianta', 'pecora', 'divano', 'treno', 'tv/monitor',
];

export const VOC_21_COLORS = [
  '#0f172a', '#800000', '#008000', '#808000', '#000080', '#800080',
  '#008080', '#808080', '#400000', '#c00000', '#408000', '#c08000', '#400080',
  '#c00080', '#408080', '#c08080', '#004000', '#804000', '#00c000', '#80c000', '#004080',
];

export const CITYSCAPES_19_FALLBACK: Array<{ name: string; color: string }> = [
  { name: 'road (strada)', color: '#804080' },
  { name: 'sidewalk (marciapiede)', color: '#f423e8' },
  { name: 'building (edificio)', color: '#464646' },
  { name: 'wall (muro)', color: '#66669c' },
  { name: 'fence (recinzione)', color: '#be9999' },
  { name: 'pole (palo)', color: '#999999' },
  { name: 'traffic light (semaforo)', color: '#faaa1e' },
  { name: 'traffic sign (segnale)', color: '#dcdc00' },
  { name: 'vegetation (vegetazione)', color: '#6b8e23' },
  { name: 'terrain (terreno)', color: '#98fb98' },
  { name: 'sky (cielo)', color: '#4682b4' },
  { name: 'person (persona)', color: '#dc143c' },
  { name: 'rider (ciclista/moto)', color: '#ff0000' },
  { name: 'car (auto)', color: '#00008e' },
  { name: 'truck (camion)', color: '#000046' },
  { name: 'bus (autobus)', color: '#003c64' },
  { name: 'train (treno)', color: '#005064' },
  { name: 'motorcycle (moto)', color: '#0000e6' },
  { name: 'bicycle (bicicletta)', color: '#770b20' },
];

export function getModelOutputContract(zooId: string): {
  datasetId: OutputDatasetId;
  visualKind: ModelOutputVisualKind;
} {
  switch (zooId) {
    case 'mobilenet-v2':
    case 'resnet50-v2':
    case 'squeezenet-1.1':
    case 'shufflenet-v2':
    case 'densenet-121':
    case 'efficientnet-lite4':
    case 'vgg-16':
    case 'vgg-19':
    case 'alexnet':
    case 'googlenet':
    case 'inception-v2':
    case 'caffenet':
    case 'zfnet-512':
      return { datasetId: 'imagenet-1000', visualKind: 'classification' };
    case 'mnist':
      return { datasetId: 'mnist-10', visualKind: 'classification' };
    case 'emotion-ferplus':
      return { datasetId: 'ferplus-8', visualKind: 'classification' };
    case 'age-gender-googlenet':
      return { datasetId: 'age-8', visualKind: 'classification' };
    case 'rcnn-ilsvrc13':
      return { datasetId: 'rcnn-200', visualKind: 'classification' };
    case 'tiny-yolov2':
      return { datasetId: 'voc-20', visualKind: 'detection' };
    case 'yolov2':
    case 'yolov3':
    case 'yolov4':
    case 'ssd':
    case 'retinanet':
      return { datasetId: 'coco-80', visualKind: 'detection' };
    case 'faster-rcnn':
    case 'mask-rcnn':
      return { datasetId: 'coco-81', visualKind: 'detection' };
    case 'ssd-mobilenetv1':
      return { datasetId: 'coco-91', visualKind: 'detection' };
    case 'ultraface-rfb-320':
      return { datasetId: 'ultraface-2', visualKind: 'detection' };
    case 'fcn-resnet50':
      return { datasetId: 'voc-21', visualKind: 'segmentation' };
    case 'duc-deeplab':
      return { datasetId: 'cityscapes-19', visualKind: 'segmentation' };
    case 'arcface':
      return { datasetId: 'none', visualKind: 'embedding' };
    case 'super-resolution':
    case 'fast-neural-style-candy':
    case 'fast-neural-style-mosaic':
      return { datasetId: 'none', visualKind: 'image_out' };
    case 'bert-squad':
    case 'bidaf':
      return { datasetId: 'none', visualKind: 'nlp_qa' };
    case 'roberta':
      return { datasetId: 'roberta-2', visualKind: 'nlp_class' };
    case 'gpt-2':
    case 't5':
      return { datasetId: 'none', visualKind: 'nlp_class' };
    case 'wav2vec2':
      return { datasetId: 'none', visualKind: 'audio' };
    default:
      return { datasetId: 'none', visualKind: 'classification' };
  }
}

export function getBundledDataset(datasetId: OutputDatasetId): LoadedOutputDataset {
  const spec = OUTPUT_DATASETS[datasetId];
  switch (datasetId) {
    case 'mnist-10':
      return {
        id: datasetId,
        name: spec.name,
        labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
        colors: PALETTE.slice(0, 10),
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'ferplus-8':
      return {
        id: datasetId,
        name: spec.name,
        labels: ['Neutro', 'Gioia', 'Sorpresa', 'Tristezza', 'Rabbia', 'Disgusto', 'Paura', 'Disprezzo'],
        colors: ['#64748b', '#16a34a', '#eab308', '#2563eb', '#dc2626', '#7c3aed', '#ea580c', '#db2777'],
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'age-8':
      return {
        id: datasetId,
        name: spec.name,
        labels: ['0–2 anni', '4–6 anni', '8–12 anni', '15–20 anni', '25–32 anni', '38–43 anni', '48–53 anni', '60+ anni'],
        colors: PALETTE.slice(0, 8),
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'ultraface-2':
      return {
        id: datasetId,
        name: spec.name,
        labels: ['Sfondo', 'Volto'],
        colors: ['#64748b', '#2563eb'],
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'voc-20':
      return {
        id: datasetId,
        name: spec.name,
        labels: VOC_21_CLASSES.slice(1),
        colors: VOC_21_COLORS.slice(1),
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'voc-21':
      return {
        id: datasetId,
        name: spec.name,
        labels: VOC_21_CLASSES,
        colors: VOC_21_COLORS,
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'cityscapes-19':
      return {
        id: datasetId,
        name: spec.name,
        labels: CITYSCAPES_19_FALLBACK.map((c) => c.name),
        colors: CITYSCAPES_19_FALLBACK.map((c) => c.color),
        source: 'bundled',
        fetchedAt: 0,
      };
    case 'roberta-2':
      return {
        id: datasetId,
        name: spec.name,
        labels: ['Negativo / Critico', 'Positivo / Favorevole'],
        colors: ['#dc2626', '#16a34a'],
        source: 'bundled',
        fetchedAt: 0,
      };
    default:
      return {
        id: datasetId,
        name: spec.name,
        labels: [],
        colors: PALETTE,
        source: 'bundled',
        fetchedAt: 0,
      };
  }
}

export function parseRemoteLabelText(
  datasetId: OutputDatasetId,
  rawText: string,
): { labels: string[]; colors: string[] } {
  if (datasetId === 'cityscapes-19') {
    // Parse Python Label(name, id, trainId, ..., color) tuples with trainId 0..18
    const entries: Array<{ trainId: number; name: string; color: string }> = [];
    const re = /Label\(\s*'([^']+)'\s*,\s*-?\d+\s*,\s*(\d+)\s*,[^()]+\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*\)/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(rawText)) !== null) {
      const tid = Number(m[2]);
      if (tid >= 0 && tid <= 18) {
        const hex = `#${[m[3], m[4], m[5]]
          .map((n) => Math.max(0, Math.min(255, Number(n))).toString(16).padStart(2, '0'))
          .join('')}`;
        if (!entries.some((e) => e.trainId === tid)) {
          entries.push({ trainId: tid, name: m[1], color: hex });
        }
      }
    }
    if (entries.length >= 10) {
      entries.sort((a, b) => a.trainId - b.trainId);
      return {
        labels: entries.map((e) => e.name),
        colors: entries.map((e) => e.color),
      };
    }
    return {
      labels: CITYSCAPES_19_FALLBACK.map((c) => c.name),
      colors: CITYSCAPES_19_FALLBACK.map((c) => c.color),
    };
  }

  const lines = rawText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  if (datasetId === 'imagenet-1000') {
    // Strip leading synset WordNet ID (e.g., "n01440764 tench, Tinca tinca")
    const labels = lines.map((line) => line.replace(/^n\d+\s+/, '').split(',')[0].trim() || line);
    return {
      labels,
      colors: labels.map((_, i) => PALETTE[i % PALETTE.length]),
    };
  }

  return {
    labels: lines,
    colors: lines.map((_, i) => PALETTE[i % PALETTE.length]),
  };
}

const LS_PREFIX = 'decisio_labels_v1_';
const memoryDatasetCache = new Map<OutputDatasetId, LoadedOutputDataset>();

export function getCachedOutputDatasetSync(datasetId: OutputDatasetId): LoadedOutputDataset | null {
  const mem = memoryDatasetCache.get(datasetId);
  if (mem) return mem;
  if (typeof localStorage !== 'undefined') {
    try {
      const raw = localStorage.getItem(`${LS_PREFIX}${datasetId}`);
      if (raw) {
        const parsed = JSON.parse(raw) as LoadedOutputDataset;
        if (parsed && Array.isArray(parsed.labels) && parsed.labels.length > 0) {
          memoryDatasetCache.set(datasetId, parsed);
          return parsed;
        }
      }
    } catch {
      // ignore storage errors
    }
  }
  const spec = OUTPUT_DATASETS[datasetId];
  if (!spec.remoteUrl) {
    return getBundledDataset(datasetId);
  }
  return null;
}

export function listCachedOutputDatasets(): LoadedOutputDataset[] {
  const out: LoadedOutputDataset[] = [];
  for (const id of Object.keys(OUTPUT_DATASETS) as OutputDatasetId[]) {
    if (id === 'none') continue;
    const cached = getCachedOutputDatasetSync(id);
    if (cached && cached.labels.length > 0) {
      out.push(cached);
    }
  }
  return out;
}

export function clearCachedRemoteOutputDatasets(): void {
  for (const id of Object.keys(OUTPUT_DATASETS) as OutputDatasetId[]) {
    const spec = OUTPUT_DATASETS[id];
    if (spec.remoteUrl) {
      memoryDatasetCache.delete(id);
      if (typeof localStorage !== 'undefined') {
        try {
          localStorage.removeItem(`${LS_PREFIX}${id}`);
        } catch {
          // ignore
        }
      }
    }
  }
}

export async function loadOutputDataset(
  datasetId: OutputDatasetId,
  forceRefresh = false,
): Promise<LoadedOutputDataset> {
  const spec = OUTPUT_DATASETS[datasetId];
  if (!spec.remoteUrl) {
    return getBundledDataset(datasetId);
  }

  if (!forceRefresh) {
    const cached = getCachedOutputDatasetSync(datasetId);
    if (cached && cached.labels.length > 0) {
      return cached;
    }
  }

  // Prefer local server allowlisted proxy route
  try {
    const r = await fetch(`/api/zoo-labels/${encodeURIComponent(datasetId)}`);
    if (r.ok) {
      const data = (await r.json()) as {
        labels?: string[];
        colors?: string[];
        name?: string;
      };
      if (Array.isArray(data.labels) && data.labels.length > 0) {
        const loaded: LoadedOutputDataset = {
          id: datasetId,
          name: data.name ?? spec.name,
          labels: data.labels,
          colors:
            Array.isArray(data.colors) && data.colors.length === data.labels.length
              ? data.colors
              : data.labels.map((_, i) => PALETTE[i % PALETTE.length]),
          source: 'remote-cached',
          fetchedAt: Date.now(),
        };
        memoryDatasetCache.set(datasetId, loaded);
        if (typeof localStorage !== 'undefined') {
          try {
            localStorage.setItem(`${LS_PREFIX}${datasetId}`, JSON.stringify(loaded));
          } catch {
            // ignore quota errors
          }
        }
        return loaded;
      }
    }
  } catch {
    // fall through to direct verified GitHub raw URL
  }

  const r2 = await fetch(spec.remoteUrl);
  if (!r2.ok) {
    return getBundledDataset(datasetId);
  }
  const rawText = await r2.text();
  const parsed = parseRemoteLabelText(datasetId, rawText);
  const loaded: LoadedOutputDataset = {
    id: datasetId,
    name: spec.name,
    labels: parsed.labels,
    colors: parsed.colors,
    source: 'remote-live',
    fetchedAt: Date.now(),
  };
  memoryDatasetCache.set(datasetId, loaded);
  if (typeof localStorage !== 'undefined') {
    try {
      localStorage.setItem(`${LS_PREFIX}${datasetId}`, JSON.stringify(loaded));
    } catch {
      // ignore quota errors
    }
  }
  return loaded;
}
