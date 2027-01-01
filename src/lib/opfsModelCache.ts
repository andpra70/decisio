/**
 * Origin Private File System (OPFS) persistent cache for ONNX model binaries.
 * Stores real downloaded Git/Zoo `.onnx` models, presets, trained models, and
 * uploaded `.onnx` files alongside a lightweight `_index.json` metadata catalog.
 * Falls back gracefully to an in-memory Map when OPFS is unavailable.
 */

import { getZooDownloadEntry, getZooDownloadUrl } from './zooDownloadCatalog';

export type ModelCacheOrigin = 'opfs-hit' | 'opfs-saved' | 'memory-hit' | 'memory-saved';
export type CachedModelSource = 'zoo-real' | 'zoo-proxy' | 'preset' | 'trained' | 'uploaded';

export interface CachedModelEntry {
  modelId: string;
  fileKey: string;
  fileName: string;
  displayName: string;
  source: CachedModelSource;
  sizeBytes: number;
  cachedAt: number;
  opset?: string;
  inputShape?: string;
  outputSummary?: string;
  nodeCount?: number;
  zooId?: string;
  storage: 'opfs' | 'memory';
}

export interface OpfsCacheStats {
  supported: boolean;
  fileCount: number;
  realModelCount: number;
  totalBytes: number;
  quotaBytes: number | null;
  usageBytes: number | null;
  keys: string[];
}

export interface CacheFetchResult {
  bytes: Uint8Array;
  origin: ModelCacheOrigin;
  elapsedMs: number;
}

export interface DownloadProgressInfo {
  stage: string;
  percent: number;
  receivedBytes: number;
  totalBytes: number;
  speedMBps?: number;
}

const CACHE_DIR_NAME = 'decisio-onnx-models-v1';
const INDEX_FILE_NAME = '_index.json';
const memoryCache = new Map<string, Uint8Array>();
const memoryIndex = new Map<string, CachedModelEntry>();

function sanitizeKey(modelId: string): string {
  return `${modelId.replace(/[^a-zA-Z0-9._-]+/g, '_')}.onnx`;
}

export function isOpfsSupported(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage) &&
    typeof navigator.storage.getDirectory === 'function'
  );
}

async function getCacheDir(): Promise<FileSystemDirectoryHandle | null> {
  if (!isOpfsSupported()) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(CACHE_DIR_NAME, { create: true });
  } catch {
    return null;
  }
}

async function readIndex(dir: FileSystemDirectoryHandle | null): Promise<Record<string, CachedModelEntry>> {
  const out: Record<string, CachedModelEntry> = {};
  for (const [k, v] of memoryIndex.entries()) {
    out[k] = v;
  }
  if (!dir) return out;
  try {
    const handle = await dir.getFileHandle(INDEX_FILE_NAME, { create: false });
    const file = await handle.getFile();
    const raw = await file.text();
    const parsed = JSON.parse(raw) as Record<string, CachedModelEntry>;
    if (parsed && typeof parsed === 'object') {
      for (const [k, v] of Object.entries(parsed)) {
        out[k] = { ...v, storage: 'opfs' };
      }
    }
  } catch {
    // index doesn't exist yet
  }
  return out;
}

async function writeIndex(
  dir: FileSystemDirectoryHandle | null,
  index: Record<string, CachedModelEntry>,
): Promise<void> {
  memoryIndex.clear();
  for (const [k, v] of Object.entries(index)) {
    memoryIndex.set(k, v);
  }
  if (!dir) return;
  try {
    const handle = await dir.getFileHandle(INDEX_FILE_NAME, { create: true });
    const writable = await handle.createWritable();
    await writable.write(JSON.stringify(index, null, 2));
    await writable.close();
  } catch {
    // ignore metadata persistence error
  }
}

function inferSourceFromModelId(modelId: string): CachedModelSource {
  if (modelId.startsWith('zoo-real:')) return 'zoo-real';
  if (modelId.startsWith('zoo:')) return 'zoo-proxy';
  if (modelId.startsWith('preset:')) return 'preset';
  if (modelId.startsWith('trained:')) return 'trained';
  return 'uploaded';
}

export async function saveModelBytesToCache(
  modelId: string,
  bytes: Uint8Array,
  meta: {
    fileName: string;
    displayName: string;
    source: CachedModelSource;
    opset?: string;
    inputShape?: string;
    outputSummary?: string;
    nodeCount?: number;
    zooId?: string;
  },
  onProgress?: (stage: string, percent: number, detail?: string) => void,
): Promise<{ storage: 'opfs' | 'memory'; entry: CachedModelEntry }> {
  const fileKey = sanitizeKey(modelId);
  const dir = await getCacheDir();

  // Keep memory copy only for smaller models (< 40 MB) to avoid doubling RAM usage
  if (bytes.byteLength <= 40 * 1024 * 1024) {
    memoryCache.set(modelId, bytes);
  }

  let storage: 'opfs' | 'memory' = 'memory';
  if (dir) {
    try {
      onProgress?.(
        'Salvataggio nella cache OPFS…',
        88,
        `${(bytes.byteLength / (1024 * 1024)).toFixed(2)} MB`,
      );
      const handle = await dir.getFileHandle(fileKey, { create: true });
      const writable = await handle.createWritable();
      const slice = bytes.buffer.slice(
        bytes.byteOffset,
        bytes.byteOffset + bytes.byteLength,
      ) as ArrayBuffer;
      await writable.write(slice);
      await writable.close();
      storage = 'opfs';
    } catch {
      memoryCache.set(modelId, bytes);
      storage = 'memory';
    }
  } else {
    memoryCache.set(modelId, bytes);
  }

  const entry: CachedModelEntry = {
    modelId,
    fileKey,
    fileName: meta.fileName,
    displayName: meta.displayName,
    source: meta.source,
    sizeBytes: bytes.byteLength,
    cachedAt: Date.now(),
    opset: meta.opset,
    inputShape: meta.inputShape,
    outputSummary: meta.outputSummary,
    nodeCount: meta.nodeCount,
    zooId: meta.zooId,
    storage,
  };

  const idx = await readIndex(dir);
  idx[modelId] = entry;
  await writeIndex(dir, idx);
  return { storage, entry };
}

export async function readCachedModelBytes(modelId: string): Promise<Uint8Array | null> {
  const fileKey = sanitizeKey(modelId);
  const dir = await getCacheDir();
  if (dir) {
    try {
      const handle = await dir.getFileHandle(fileKey, { create: false });
      const file = await handle.getFile();
      const buf = await file.arrayBuffer();
      if (buf.byteLength > 0) {
        return new Uint8Array(buf);
      }
    } catch {
      // miss
    }
  }
  return memoryCache.get(modelId) ?? null;
}

export async function hasCachedRealZooModel(zooId: string): Promise<boolean> {
  const modelId = `zoo-real:${zooId}`;
  const dir = await getCacheDir();
  if (dir) {
    try {
      const handle = await dir.getFileHandle(sanitizeKey(modelId), { create: false });
      const file = await handle.getFile();
      return file.size > 0;
    } catch {
      // fall through
    }
  }
  return memoryCache.has(modelId);
}

export async function getCachedModelBytes(
  modelId: string,
  buildBytes: () => Uint8Array,
  onProgress?: (stage: string, percent: number, detail?: string) => void,
): Promise<CacheFetchResult> {
  const t0 = performance.now();
  const fileName = sanitizeKey(modelId);

  onProgress?.('Controllo cache OPFS locale…', 12, fileName);

  const dir = await getCacheDir();

  // 1. Try reading from OPFS
  if (dir) {
    try {
      const handle = await dir.getFileHandle(fileName, { create: false });
      onProgress?.('Lettura binario ONNX da OPFS…', 38, fileName);
      const file = await handle.getFile();
      const buffer = await file.arrayBuffer();
      if (buffer.byteLength > 0) {
        const bytes = new Uint8Array(buffer);
        if (bytes.byteLength <= 40 * 1024 * 1024) {
          memoryCache.set(modelId, bytes);
        }
        onProgress?.(
          'Modello recuperato dalla cache OPFS',
          62,
          `${(bytes.byteLength / 1024).toFixed(1)} KB`,
        );
        return {
          bytes,
          origin: 'opfs-hit',
          elapsedMs: Math.max(0.1, performance.now() - t0),
        };
      }
    } catch {
      // Cache miss — continue to build and write to OPFS
    }
  } else {
    const memHit = memoryCache.get(modelId);
    if (memHit) {
      onProgress?.(
        'Modello recuperato dalla cache in memoria',
        62,
        `${(memHit.byteLength / 1024).toFixed(1)} KB`,
      );
      return {
        bytes: memHit,
        origin: 'memory-hit',
        elapsedMs: Math.max(0.1, performance.now() - t0),
      };
    }
  }

  // 2. Cache miss: generate ONNX binary bytes
  onProgress?.('Preparazione grafo ONNX locale…', 35, fileName);
  const bytes = buildBytes();

  // 3. Save with metadata
  const { storage } = await saveModelBytesToCache(
    modelId,
    bytes,
    {
      fileName,
      displayName: modelId,
      source: inferSourceFromModelId(modelId),
    },
    (stage, pct, detail) => onProgress?.(stage, Math.min(66, pct), detail),
  );

  onProgress?.(
    storage === 'opfs' ? 'Modello salvato su OPFS' : 'Modello pronto in memoria locale',
    66,
    `${(bytes.byteLength / 1024).toFixed(1)} KB`,
  );
  return {
    bytes,
    origin: storage === 'opfs' ? 'opfs-saved' : 'memory-saved',
    elapsedMs: Math.max(0.1, performance.now() - t0),
  };
}

/**
 * Downloads a real official `.onnx` model binary via `/api/zoo-download/:zooId`
 * (with streaming progress), falling back to the verified `media.githubusercontent.com`
 * allowlisted URL if running without the Express proxy, and persists it in OPFS.
 */
export async function downloadZooModelToCache(
  zooId: string,
  displayName: string,
  meta: {
    opset?: string;
    inputShape?: string;
    outputSummary?: string;
  },
  onProgress?: (info: DownloadProgressInfo) => void,
  signal?: AbortSignal,
): Promise<{ bytes: Uint8Array; entry: CachedModelEntry; storage: 'opfs' | 'memory' }> {
  const entrySpec = getZooDownloadEntry(zooId);
  if (!entrySpec || !entrySpec.available) {
    throw new Error(entrySpec?.note ?? 'Modello non disponibile per il download su onnx/models.');
  }

  const expectedTotal = entrySpec.sizeBytes;
  onProgress?.({
    stage: `Connessione a onnx/models (${entrySpec.fileName})…`,
    percent: 2,
    receivedBytes: 0,
    totalBytes: expectedTotal,
  });

  // Prefer server proxy route (avoids browser quirks), fall back to direct verified GitHub LFS URL
  let response: Response | null = null;
  try {
    const r = await fetch(`/api/zoo-download/${encodeURIComponent(zooId)}`, { signal });
    if (r.ok && r.body) {
      const ct = r.headers.get('content-type') ?? '';
      if (!ct.includes('text/html')) {
        response = r;
      }
    }
  } catch (err) {
    if ((err as { name?: string })?.name === 'AbortError') throw err;
  }

  if (!response) {
    const directUrl = getZooDownloadUrl(entrySpec);
    const r2 = await fetch(directUrl, { signal });
    if (!r2.ok || !r2.body) {
      throw new Error(`Download non riuscito (HTTP ${r2.status}).`);
    }
    response = r2;
  }

  const contentLengthHeader = response.headers.get('content-length');
  const totalBytes =
    contentLengthHeader && /^\d+$/.test(contentLengthHeader)
      ? Number(contentLengthHeader)
      : expectedTotal;

  const reader = response.body!.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  const startedAt = performance.now();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      const elapsedSec = Math.max(0.05, (performance.now() - startedAt) / 1000);
      const speedMBps = received / (1024 * 1024) / elapsedSec;
      const pct = totalBytes > 0 ? Math.min(84, (received / totalBytes) * 84) : 45;
      onProgress?.({
        stage: `Download ${entrySpec.fileName}…`,
        percent: pct,
        receivedBytes: received,
        totalBytes,
        speedMBps,
      });
    }
  }

  if (received === 0) {
    throw new Error('File scaricato vuoto.');
  }

  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const ch of chunks) {
    bytes.set(ch, offset);
    offset += ch.byteLength;
  }

  onProgress?.({
    stage: 'Verifica e salvataggio in cache OPFS…',
    percent: 88,
    receivedBytes: received,
    totalBytes: received,
  });

  const modelId = `zoo-real:${zooId}`;
  const { storage, entry } = await saveModelBytesToCache(
    modelId,
    bytes,
    {
      fileName: entrySpec.fileName,
      displayName,
      source: 'zoo-real',
      opset: entrySpec.opset,
      inputShape: meta.inputShape,
      outputSummary: meta.outputSummary,
      zooId,
    },
    (stage, pct) =>
      onProgress?.({
        stage,
        percent: pct,
        receivedBytes: received,
        totalBytes: received,
      }),
  );

  onProgress?.({
    stage: storage === 'opfs' ? 'Salvato nella cache OPFS' : 'Salvato in memoria locale',
    percent: 100,
    receivedBytes: received,
    totalBytes: received,
  });

  return { bytes, entry, storage };
}

export async function listCachedModels(): Promise<CachedModelEntry[]> {
  const dir = await getCacheDir();
  const idx = await readIndex(dir);
  const result: CachedModelEntry[] = [];
  const seenFiles = new Set<string>();

  if (dir) {
    try {
      const entriesFn = (dir as unknown as {
        entries?: () => AsyncIterable<[string, FileSystemHandle]>;
      }).entries;
      if (entriesFn) {
        for await (const [name, handle] of entriesFn.call(dir)) {
          if (handle.kind !== 'file' || name === INDEX_FILE_NAME) continue;
          seenFiles.add(name);
          const f = await (handle as FileSystemFileHandle).getFile();
          const matched = Object.values(idx).find((e) => e.fileKey === name);
          if (matched) {
            result.push({ ...matched, sizeBytes: f.size, storage: 'opfs' });
          } else {
            const rawId = name.replace(/\.onnx$/i, '');
            result.push({
              modelId: rawId,
              fileKey: name,
              fileName: name,
              displayName: rawId,
              source: rawId.startsWith('zoo-real_') ? 'zoo-real' : rawId.startsWith('zoo_') ? 'zoo-proxy' : 'preset',
              sizeBytes: f.size,
              cachedAt: f.lastModified || Date.now(),
              storage: 'opfs',
            });
          }
        }
      }
    } catch {
      // fall through to memory
    }
  }

  for (const [k, v] of memoryCache.entries()) {
    const fileKey = sanitizeKey(k);
    if (seenFiles.has(fileKey)) continue;
    const matched = idx[k];
    result.push(
      matched
        ? { ...matched, sizeBytes: v.byteLength, storage: 'memory' }
        : {
            modelId: k,
            fileKey,
            fileName: fileKey,
            displayName: k,
            source: inferSourceFromModelId(k),
            sizeBytes: v.byteLength,
            cachedAt: Date.now(),
            storage: 'memory',
          },
    );
  }

  return result.sort((a, b) => {
    // Sort real downloaded models first, then newest
    if (a.source === 'zoo-real' && b.source !== 'zoo-real') return -1;
    if (b.source === 'zoo-real' && a.source !== 'zoo-real') return 1;
    return b.cachedAt - a.cachedAt;
  });
}

export async function deleteCachedModel(modelId: string): Promise<void> {
  memoryCache.delete(modelId);
  memoryIndex.delete(modelId);
  const fileKey = sanitizeKey(modelId);
  const dir = await getCacheDir();
  if (dir) {
    try {
      await dir.removeEntry(fileKey);
    } catch {
      // ignore if missing
    }
    const idx = await readIndex(dir);
    delete idx[modelId];
    for (const [k, v] of Object.entries(idx)) {
      if (v.fileKey === fileKey || k === fileKey) {
        delete idx[k];
      }
    }
    await writeIndex(dir, idx);
  }
}

export async function getOpfsCacheStats(): Promise<OpfsCacheStats> {
  const entries = await listCachedModels();
  const totalBytes = entries.reduce((sum, e) => sum + e.sizeBytes, 0);
  const realModelCount = entries.filter((e) => e.source === 'zoo-real' || e.source === 'uploaded').length;
  let quotaBytes: number | null = null;
  let usageBytes: number | null = null;
  if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
    try {
      const est = await navigator.storage.estimate();
      quotaBytes = typeof est.quota === 'number' ? est.quota : null;
      usageBytes = typeof est.usage === 'number' ? est.usage : null;
    } catch {
      // ignore estimate failure
    }
  }
  return {
    supported: isOpfsSupported(),
    fileCount: entries.length,
    realModelCount,
    totalBytes,
    quotaBytes,
    usageBytes,
    keys: entries.map((e) => e.fileName),
  };
}

export async function clearOpfsCache(): Promise<void> {
  memoryCache.clear();
  memoryIndex.clear();
  const dir = await getCacheDir();
  if (!dir) return;
  try {
    const entriesFn = (dir as unknown as {
      entries?: () => AsyncIterable<[string, FileSystemHandle]>;
    }).entries;
    if (entriesFn) {
      const names: string[] = [];
      for await (const [name] of entriesFn.call(dir)) {
        names.push(name);
      }
      for (const name of names) {
        await dir.removeEntry(name);
      }
    }
  } catch {
    // ignore cleanup failures
  }
}
