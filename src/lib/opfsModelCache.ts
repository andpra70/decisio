/**
 * Origin Private File System (OPFS) cache for local ONNX model binaries.
 * Falls back gracefully to an in-memory Map when OPFS is unavailable
 * (e.g., older browsers or restricted sandboxed iframes).
 */

export type ModelCacheOrigin = 'opfs-hit' | 'opfs-saved' | 'memory-hit' | 'memory-saved';

export interface OpfsCacheStats {
  supported: boolean;
  fileCount: number;
  totalBytes: number;
  keys: string[];
}

export interface CacheFetchResult {
  bytes: Uint8Array;
  origin: ModelCacheOrigin;
  elapsedMs: number;
}

const CACHE_DIR_NAME = 'decisio-onnx-models-v1';
const memoryCache = new Map<string, Uint8Array>();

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
        memoryCache.set(modelId, bytes);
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
    // Fallback: check memory cache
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
  memoryCache.set(modelId, bytes);

  // 3. Persist in OPFS
  if (dir) {
    try {
      onProgress?.(
        'Salvataggio binario nella cache OPFS…',
        54,
        `${(bytes.byteLength / 1024).toFixed(1)} KB`,
      );
      const handle = await dir.getFileHandle(fileName, { create: true });
      const writable = await handle.createWritable();
      const slice = bytes.buffer.slice(
        bytes.byteOffset,
        bytes.byteOffset + bytes.byteLength,
      ) as ArrayBuffer;
      await writable.write(slice);
      await writable.close();
      onProgress?.(
        'Modello salvato su OPFS',
        66,
        `${(bytes.byteLength / 1024).toFixed(1)} KB`,
      );
      return {
        bytes,
        origin: 'opfs-saved',
        elapsedMs: Math.max(0.1, performance.now() - t0),
      };
    } catch {
      // If OPFS write fails (e.g. quota or sandbox restriction), keep memory cache
    }
  }

  onProgress?.(
    'Modello pronto in memoria locale',
    66,
    `${(bytes.byteLength / 1024).toFixed(1)} KB`,
  );
  return {
    bytes,
    origin: 'memory-saved',
    elapsedMs: Math.max(0.1, performance.now() - t0),
  };
}

export async function getOpfsCacheStats(): Promise<OpfsCacheStats> {
  const dir = await getCacheDir();
  if (!dir) {
    let totalBytes = 0;
    const keys: string[] = [];
    for (const [k, v] of memoryCache.entries()) {
      keys.push(k);
      totalBytes += v.byteLength;
    }
    return {
      supported: false,
      fileCount: keys.length,
      totalBytes,
      keys,
    };
  }

  let totalBytes = 0;
  const keys: string[] = [];
  try {
    const entriesFn = (dir as unknown as {
      entries?: () => AsyncIterable<[string, FileSystemHandle]>;
    }).entries;
    if (entriesFn) {
      for await (const [name, handle] of entriesFn.call(dir)) {
        if (handle.kind === 'file') {
          const f = await (handle as FileSystemFileHandle).getFile();
          keys.push(name);
          totalBytes += f.size;
        }
      }
    }
  } catch {
    // Fallback gracefully
  }

  return {
    supported: true,
    fileCount: keys.length,
    totalBytes,
    keys,
  };
}

export async function clearOpfsCache(): Promise<void> {
  memoryCache.clear();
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
