import express from 'express';
import fs from 'fs';
import path from 'path';
import { Readable } from 'stream';
import { createServer as createViteServer } from 'vite';
import {
  getZooDownloadEntry,
  getZooDownloadUrl,
  ZOO_DOWNLOAD_CATALOG,
} from './src/lib/zooDownloadCatalog.ts';

const PORT = Number(process.env.PORT ?? 3000);
const isProduction = process.env.NODE_ENV === 'production';

async function startServer() {
  const app = express();
  app.disable('x-powered-by');

  // List verified downloadable ONNX Model Zoo entries
  app.get('/api/zoo-models', (_req, res) => {
    res.json({
      models: Object.values(ZOO_DOWNLOAD_CATALOG),
    });
  });

  // Stream an allowlisted official ONNX binary from GitHub LFS directly to the client
  app.get('/api/zoo-download/:modelId', async (req, res) => {
    const modelId = String(req.params.modelId ?? '').trim();
    const entry = getZooDownloadEntry(modelId);
    if (!entry) {
      res.status(404).json({ error: 'Modello non presente nella allowlist ufficiale ONNX Model Zoo.' });
      return;
    }
    if (!entry.available || !entry.relativePath) {
      res.status(404).json({ error: entry.note ?? 'Binario non disponibile su onnx/models.' });
      return;
    }

    const upstreamUrl = getZooDownloadUrl(entry);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 180_000);

    req.on('close', () => {
      if (!res.writableEnded) {
        controller.abort();
      }
    });

    try {
      const upstream = await fetch(upstreamUrl, {
        method: 'GET',
        headers: {
          'User-Agent': 'Decisio-Local-ONNX-App/1.0',
        },
        signal: controller.signal,
      });

      if (!upstream.ok || !upstream.body) {
        clearTimeout(timeout);
        res.status(502).json({
          error: `Errore download da GitHub (${upstream.status}).`,
        });
        return;
      }

      const contentLength = upstream.headers.get('content-length');
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('Cache-Control', 'no-store');
      res.setHeader('X-Model-Id', entry.modelId);
      res.setHeader('X-Model-Filename', entry.fileName.replace(/[\r\n"]/g, '_'));
      if (contentLength && /^\d+$/.test(contentLength)) {
        res.setHeader('Content-Length', contentLength);
      } else if (entry.sizeBytes > 0) {
        res.setHeader('Content-Length', String(entry.sizeBytes));
      }

      const nodeStream = Readable.fromWeb(upstream.body as Parameters<typeof Readable.fromWeb>[0]);
      nodeStream.on('error', () => {
        clearTimeout(timeout);
        if (!res.headersSent) {
          res.status(502).json({ error: 'Stream interrotto durante il download.' });
        } else {
          res.destroy();
        }
      });
      nodeStream.on('end', () => clearTimeout(timeout));
      nodeStream.pipe(res);
    } catch (err) {
      clearTimeout(timeout);
      if ((err as { name?: string })?.name === 'AbortError') {
        if (!res.headersSent) {
          res.status(499).json({ error: 'Download annullato.' });
        }
        return;
      }
      if (!res.headersSent) {
        res.status(502).json({
          error: 'Impossibile contattare media.githubusercontent.com.',
        });
      }
    }
  });

  if (!isProduction) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build dist non trovata.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Decisio server running at http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
