import dotenv from 'dotenv';
import express from 'express';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Read .env ONLY for Node proxy settings without mutating process.env so Python enforces strict
// precedence: explicit OS env > saved SQLite app_settings > .env > code defaults (FIX 5).
let dotEnvVars: Record<string, string> = {};
try {
  const envFilePath = path.join(__dirname, '.env');
  if (fs.existsSync(envFilePath)) {
    dotEnvVars = dotenv.parse(fs.readFileSync(envFilePath, 'utf8'));
  }
} catch {
  dotEnvVars = {};
}
const readEnvSetting = (key: string): string | undefined => process.env[key] ?? dotEnvVars[key];

// Bind to 0.0.0.0 by default so container preview proxies can reach port 3000 (override with HOST env var if needed)
const HOST = readEnvSetting('HOST') || '0.0.0.0';
const PORT = Number(readEnvSetting('RELAY_PORT') || readEnvSetting('DEFAULT_APP_PORT') || 3000);
const PY_HOST = readEnvSetting('RELAY_BACKEND_HOST') || '127.0.0.1';
const PREFERRED_PY_PORT = Number(readEnvSetting('RELAY_BACKEND_PORT') || 8000);
const PROXY_TIMEOUT_MS = Math.max(30_000, Number(readEnvSetting('RELAY_PROXY_TIMEOUT_MS') || 600_000));
const IS_PROD = process.env.NODE_ENV === 'production';

// Only allow loopback Python backend targets
if (PY_HOST !== '127.0.0.1' && PY_HOST !== 'localhost') {
  console.error(`[server] Refusing non-loopback RELAY_BACKEND_HOST=${PY_HOST}`);
  process.exit(1);
}

let activePyPort = PREFERRED_PY_PORT;
let pyChild: ChildProcess | null = null;
let pyExitedEarly: { code: number | null; signal: NodeJS.Signals | null } | null = null;
let pyStderrTail = '';
let shuttingDown = false;

type ProbeResult = 'relay' | 'occupied' | 'free';

function isAllowedMutationOrigin(
  originHeader: string | undefined,
  hostHeader: string | undefined,
  forwardedHostHeader?: string | undefined,
): boolean {
  if (!originHeader) return true;
  try {
    const parsed = new URL(originHeader);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
    const h = parsed.hostname.toLowerCase();
    if (h === '127.0.0.1' || h === 'localhost' || h === '::1') return true;
    const originHost = parsed.host.toLowerCase();
    if (hostHeader && originHost === hostHeader.trim().toLowerCase()) return true;
    if (forwardedHostHeader) {
      const firstFwd = forwardedHostHeader.split(',')[0].trim().toLowerCase();
      if (firstFwd && originHost === firstFwd) return true;
    }
  } catch {
    return false;
  }
  return false;
}

function probeBackend(port: number): Promise<ProbeResult> {
  return new Promise((resolve) => {
    const req = http.get(
      { host: PY_HOST, port, path: '/api/health', timeout: 1200 },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          if (res.statusCode === 200) {
            try {
              const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
              if (parsed && parsed.service === 'relay-backend') {
                resolve('relay');
                return;
              }
            } catch {
              // Not Relay JSON
            }
          }
          resolve('occupied');
        });
      },
    );
    req.on('error', (err: NodeJS.ErrnoException) => {
      resolve(err.code === 'ECONNREFUSED' ? 'free' : 'occupied');
    });
    req.on('timeout', () => {
      req.destroy();
      resolve('occupied');
    });
  });
}

function resolvePythonExecutable(): string {
  const configured = readEnvSetting('RELAY_PYTHON_BIN');
  if (configured) return configured;
  const winVenv = path.join(__dirname, '.venv', 'Scripts', 'python.exe');
  if (fs.existsSync(winVenv)) return winVenv;
  const nixVenv = path.join(__dirname, '.venv', 'bin', 'python');
  if (fs.existsSync(nixVenv)) return nixVenv;
  return process.platform === 'win32' ? 'python' : 'python3';
}

async function ensurePythonBackend(): Promise<void> {
  const hasPortEnv = Boolean(readEnvSetting('RELAY_BACKEND_PORT'));
  const candidates = hasPortEnv
    ? [PREFERRED_PY_PORT]
    : [PREFERRED_PY_PORT, 8001, 8002, 8003, 8765, 8766];

  let chosenFreePort: number | null = null;
  for (const port of candidates) {
    const state = await probeBackend(port);
    if (state === 'relay') {
      activePyPort = port;
      console.log(`[server] Connected to existing Relay Python backend at http://${PY_HOST}:${activePyPort}`);
      return;
    }
    if (state === 'free' && chosenFreePort === null) {
      chosenFreePort = port;
    } else if (state === 'occupied') {
      console.log(`[server] Port ${port} is occupied by a non-Relay service; trying next loopback port...`);
    }
  }

  if (chosenFreePort === null) {
    throw new Error(
      `No free loopback port available for Relay Python backend (checked: ${candidates.join(', ')}). ` +
        'Set RELAY_BACKEND_PORT to a free local port and retry.',
    );
  }

  activePyPort = chosenFreePort;
  const pyBin = resolvePythonExecutable();
  pyExitedEarly = null;
  pyStderrTail = '';
  console.log(`[server] Starting Relay Python backend (${pyBin} -m relay.api) on http://${PY_HOST}:${activePyPort}...`);

  pyChild = spawn(pyBin, ['-m', 'relay.api'], {
    cwd: __dirname,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      PYTHONUNBUFFERED: '1',
      RELAY_BACKEND_HOST: PY_HOST,
      RELAY_BACKEND_PORT: String(activePyPort),
    },
  });

  pyChild.stdout?.on('data', (chunk: Buffer) => {
    process.stdout.write(chunk);
  });
  pyChild.stderr?.on('data', (chunk: Buffer) => {
    const text = chunk.toString('utf8');
    pyStderrTail = (pyStderrTail + text).slice(-1200);
    process.stderr.write(chunk);
  });
  pyChild.on('error', (err: Error) => {
    pyExitedEarly = { code: -1, signal: null };
    pyStderrTail = `${pyStderrTail}\nFailed to spawn '${pyBin}': ${err.message}`.slice(-1200);
  });
  pyChild.on('exit', (code, signal) => {
    if (!shuttingDown) {
      pyExitedEarly = { code, signal };
      console.error(`[server] Relay Python backend exited (code=${code}, signal=${signal})`);
    }
    pyChild = null;
  });

  for (let i = 0; i < 60; i += 1) {
    const exitInfo = pyExitedEarly as { code: number | null; signal: NodeJS.Signals | null } | null;
    if (exitInfo) {
      throw new Error(
        `Relay Python backend exited before becoming healthy (code=${exitInfo.code}, signal=${exitInfo.signal}). ` +
          `Verify Python executable '${pyBin}' and dependencies in relay/requirements.txt.` +
          (pyStderrTail.trim() ? `\nLast backend output:\n${pyStderrTail.trim()}` : ''),
      );
    }
    if ((await probeBackend(activePyPort)) === 'relay') {
      return;
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(
    `Timed out waiting for Relay Python backend on http://${PY_HOST}:${activePyPort} after 15 seconds. ` +
      'Run the backend directly (`python -m relay.api`) to inspect startup errors.',
  );
}

function cleanup(): void {
  shuttingDown = true;
  if (pyChild && !pyChild.killed) {
    pyChild.kill('SIGTERM');
    setTimeout(() => {
      if (pyChild && !pyChild.killed) {
        pyChild.kill('SIGKILL');
      }
    }, 1500).unref();
  }
}

process.on('SIGINT', () => {
  cleanup();
  process.exit(0);
});
process.on('SIGTERM', () => {
  cleanup();
  process.exit(0);
});
process.on('exit', cleanup);

async function main(): Promise<void> {
  await ensurePythonBackend();

  const app = express();
  app.disable('x-powered-by');

  // Baseline security headers for all responses
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    next();
  });

  // Protect raw sample dataset files (containing trainee PII) from public HTTP exposure
  // while keeping all 34 original attachment files intact on disk for backend sample-pack import.
  app.use('/assets/aistudio', (_req, res) => {
    res.status(403).json({
      ok: false,
      error: 'Direct HTTP access to raw dataset files is disabled. Use the authenticated backend sample import workflow.',
    });
  });

  // Lightweight transparent proxy from /api/* -> Python authoritative backend (zero duplicated rules)
  app.use('/api', (req, res) => {
    const fwdHostHeader = typeof req.headers['x-forwarded-host'] === 'string' ? req.headers['x-forwarded-host'] : undefined;
    const isMutation = req.method === 'POST' || req.method === 'PATCH' || req.method === 'PUT' || req.method === 'DELETE';
    if (isMutation && !isAllowedMutationOrigin(req.headers.origin, req.headers.host, fwdHostHeader)) {
      res.status(403).json({ ok: false, error: 'Blocked cross-origin state-changing API request.' });
      return;
    }

    const targetPath = req.originalUrl;
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    const maxBytes = 32 * 1024 * 1024; // 32 MB allowing base64 overhead over 15 MB limit
    let aborted = false;

    req.on('data', (chunk: Buffer) => {
      totalBytes += chunk.length;
      if (totalBytes > maxBytes) {
        aborted = true;
        if (!res.headersSent) {
          res.status(413).json({ ok: false, error: 'Payload exceeds 32 MB proxy limit.' });
        }
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => {
      if (aborted) return;
      const bodyBuf = Buffer.concat(chunks);
      const headers: Record<string, string | number> = {
        'content-type': req.headers['content-type'] || 'application/json',
        'content-length': bodyBuf.length,
      };
      if (typeof req.headers['idempotency-key'] === 'string') {
        headers['idempotency-key'] = req.headers['idempotency-key'];
      }
      if (typeof req.headers['x-requested-with'] === 'string') {
        headers['x-requested-with'] = req.headers['x-requested-with'];
      }
      if (typeof req.headers.origin === 'string') {
        headers.origin = req.headers.origin;
      }
      const effectiveFwdHost = fwdHostHeader || (typeof req.headers.host === 'string' ? req.headers.host : '');
      if (effectiveFwdHost) {
        headers['x-forwarded-host'] = effectiveFwdHost;
      }

      const proxyReq = http.request(
        {
          host: PY_HOST,
          port: activePyPort,
          path: targetPath,
          method: req.method,
          headers,
          timeout: PROXY_TIMEOUT_MS,
        },
        (proxyRes) => {
          const status = proxyRes.statusCode || 502;
          const ctype = proxyRes.headers['content-type'] || 'application/json; charset=utf-8';
          res.status(status);
          res.setHeader('Content-Type', ctype);
          res.setHeader('X-Content-Type-Options', 'nosniff');
          proxyRes.pipe(res);
        },
      );

      proxyReq.on('timeout', () => {
        proxyReq.destroy();
        if (!res.headersSent) {
          res.status(504).json({
            ok: false,
            error: `Relay backend request timed out after ${Math.round(PROXY_TIMEOUT_MS / 1000)}s. For long local LLM/OCR runs, use ?async=1 to poll the job endpoint.`,
          });
        }
      });

      proxyReq.on('error', (err: Error) => {
        if (!res.headersSent) {
          res.status(503).json({
            ok: false,
            error: `Relay Python backend is unavailable on ${PY_HOST}:${activePyPort}.`,
            detail: err.message,
          });
        }
      });

      if (bodyBuf.length > 0 && req.method !== 'GET' && req.method !== 'HEAD') {
        proxyReq.write(bodyBuf);
      }
      proxyReq.end();
    });
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`[server] Relay web workbench listening on http://${HOST}:${PORT} (proxy timeout ${Math.round(PROXY_TIMEOUT_MS / 1000)}s)`);
  });
}

main().catch((err) => {
  console.error('[server] Fatal startup error:', err instanceof Error ? err.message : err);
  cleanup();
  process.exit(1);
});
