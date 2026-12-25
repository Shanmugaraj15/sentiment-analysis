import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => {
  // Load env from both cwd and frontend directory to ensure all env vars are discovered
  const envFrontend = loadEnv(mode, __dirname, '');
  const envRoot = loadEnv(mode, path.resolve(__dirname, '..'), '');
  const env = { ...envRoot, ...envFrontend };

  const backendTarget =
    env.VITE_LOCAL_BACKEND_URL ||
    env.VITE_DEV_BACKEND_URL ||
    env.VITE_BACKEND_TARGET ||
    'http://127.0.0.1:8000';

  const proxyErrorHandler = (proxy, target) => {
    proxy.on('error', (err, req, res) => {
      // Avoid printing loud node trace for standard connection waiting
      const isConnRefused = err.code === 'ECONNREFUSED';
      if (isConnRefused) {
        console.warn(`[Vite Proxy] Backend not responding yet at ${target} (${req.url}). Waiting for backend server...`);
      } else {
        console.error(`[Vite Proxy] Error proxying ${req.url} to ${target}: ${err.message}`);
      }

      if (res && !res.headersSent && typeof res.writeHead === 'function') {
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
          success: false,
          message: `FastAPI backend is unreachable at ${target}. Please start the backend with: python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`,
          error: err.code || 'ECONNREFUSED',
          path: req.url
        }));
      }
    });
  };

  return {
    plugins: [react()],
    server: {
      port: 5173,
      host: true,
      proxy: {
        '/api': {
          target: backendTarget,
          changeOrigin: true,
          secure: false,
          timeout: 300000,
          configure: (proxy) => proxyErrorHandler(proxy, backendTarget)
        },
        '/health': {
          target: backendTarget,
          changeOrigin: true,
          secure: false,
          timeout: 10000,
          configure: (proxy) => proxyErrorHandler(proxy, backendTarget)
        },
        '/docs': {
          target: backendTarget,
          changeOrigin: true,
          secure: false,
          configure: (proxy) => proxyErrorHandler(proxy, backendTarget)
        },
        '/openapi.json': {
          target: backendTarget,
          changeOrigin: true,
          secure: false,
          configure: (proxy) => proxyErrorHandler(proxy, backendTarget)
        }
      }
    }
  };
});
