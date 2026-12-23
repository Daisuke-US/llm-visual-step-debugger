import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import { appendFileSync, mkdirSync, existsSync, watchFile, unwatchFile, statSync, createReadStream, cpSync, readdirSync } from 'node:fs'
import { execSync } from 'node:child_process'
import { join, sep, resolve, extname } from 'node:path'
import { perfMonitor, type LocalServer } from './server/perf'

/**
 * Local-server endpoints, in both `npm run dev` (dev server) and `npm start` (vite preview of the production build):
 * POST /__log appends browser log lines to logs/app-YYYY-MM-DD.log; GET /__model-paths.
 */
function logFile(): Plugin {
  const dir = join(process.cwd(), 'logs')
  const setup = (server: LocalServer) => {
    mkdirSync(dir, { recursive: true })
    server.middlewares.use('/__log', (req, res) => {
      if (req.method !== 'POST') { res.statusCode = 405; res.end(); return }
      let body = ''
      req.setEncoding('utf8')
      req.on('data', c => { body += c; if (body.length > 5e6) req.destroy() })
      req.on('end', () => {
        const d = new Date()
        const p = (n: number) => String(n).padStart(2, '0')
        const file = join(dir, `app-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}.log`)
        try { appendFileSync(file, body.endsWith('\n') ? body : body + '\n', 'utf8'); res.statusCode = 204 } catch { res.statusCode = 500 }
        res.end()
      })
    })
    // GET /__model-paths: where public/models is on this PC, so the Settings page can show full file paths
    // (a browser cannot see disk paths; a hosted copy such as GitHub Pages has no such endpoint)
    server.middlewares.use('/__model-paths', (_req, res) => {
      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ modelsDir: join(server.config.publicDir || join(process.cwd(), 'public'), 'models'), sep }))
    })
    server.httpServer?.once('listening', () => {
      server.config.logger.info(`  Log files: ${dir}`)
    })
    // after Vite's own "Local: http://localhost:5173/" lines, say how to stop the app
    const printUrls = server.printUrls.bind(server)
    server.printUrls = () => {
      printUrls()
      server.config.logger.info([
        '',
        '  To stop the app:',
        '    1. Press Ctrl + C in this window (if asked to terminate the batch job (Y/N), press Y).',
        '    2. Close the app\'s browser tab too: the model and its results are kept in the tab\'s memory,',
        '       which is only freed when the tab is closed.',
        '',
      ].join('\n'))
    }
  }
  return {
    name: 'llm-step-debugger-log-file',
    configureServer: setup,
    configurePreviewServer: setup,
  }
}

/**
 * Model files in public/models (npm run download-model, about 817 MB) stay where they are:
 * the build does not copy them into dist/, and `npm start` (vite preview) serves them from public/models.
 * The dev server serves public/ itself.
 */
function localModels(): Plugin {
  let publicDir = ''
  let outDir = ''
  return {
    name: 'llm-step-debugger-local-models',
    config: () => ({ build: { copyPublicDir: false } }),
    configResolved(c) { publicDir = c.publicDir; outDir = resolve(c.root, c.build.outDir) },
    writeBundle() {
      // copy public/ into the build like Vite would, except the models folder
      if (!publicDir || !existsSync(publicDir)) return
      for (const name of readdirSync(publicDir)) {
        if (name === 'models') continue
        cpSync(join(publicDir, name), join(outDir, name), { recursive: true })
      }
    },
    configurePreviewServer(server) {
      const root = join(server.config.publicDir, 'models')
      server.middlewares.use('/models', (req, res, next) => {
        if (req.method !== 'GET' && req.method !== 'HEAD') return next()
        let file: string
        try { file = resolve(root, '.' + decodeURIComponent((req.url ?? '').split('?')[0])) } catch { return next() }
        if (!file.startsWith(root + sep) || !existsSync(file) || !statSync(file).isFile()) return next()
        res.setHeader('content-type', extname(file) === '.json' ? 'application/json' : 'application/octet-stream')
        res.setHeader('content-length', String(statSync(file).size))
        res.setHeader('cache-control', 'no-cache')
        if (req.method === 'HEAD') { res.end(); return }
        createReadStream(file).pipe(res)
      })
    },
  }
}

/** Which code is running: git branch, commit and its date, read when the page loads (re-read after a checkout or pull). */
function buildInfo(): Plugin {
  const id = 'virtual:build-info'
  const git = (args: string) => { try { return execSync(`git ${args}`, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim() } catch { return '' } }
  return {
    name: 'llm-step-debugger-build-info',
    resolveId(x) { return x === id ? '\0' + id : undefined },
    load(x) {
      if (x !== '\0' + id) return undefined
      const info = {
        version: process.env.npm_package_version ?? '',
        branch: git('rev-parse --abbrev-ref HEAD') || process.env.GITHUB_REF_NAME || '',
        commit: git('rev-parse --short HEAD'),
        date: git('log -1 --format=%cd --date=format:%Y-%m-%d_%H:%M').replace('_', ' '),
      }
      return `export default ${JSON.stringify(info)}`
    },
    configureServer(server) {
      // git checkout / pull / commit change .git/HEAD or its log (Vite's own watcher skips .git): reload the page
      const files = ['HEAD', 'logs/HEAD'].map(f => join(process.cwd(), '.git', f)).filter(f => existsSync(f))
      const changed = () => {
        const m = server.moduleGraph.getModuleById('\0' + id)
        if (m) server.moduleGraph.invalidateModule(m)
        server.ws.send({ type: 'full-reload' })
      }
      for (const f of files) watchFile(f, { interval: 1000 }, (a, b) => { if (a.mtimeMs !== b.mtimeMs) changed() })
      server.httpServer?.once('close', () => { for (const f of files) unwatchFile(f) })
    },
  }
}

export default defineConfig({
  // relative asset paths, so the same build works at / and on GitHub Pages (/llm-visual-step-debugger/)
  base: './',
  // the app is one large bundle on purpose (it runs locally); don't warn about it on every npm start
  build: { chunkSizeWarningLimit: 4000 },
  plugins: [react(), logFile(), buildInfo(), perfMonitor(), localModels()],
  // npm start (build + preview) uses the same address as npm run dev, so the browser keeps its saved settings and cache
  server: { port: 5173, open: true },
  preview: { port: 5173, open: true },
})
