// Downloads model files into public/models/<model>/ so the app can load them from your PC.
//   npm run download-model                 GPT-2 small (about 548 MB) → public/models/gpt2/
//   npm run download-model -- smollm2      SmolLM2-135M-Instruct (about 269 MB) → public/models/smollm2-135m-instruct/
//   npm run download-model -- all          both
// Every file comes from a pinned version on Hugging Face and must match the SHA-256 in src/engine/modelManifest.json.
// Files that are already there are checked too. Add --replace to download a file again when it does not match.
// Progress and errors are also written to logs/download-model.log.
import { appendFileSync, mkdirSync, readFileSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { checkFile, downloadVerified, modelUrl } from './model-files.mjs'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
// each model's folder under public/models has the same name as its id
const MODELS = JSON.parse(readFileSync(join(root, 'src/engine/modelManifest.json'), 'utf8'))
// smollm2-135m (the base model) was replaced by its Instruct version; the old name still works
const ALIASES = { smollm2: 'smollm2-135m-instruct', smollm: 'smollm2-135m-instruct', 'smollm2-135m': 'smollm2-135m-instruct', 'smollm2-instruct': 'smollm2-135m-instruct', 'gpt-2': 'gpt2' }

const logDir = join(root, 'logs')
mkdirSync(logDir, { recursive: true })
const logFile = join(logDir, 'download-model.log')

function log(level, msg, data) {
  const line = `${new Date().toISOString()} ${level.padEnd(5)} [download-model] ${msg}${data ? ' ' + JSON.stringify(data) : ''}`
  appendFileSync(logFile, line + '\n')
  if (level === 'ERROR') console.error(line)
  else console.log(line)
}

async function downloadFile(id, file) {
  const model = MODELS[id], expected = model.files[file]
  const url = modelUrl(model, file)
  const dir = join(root, 'public', 'models', id)
  const out = join(dir, file)
  mkdirSync(dir, { recursive: true })
  const found = await checkFile(out, expected)
  if (found.state === 'ok') {
    log('INFO', 'Already downloaded, SHA-256 matches the published file', { file: out, bytes: found.bytes })
    return
  }
  if (found.state === 'different' && !replace) {
    throw Object.assign(new Error(`${out} is not the published file; it may be damaged, replaced or your own. ` +
      `To replace it, run: npm run download-model -- ${id} --replace`), { keep: true })
  }
  log('INFO', 'Downloading', { url })
  const t0 = Date.now()
  const show = expected.bytes > 50e6
  let last = 0, lastLogged = 0
  try {
    const { bytes } = await downloadVerified(url, out, expected, (got, total) => {
      const now = Date.now()
      if (show && now - last > 500) { last = now; process.stdout.write(`\r${(got / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB`) }
      if (got - lastLogged > 100 * 1048576) { lastLogged = got; appendFileSync(logFile, `${new Date().toISOString()} DEBUG [download-model] ${(got / 1048576).toFixed(0)} MB received\n`) }
    })
    if (show) process.stdout.write('\n')
    log('INFO', 'Saved, SHA-256 matches the published file', { file: out, bytes, seconds: Math.round((Date.now() - t0) / 1000) })
  } catch (e) { throw Object.assign(e, { url, out }) }
}

const args = process.argv.slice(2)
const replace = args.includes('--replace')
const arg = (args.find(a => !a.startsWith('--')) || 'gpt2').toLowerCase()
const ids = arg === 'all' ? Object.keys(MODELS) : [ALIASES[arg] ?? arg]
for (const id of ids) {
  if (!MODELS[id]) {
    log('ERROR', `Unknown model "${arg}". Use one of: ${Object.keys(MODELS).join(', ')}, all`)
    process.exit(1)
  }
}
log('INFO', 'Start', { node: process.version, platform: process.platform, models: ids })
for (const id of ids) {
  for (const file of Object.keys(MODELS[id].files)) {
    try {
      await downloadFile(id, file)
    } catch (e) {
      log('ERROR', e.keep ? 'File check failed' : 'Download failed', { error: String(e), cause: e?.cause ? String(e.cause) : undefined })
      if (e.url) console.error('\nYou can also download the file in a browser and save it as:\n  ' + e.out + '\nfrom:\n  ' + e.url + '?download=true')
      process.exit(1)
    }
  }
}
