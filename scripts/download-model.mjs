// Downloads model files into public/models/<model>/ so the app can load them from your PC.
//   npm run download-model                 GPT-2 small (about 548 MB) → public/models/gpt2/
//   npm run download-model -- smollm2      SmolLM2-135M-Instruct (about 269 MB) → public/models/smollm2-135m-instruct/
//   npm run download-model -- all          both
// Progress and errors are also written to logs/download-model.log.
import { appendFileSync, createWriteStream, existsSync, mkdirSync, openSync, readSync, closeSync, renameSync, statSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const MODELS = {
  gpt2: { repo: 'openai-community/gpt2', dir: 'gpt2', files: ['model.safetensors'], minBytes: 500e6 },
  'smollm2-135m-instruct': { repo: 'HuggingFaceTB/SmolLM2-135M-Instruct', dir: 'smollm2-135m-instruct', files: ['config.json', 'tokenizer.json', 'model.safetensors'], minBytes: 250e6 },
}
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

/** Checks that the file starts like a .safetensors file (8-byte header length + JSON). */
function looksValid(file) {
  const fd = openSync(file, 'r')
  try {
    const b = Buffer.alloc(9)
    readSync(fd, b, 0, 9, 0)
    const len = Number(b.readBigUInt64LE(0))
    return len > 0 && len < 10_000_000 && b[8] === 0x7b // '{'
  } finally { closeSync(fd) }
}

async function downloadFile(model, file) {
  const url = `https://huggingface.co/${model.repo}/resolve/main/${file}`
  const dir = join(root, 'public', 'models', model.dir)
  const out = join(dir, file)
  const weights = file.endsWith('.safetensors')
  mkdirSync(dir, { recursive: true })
  if (existsSync(out) && (!weights || (statSync(out).size > model.minBytes && looksValid(out)))) {
    log('INFO', 'Already downloaded, nothing to do', { file: out, bytes: statSync(out).size })
    return
  }
  log('INFO', 'Downloading', { url })
  const t0 = Date.now()
  const res = await fetch(url)
  if (!res.ok) throw Object.assign(new Error(`HTTP ${res.status} ${res.statusText}`), { url, out })
  const total = Number(res.headers.get('content-length') || 0)
  log('INFO', 'Connected', { bytes: total })
  let got = 0, last = 0, lastLogged = 0
  const body = Readable.fromWeb(res.body)
  body.on('data', c => {
    got += c.length
    const now = Date.now()
    if (weights && now - last > 500) { last = now; process.stdout.write(`\r${(got / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB`) }
    if (got - lastLogged > 100 * 1048576) { lastLogged = got; appendFileSync(logFile, `${new Date().toISOString()} DEBUG [download-model] ${(got / 1048576).toFixed(0)} MB received\n`) }
  })
  try {
    await pipeline(body, createWriteStream(out + '.part'))
  } catch (e) { throw Object.assign(e, { url, out }) }
  if (weights) process.stdout.write('\n')
  const size = statSync(out + '.part').size
  if (total && size !== total) throw Object.assign(new Error(`Incomplete download: ${size} of ${total} bytes`), { url, out })
  if (weights && !looksValid(out + '.part')) throw Object.assign(new Error('Downloaded file is not a valid .safetensors file'), { url, out })
  renameSync(out + '.part', out)
  log('INFO', 'Saved', { file: out, bytes: size, seconds: Math.round((Date.now() - t0) / 1000) })
}

const arg = (process.argv[2] || 'gpt2').toLowerCase()
const ids = arg === 'all' ? Object.keys(MODELS) : [ALIASES[arg] ?? arg]
for (const id of ids) {
  if (!MODELS[id]) {
    log('ERROR', `Unknown model "${arg}". Use one of: ${Object.keys(MODELS).join(', ')}, all`)
    process.exit(1)
  }
}
log('INFO', 'Start', { node: process.version, platform: process.platform, models: ids })
for (const id of ids) {
  for (const file of MODELS[id].files) {
    try {
      await downloadFile(MODELS[id], file)
    } catch (e) {
      log('ERROR', 'Download failed', { error: String(e), cause: e?.cause ? String(e.cause) : undefined })
      if (e.url) console.error('\nYou can also download the file in a browser and save it as:\n  ' + e.out + '\nfrom:\n  ' + e.url + '?download=true')
      process.exit(1)
    }
  }
}
