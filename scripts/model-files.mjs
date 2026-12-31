// Downloads and checks model files against src/engine/modelManifest.json (used by download-model.mjs, tested by tests/safety.ts).
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream, existsSync, renameSync, rmSync, statSync } from 'node:fs'
import { Readable, Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'

export const modelUrl = (model, file) => `https://huggingface.co/${model.repo}/resolve/${model.revision}/${file}`

/** Compare a file on disk with its manifest entry { bytes, sha256 }: 'missing', 'ok' or 'different'. */
export async function checkFile(path, expected) {
  if (!existsSync(path)) return { state: 'missing' }
  const bytes = statSync(path).size
  if (bytes !== expected.bytes) return { state: 'different', bytes }
  const hash = createHash('sha256')
  await pipeline(createReadStream(path), hash)
  const sha256 = hash.digest('hex')
  return { state: sha256 === expected.sha256 ? 'ok' : 'different', bytes, sha256 }
}

/** Download `url` to `out`. The file gets its final name only when its size and SHA-256 are right; otherwise it is deleted. */
export async function downloadVerified(url, out, expected, onProgress = () => {}) {
  const part = out + '.part'
  const res = await fetch(url)
  if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`)
  const hash = createHash('sha256')
  let got = 0
  const meter = new Transform({
    transform(chunk, _enc, done) {
      got += chunk.length
      if (got > expected.bytes) return done(new Error(`The file is larger than the published one (${expected.bytes} bytes)`))
      hash.update(chunk)
      onProgress(got, expected.bytes)
      done(null, chunk)
    },
  })
  try {
    await pipeline(Readable.fromWeb(res.body), meter, createWriteStream(part))
    if (got !== expected.bytes) throw new Error(`Incomplete download: ${got} of ${expected.bytes} bytes`)
    const sha256 = hash.digest('hex')
    if (sha256 !== expected.sha256) throw new Error(`SHA-256 does not match the published file (expected ${expected.sha256}, got ${sha256})`)
    renameSync(part, out)
    return { bytes: got, sha256 }
  } catch (e) {
    rmSync(part, { force: true })
    throw e
  }
}
