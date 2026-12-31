// The models the app can load. Each one is downloaded from Hugging Face (or read from public/models/<dir>/).

import manifest from './modelManifest.json'
import type { ManifestFile } from './integrity'
import type { GenSettings } from './session'

export type ModelId = 'gpt2' | 'smollm2-135m-instruct'

/** How a chat model wants its prompt: ChatML (<|im_start|>role\n … <|im_end|>\n). */
export interface ChatDef {
  template: 'chatml'
  /** system message the official chat template adds when none is given */
  defaultSystem: string
}

export interface ModelDef {
  id: ModelId
  name: string
  /** Hugging Face repository */
  repo: string
  /** full commit hash of the repository version the app uses (never a branch name, whose content can change) */
  revision: string
  /** folder under public/models/ */
  dir: string
  /** files to load; model.safetensors is always last */
  files: string[]
  /** short facts for the model picker */
  maker: string
  year: number
  params: string
  blocks: string
  heads: string
  vocab: string
  download: string
  downloadMB: number
  /** size and SHA-256 of each file in that version (modelManifest.json, shared with scripts/download-model.mjs) */
  published: Record<string, ManifestFile>
  /** how the model was trained: plain text continuation, or chat (instruction-tuned) */
  training: string
  /** tokens that end generation (the first one is shown as "end of turn" for chat models) */
  stopTokens: string[]
  /** present for chat (instruction-tuned) models */
  chat?: ChatDef
  /** sampling settings a new user starts with */
  defaults: GenSettings
}

const published = (id: ModelId) => {
  const { repo, revision, files } = manifest[id]
  return { repo, revision, published: files as Record<string, ManifestFile> }
}

export const MODELS: Record<ModelId, ModelDef> = {
  gpt2: {
    id: 'gpt2', name: 'GPT-2 small', ...published('gpt2'), dir: 'gpt2',
    files: ['model.safetensors'],
    maker: 'OpenAI', year: 2019, params: '124.4M', blocks: '12 · 768 dims', heads: '12 (Q = K = V)', vocab: '50,257',
    download: '548 MB (F32)', downloadMB: 548,
    training: 'text continuation',
    stopTokens: ['<|endoftext|>'],
    defaults: { maxNewTokens: 20, temperature: 0.8, topK: 40, topP: 0.95, repetitionPenalty: 1, seed: 42 },
  },
  'smollm2-135m-instruct': {
    id: 'smollm2-135m-instruct', name: 'SmolLM2-135M-Instruct', ...published('smollm2-135m-instruct'), dir: 'smollm2-135m-instruct',
    files: ['config.json', 'tokenizer.json', 'model.safetensors'],
    maker: 'Hugging Face', year: 2024, params: '134.5M', blocks: '30 · 576 dims', heads: '9 Q / 3 KV (GQA)', vocab: '49,152',
    download: '269 MB (BF16)', downloadMB: 269,
    training: 'chat (SFT + DPO)',
    // generation_config.json: eos_token_id = 2 (<|im_end|>); <|endoftext|> (0) ends a document
    stopTokens: ['<|im_end|>', '<|endoftext|>'],
    chat: { template: 'chatml', defaultSystem: 'You are a helpful AI assistant named SmolLM, trained by Hugging Face' },
    // the model card's example uses temperature 0.2 and top-p 0.9
    defaults: { maxNewTokens: 128, temperature: 0.2, topK: 40, topP: 0.9, repetitionPenalty: 1, seed: 42 },
  },
}

export const MODEL_LIST: ModelDef[] = [MODELS.gpt2, MODELS['smollm2-135m-instruct']]

export const hfUrl = (m: ModelDef, file: string) => `https://huggingface.co/${m.repo}/resolve/${m.revision}/${file}`
/** Where versions before v1.1 stored a file in the browser cache. Such a copy is still used when its fingerprint matches. */
export const legacyHfUrl = (m: ModelDef, file: string) => `https://huggingface.co/${m.repo}/resolve/main/${file}`
export const localUrl = (m: ModelDef, file: string) => `/models/${m.dir}/${file}`

export function isModelId(s: string | null): s is ModelId {
  return s === 'gpt2' || s === 'smollm2-135m-instruct'
}

/** Model id saved by an earlier version: the base SmolLM2-135M was replaced by its Instruct version. */
export function migrateModelId(s: string | null): ModelId | null {
  if (s === 'smollm2-135m') return 'smollm2-135m-instruct'
  return isModelId(s) ? s : null
}
