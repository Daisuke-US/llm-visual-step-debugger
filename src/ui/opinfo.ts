import type { ArchId, OpKind } from '../engine/model'
import { tr } from './i18n'

export type Group = 'embed' | 'attn' | 'mlp' | 'out'

export interface OpInfo { title: string; formula: string; group: Group; explain: string }

interface OpShape { formula: string; group: Group }

// Titles and explanations are in the language dictionaries (i18n/en.tsx, i18n/ja.tsx); formulas are not translated.

/** SmolLM2 (Llama architecture): ops that differ from GPT-2. Others use OP_SHAPE. */
const LLAMA_SHAPE: Partial<Record<OpKind, OpShape>> = {
  embed: { formula: 'x = embed_tokens[token]', group: 'embed' },
  ln1: { formula: 'h = x / √(mean(x²) + ε) · γ', group: 'attn' },
  qkv: { formula: 'Q = h·W_qᵀ (576 → 576),  K = h·W_kᵀ,  V = h·W_vᵀ (576 → 192 each)', group: 'attn' },
  rope: { formula: '[a, b] → [a·cos θ − b·sin θ,  b·cos θ + a·sin θ]   θ = p / 100000^(2i/64)', group: 'attn' },
  scores: { formula: 'S = Q_h · K_⌊h/3⌋ᵀ / √64   (future positions masked)', group: 'attn' },
  attn: { formula: 'O_h = A_h · V_⌊h/3⌋, heads concatenated', group: 'attn' },
  attn_proj: { formula: 'a = O · W_oᵀ   (576 → 576, no bias)', group: 'attn' },
  ln2: { formula: 'h = x / √(mean(x²) + ε) · γ', group: 'mlp' },
  gate_up: { formula: 'g = h · W_gateᵀ,  u = h · W_upᵀ   (576 → 1536 each)', group: 'mlp' },
  swiglu: { formula: 's = SiLU(g) × u,   SiLU(g) = g · sigmoid(g)', group: 'mlp' },
  mlp_proj: { formula: 'm = s · W_downᵀ   (1536 → 576, no bias)', group: 'mlp' },
  ln_f: { formula: 'h = RMSNorm_f(x)', group: 'out' },
  logits: { formula: 'z = h_last · embed_tokensᵀ   (576 → 49,152)', group: 'out' },
}

/** GPT-2's ops; rope, gate_up and swiglu exist only in SmolLM2. */
const OP_SHAPE: Record<OpKind, OpShape> = {
  embed: { formula: 'x = wte[token] + wpe[position]', group: 'embed' },
  ln1: { formula: 'h = (x − mean(x)) / std(x) · γ + β', group: 'attn' },
  qkv: { formula: '[Q | K | V] = h · W_attn + b_attn   (768 → 2304)', group: 'attn' },
  scores: { formula: 'S = Q · Kᵀ / √64   (future positions masked)', group: 'attn' },
  softmax: { formula: 'A = softmax(S) per row', group: 'attn' },
  attn: { formula: 'O_head = A · V_head, heads concatenated', group: 'attn' },
  attn_proj: { formula: 'a = O · W_proj + b_proj   (768 → 768)', group: 'attn' },
  resid1: { formula: 'x = x + a', group: 'attn' },
  ln2: { formula: 'h = (x − mean(x)) / std(x) · γ + β', group: 'mlp' },
  mlp_fc: { formula: 'u = h · W_fc + b_fc   (768 → 3072)', group: 'mlp' },
  gelu: { formula: 'g = GELU(u) ≈ 0.5u(1 + tanh(√(2/π)(u + 0.044715u³)))', group: 'mlp' },
  mlp_proj: { formula: 'm = g · W_proj + b_proj   (3072 → 768)', group: 'mlp' },
  resid2: { formula: 'x = x + m', group: 'mlp' },
  ln_f: { formula: 'h = LN_f(x)', group: 'out' },
  logits: { formula: 'z = h_last · wteᵀ   (768 → 50,257)', group: 'out' },
  probs: { formula: 'z′ = penalty(z); p = softmax(z′ / T), keep top-k, then top-p', group: 'out' },
  sample: { formula: 'r ~ U(0,1); pick first token whose cumulative p > r', group: 'out' },
  rope: LLAMA_SHAPE.rope!,
  gate_up: LLAMA_SHAPE.gate_up!,
  swiglu: LLAMA_SHAPE.swiglu!,
}

/** Title, formula and explanation of an op for the given architecture, in the current UI language. */
export function opInfo(kind: OpKind, arch: ArchId = 'gpt2'): OpInfo {
  const llama = arch === 'llama'
  const shape = (llama ? LLAMA_SHAPE[kind] : undefined) ?? OP_SHAPE[kind]
  const ops = tr().ops
  const text = (llama ? ops.llama[kind] : undefined) ?? ops.gpt2[kind] ?? ops.llama[kind]!
  return { ...shape, ...text }
}

export const GROUP_COLOR: Record<Group, string> = {
  embed: 'var(--B)',
  attn: 'var(--R)',
  mlp: 'var(--Y)',
  out: 'var(--G)',
}

/** Frame colours of key/value head groups (grouped-query attention) */
export const KV_COLORS = ['#ff5a4f', '#ffbf3c', '#4c8dff', '#2fc47a']
