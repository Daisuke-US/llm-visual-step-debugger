import { encode } from '../engine/tokenizer'

/**
 * The token an answer field stands for. The answer is the next word after the prompt, so a word typed
 * without a leading space gets one (" Paris", not "Paris"), unless the prompt already ends in whitespace
 * or is in chat format (the reply starts right after the template). Empty = null (use the top token).
 */
export function answerToken(s: string, prompt: string, chat: boolean): number | null {
  if (s.trim() === '') return null
  const space = !chat && !/^\s/.test(s) && prompt !== '' && !/\s$/.test(prompt)
  return encode(space ? ' ' + s : s)[0] ?? null
}
