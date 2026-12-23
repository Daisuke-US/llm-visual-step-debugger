// Chat template (ChatML), as used by SmolLM2-135M-Instruct.
// A chat is turned into one piece of text, and the model simply continues that text:
//
//   <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n
//
// The model then writes the answer and ends it with <|im_end|>. This matches the official template in the
// model's tokenizer_config.json with add_generation_prompt=True (checked in CI against apply_chat_template).
import { decodeToken, encode, isSpecial } from './tokenizer'

/** What a token is in a chat: a special token, the role name and line breaks around it, or a message's content. */
export type TokenRole = 'special' | 'format' | 'system' | 'user' | 'assistant'

export const ROLE_LABEL: Record<TokenRole, string> = {
  special: 'special token',
  format: 'role name / line break',
  system: 'system message',
  user: 'user message',
  assistant: 'answer',
}

export interface ChatInput {
  system: string
  user: string
}

/** The text the model reads: the chat wrapped in ChatML, ending with the start of the assistant's turn. */
export function chatText({ system, user }: ChatInput): string {
  return `<|im_start|>system\n${system}<|im_end|>\n<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n`
}

/** Token ids of the chat prompt and the role of each token. */
export function chatTokens(input: ChatInput): { ids: number[]; roles: TokenRole[] } {
  const ids = encode(chatText(input))
  return { ids, roles: chatRoles(ids) }
}

/**
 * Role of each token in a ChatML token sequence. After <|im_start|> the tokens up to the first line break are the
 * role name; the tokens after it belong to that role until <|im_end|>; the line break after <|im_end|> is format.
 * Works for any token sequence, so it also colours text typed with the template by hand.
 */
export function chatRoles(ids: number[], decodeOne: (id: number) => string = decodeToken): TokenRole[] {
  const roles: TokenRole[] = []
  let state: 'outside' | 'header' | 'body' = 'outside'
  let header = ''
  let role: TokenRole = 'user'
  for (const id of ids) {
    const text = decodeOne(id)
    if (isSpecial(id)) {
      roles.push('special')
      if (text === '<|im_start|>') { state = 'header'; header = '' }
      else if (text === '<|im_end|>') state = 'outside'
      continue
    }
    if (state === 'header') {
      roles.push('format')
      header += text
      if (header.includes('\n')) {
        const name = header.trim()
        role = name === 'system' ? 'system' : name === 'assistant' ? 'assistant' : 'user'
        state = 'body'
      }
    } else if (state === 'body') roles.push(role)
    else roles.push('format')
  }
  return roles
}

/**
 * How many tokens of each role a token sequence has (Home's legend, CR020). A special token always counts as
 * 'special', like its chip colour; a token without a role (raw text) is only in the total.
 */
export function roleCounts(ids: number[], roles: TokenRole[] | null): { counts: Partial<Record<TokenRole, number>>; total: number } {
  const counts: Partial<Record<TokenRole, number>> = {}
  ids.forEach((id, i) => {
    const r: TokenRole | undefined = isSpecial(id) ? 'special' : roles?.[i]
    if (r) counts[r] = (counts[r] ?? 0) + 1
  })
  return { counts, total: ids.length }
}

/** Roles for prompt + generated tokens of a chat run: generated tokens are the answer, the stop token is special. */
export function rolesWithAnswer(promptRoles: TokenRole[], generated: number[]): TokenRole[] {
  return [...promptRoles, ...generated.map(id => (isSpecial(id) ? 'special' : 'assistant') as TokenRole)]
}
