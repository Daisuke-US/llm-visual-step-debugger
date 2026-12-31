import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { Info } from './Info'
import type { Draft } from './ContextGauge'
import { encode } from '../engine/tokenizer'
import { chatText, chatTokens, type TokenRole } from '../engine/chat'
import { TokenChips, RoleLegend } from './TokenChips'
import { clearWeightCache } from '../engine/weights'
import { stepsPerToken, ARCHS } from '../engine/model'
import { BlockedPanel, SafetyBadge } from './Safety'
import type { ModelDef, ModelId } from '../engine/models'
import type { GenSettings, Session } from '../engine/session'
import type { LoadState } from './App'
import type { Ablation } from '../engine/ablation'
import { useT } from './i18n'
import { toAscii } from './asciiClean'
import { readChat, readSettings, writeChat, writeSettings, type ChatState } from './saved'

/** true when the app runs from `npm start` or `npm run dev` on this PC; false on a hosted copy such as GitHub Pages */
const isLocalDev = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname)

/** prompts for a plain language model: it continues the text */
const SAMPLES = [
  'The cat sat on the mat. It was',
  'Once upon a time, there was a',
  'The capital of France is',
  '1, 2, 3, 4, 5,',
  'def fibonacci(n):',
  'When Mary and John went to the store, John gave a drink to',
]

/** questions for a chat model: it answers them */
const CHAT_SAMPLES = [
  'What is the capital of France?',
  'Explain photosynthesis in one sentence.',
  'Write a short poem about the sea.',
  'What is 12 + 7?',
  'Give me three tips for studying for an exam.',
  'Translate "good morning" into French.',
]

/** Read a JSON value from localStorage, or null. */
function stored<T>(key: string): T | null {
  try { const v = localStorage.getItem(key); return v ? JSON.parse(v) as T : null } catch { return null }
}
function save(key: string, value: unknown) {
  try { localStorage.setItem(key, typeof value === 'string' ? value : JSON.stringify(value)) } catch { /* no storage */ }
}

interface Limit { min: number; max: number; int?: boolean }
/** the sampler's random generator takes a 32-bit unsigned seed */
const SEED_MAX = 2 ** 32 - 1
/** repetition penalty range: below 1 makes repeats more likely (to see the effect the other way), 2 already blocks most repeats */
const REP_MIN = 0.5, REP_MAX = 2
/** a value inside the range (whole numbers where the setting needs one) */
function clampTo(v: number, l: Limit): number {
  if (!Number.isFinite(v)) v = l.min
  if (l.int) v = Math.round(v)
  return Math.min(l.max, Math.max(l.min, v))
}
/** While typing, only the upper end and the lower end at or below 0 are applied, so a box can be cleared and retyped
 *  (an empty box reads as 0; a minimum of 1 is applied when the box is left). */
function typing(v: number, l: Limit): number {
  if (!Number.isFinite(v)) v = 0
  if (l.int) v = Math.trunc(v)
  return Math.min(l.max, Math.max(Math.min(l.min, 0), v))
}
function mapSettings(s: GenSettings, limits: Record<keyof GenSettings, Limit>, f: (v: number, l: Limit) => number): GenSettings {
  const out = { ...s }
  for (const k of Object.keys(limits) as (keyof GenSettings)[]) out[k] = f(s[k], limits[k])
  return out
}
const sameSettings = (a: GenSettings, b: GenSettings) => (Object.keys(a) as (keyof GenSettings)[]).every(k => a[k] === b[k])

/** Text pieces that each stay on one line; a line can break only between them (so a word such as プロンプト is never split).
 *  No space is added before a full-width parenthesis, which already carries its own spacing. */
const Pieces = ({ parts }: { parts: string[] }) => <>{parts.map((x, i) => <Fragment key={i}>{i && !x.startsWith('（') ? ' ' : ''}<span className="nw">{x}</span></Fragment>)}</>

const mb = (b: number) => (b / 1048576).toFixed(0) + ' MB'

interface Props {
  load: LoadState
  onRetry: () => void
  /** delete the browser's copy of the model's files, then load it again */
  onReloadFresh: () => void
  onStart: (tokens: number[], s: GenSettings, mode: 'step' | 'continue' | 'all', roles: TokenRole[] | null) => void
  session: Session | null
  models: ModelDef[]
  onPickModel: (id: ModelId) => void
  onLocalFile: (f: File) => void
  /** parts switched off on the Experiment page: every run started here uses them */
  ablation: Ablation
  onEditAblation: () => void
  onClearAblation: () => void
  /** reports the run the Start buttons would begin, for the context gauge */
  onDraft?: (d: Draft) => void
}

export function Home({ load, onRetry, onReloadFresh, onStart, session, models, onPickModel, onLocalFile, ablation, onEditAblation, onClearAblation, onDraft }: Props) {
  // The text you type is shared by all models, so it stays when you switch models (it starts empty: no built-in
  // question can take its place). Settings, the system message and the prompt format are kept per model.
  const t = useT()
  const tl = t.home
  const model = load.model
  const chatDef = model.chat
  const [prompt, setPrompt] = useState(() => { try { return localStorage.getItem('lsd.text') ?? '' } catch { return '' } })
  const [chat, setChat] = useState<ChatState>(() => readChat(model))
  const [s, setS] = useState<GenSettings>(() => readSettings(model))
  const [showSystem, setShowSystem] = useState(false)
  useEffect(() => { save('lsd.text', prompt) }, [prompt])
  useEffect(() => { if (chatDef) writeChat(model, chat) }, [model, chatDef, chat])
  useEffect(() => { writeSettings(model, s) }, [model, s])

  const useChat = !!chatDef && chat.mode === 'chat'
  // the tokenizer follows the loaded model, so re-tokenize when the weights change
  const { tokens, roles } = useMemo<{ tokens: number[]; roles: TokenRole[] | null }>(() => {
    if (!load.weights) return { tokens: [], roles: null }
    if (useChat) { const c = chatTokens({ system: chat.system, user: prompt }); return { tokens: c.ids, roles: c.roles } }
    return { tokens: encode(prompt), roles: null }
  }, [prompt, chat, useChat, load.weights])
  const typed = useChat ? chat.system + prompt : prompt
  const empty = prompt.trim() === ''
  const nonAscii = useMemo(() => [...new Set(typed.match(/[^\x00-\x7F]/gu) ?? [])], [typed])
  // one click replaces lookalikes (– ’ “ …) with ASCII and deletes the rest, in the system message too
  const cleanAscii = () => {
    setPrompt(p => toAscii(p))
    if (useChat) setChat(c => ({ ...c, system: toAscii(c.system) }))
  }
  const ready = !!load.weights
  const cfg = load.weights?.config
  const arch = cfg ? ARCHS[cfg.arch] : null

  // Prompt and output share the model's context window, so at most (context length - prompt length) tokens can be generated.
  const maxOut = cfg ? Math.max(1, cfg.nCtx - tokens.length) : Infinity
  // the prompt fills the context (or is over it): nothing can be generated, so the hint says 0 and offers no maximum
  const noRoom = !!cfg && tokens.length >= cfg.nCtx
  // the range each setting accepts; a typed value outside it becomes the nearest end
  const limits: Record<keyof GenSettings, Limit> = {
    maxNewTokens: { min: 1, max: maxOut, int: true },
    temperature: { min: 0, max: 3 },
    topK: { min: 0, max: cfg?.nVocab ?? Infinity, int: true },
    topP: { min: 0, max: 1 },
    repetitionPenalty: { min: REP_MIN, max: REP_MAX },
    seed: { min: 0, max: SEED_MAX, int: true },
  }
  const set = (k: keyof GenSettings, v: number) => setS(o => ({ ...o, [k]: typing(v, limits[k]) }))
  // values saved earlier, or set before the model was known (or a prompt that grew), are brought under the limits too
  useEffect(() => { const t = mapSettings(s, limits, typing); if (!sameSettings(t, s)) setS(t) })
  // warn when the output limit is below the model's default and could be raised (a long prompt may have lowered it earlier)
  const defMax = load.model.defaults.maxNewTokens
  const lowMax = !!cfg && !noRoom && s.maxNewTokens >= 1 && s.maxNewTokens < defMax && s.maxNewTokens < maxOut
  const go = (mode: 'step' | 'continue' | 'all') => onStart(tokens, mapSettings(s, limits, clampTo), mode, roles)
  /** number input props for one setting: its range, the clamp while typing, and the lower bound once the box is left */
  const num = (k: keyof GenSettings, step?: number) => ({
    type: 'number', step: step ?? (limits[k].int ? 1 : undefined), value: s[k],
    min: limits[k].min, max: Number.isFinite(limits[k].max) ? limits[k].max : undefined,
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => set(k, +e.target.value),
    onBlur: () => setS(o => ({ ...o, [k]: clampTo(o[k], limits[k]) })),
  })
  useEffect(() => { onDraft?.({ tokens: tokens.length, roles, maxNew: s.maxNewTokens }) }, [tokens, roles, s.maxNewTokens, onDraft])
  const pickSample = (t: string) => setPrompt(t)
  // Output panel: the current run's generated text (App re-renders Home on every session change)
  // Line breaks are shown with a ↵ mark before them (as in the tokenization preview), so a break the model writes,
  // even at the very start of its answer, is visible; copying leaves the marks out.
  // "Remove line breaks" (remembered across reloads, display only): the answer as one paragraph, every line break
  // a single space, runs of spaces made one, nothing at the start or end. The run's tokens are not changed.
  const [outFlat, setOutFlat] = useState(() => stored<boolean>('lsd.home.outFlat') === true)
  const rawOut = session?.answerText ?? ''
  const outText = outFlat ? rawOut.replace(/\s*\n\s*/g, ' ').replace(/[ \t]{2,}/g, ' ').trim() : rawOut.replace(/\n/g, '↵\n')
  const onOutCopy = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const el = e.currentTarget
    const sel = el.value.slice(el.selectionStart, el.selectionEnd)
    e.clipboardData.setData('text/plain', outFlat ? sel : sel.replace(/↵\n/g, '\n'))
    e.preventDefault()
  }
  // The output box follows the end of the text while it grows, as long as the reader is at the end; scrolling up
  // stops that (to read earlier text) and shows a button back to the end.
  const outRef = useRef<HTMLTextAreaElement>(null)
  const [outAtEnd, setOutAtEnd] = useState(true)
  useEffect(() => {
    const el = outRef.current
    if (el && outAtEnd) el.scrollTop = el.scrollHeight
  }, [outText, outAtEnd])
  const onOutScroll = () => {
    const el = outRef.current
    if (el) setOutAtEnd(el.scrollHeight - el.scrollTop - el.clientHeight < 8)
  }
  const outState: 'running' | 'paused' | 'done' = !session ? 'paused' : session.finished ? 'done' : session.running ? 'running' : 'paused'
  const samples = chatDef ? CHAT_SAMPLES : SAMPLES

  const pickFile = (f: File | undefined) => { if (f) onLocalFile(f) }
  const llamaCol = load.model.id !== 'gpt2'

  return (
    <div className="home">
      <div style={{ display: 'grid', gap: 14, alignContent: 'start' }}>
        <div className="pn">
          <p className="h hx">{tl.start}{ready && empty && <span className="warnline">{chatDef && chat.mode === 'chat' ? tl.typeQuestionFirst : tl.typePromptFirst}</span>}</p>
          {/* compact buttons: only the icon and the title; the longer explanation is the hover tooltip */}
          <div className="starts">
            <button className="start" style={{ '--c': 'var(--R)' } as React.CSSProperties} disabled={!ready || empty} onClick={() => go('step')} title={tl.stepSub}>
              <i className="ic" aria-hidden>▶</i><b>{tl.stepTitle}</b>
            </button>
            <button className="start" style={{ '--c': 'var(--B)' } as React.CSSProperties} disabled={!ready || empty} onClick={() => go('continue')} title={tl.bpSub(session?.breakpoints.size ?? 0)}>
              <i className="ic" aria-hidden>⏩</i><b>{tl.bpTitle}</b>
            </button>
            <button className="start" style={{ '--c': 'var(--G)' } as React.CSSProperties} disabled={!ready || empty} onClick={() => go('all')} title={tl.allSub}>
              <i className="ic" aria-hidden>⏭</i><b>{tl.allTitle}</b>
            </button>
          </div>
          {!ablation.empty && (
            <div className="ablnote">
              <span className="ablbadge" title={(ablation.onlyOff ? tl.partsOff : tl.partsChanged)(ablation.summary(Infinity, t.ablation))}>{(ablation.onlyOff ? tl.partsOff : tl.partsChanged)(ablation.summary(6, t.ablation))}</span>
              <span className="muted small">{tl.partsOffNote}</span>
              <button className="bt small" onClick={onEditAblation}>{tl.editInExperiment}</button>
              <button className="bt small" onClick={onClearAblation}>{tl.switchAllOn}</button>
            </div>
          )}
        </div>

        <div className="pn">
          {/* the generation settings sit beside the Prompt title, where the line had room to spare */}
          <div className="phead">
            <p className="h hx">{tl.prompt}<span>{tl.tokens(tokens.length)}</span></p>
            <div className="settings">
              <label className={lowMax ? 'low' : undefined}>{tl.newTokens}<input id="maxNew" {...num('maxNewTokens')} aria-invalid={lowMax || undefined}
                title={cfg ? tl.maxOutTitle(noRoom ? '0' : maxOut.toLocaleString(), cfg.nCtx.toLocaleString(), tokens.length.toLocaleString()) : undefined} />
                {cfg && <small id="maxNewLimit" className="muted" title={tl.maxOutTitle(noRoom ? '0' : maxOut.toLocaleString(), cfg.nCtx.toLocaleString(), tokens.length.toLocaleString())}>{tl.maxOutUpTo(noRoom ? '0' : maxOut.toLocaleString())}</small>}
                {cfg && !noRoom && !lowMax && s.maxNewTokens < maxOut && <button id="maxNewToMax" className="linkish tomax" onClick={() => setS(o => ({ ...o, maxNewTokens: maxOut }))}>{tl.toMax}</button>}</label>
              <label><span>{tl.temperature}<Info k="temperature" /></span><input id="temp" {...num('temperature', 0.1)} /><small className="muted">0 – 3</small></label>
              <label>{tl.topK}<input id="topk" {...num('topK')} />{cfg && <small className="muted"><Pieces parts={tl.topKRange(cfg.nVocab.toLocaleString())} /></small>}</label>
              <label>{tl.topP}<input id="topp" {...num('topP', 0.05)} /><small className="muted">0 – 1</small></label>
              <label title={tl.repPenaltyTitle}>{tl.repPenalty}<input id="repPenalty" {...num('repetitionPenalty', 0.05)} />
                <small className="muted"><Pieces parts={[`${REP_MIN} – ${REP_MAX} ·`, ...tl.repPenaltyHint]} /></small></label>
              <label>{tl.seed}<input id="seed" {...num('seed')} /><small className="muted">0 – {SEED_MAX.toLocaleString()}</small></label>
              <button id="resetSettings" className="bt sm reset" title={tl.resetDefaults(load.model.name)} aria-label={tl.resetDefaults(load.model.name)}
                onClick={() => setS({ ...load.model.defaults })} disabled={JSON.stringify(s) === JSON.stringify(load.model.defaults)}>↺ {tl.resetShort}</button>
            </div>
          </div>
          {lowMax && (
            <p className="warn" id="maxNewWarn">
              {tl.lowMax(s.maxNewTokens.toLocaleString(), load.model.name, defMax.toLocaleString())}
              <br />
              <button id="maxNewDefault" className="linkish warnfix" onClick={() => setS(o => ({ ...o, maxNewTokens: Math.min(defMax, maxOut) }))}>{tl.lowMaxDefault(Math.min(defMax, maxOut).toLocaleString())}</button>
              <span className="warnsep"> · </span>
              <button id="maxNewFix" className="linkish warnfix" onClick={() => setS(o => ({ ...o, maxNewTokens: maxOut }))}>{tl.lowMaxFix(maxOut.toLocaleString())}</button>
            </p>
          )}
          {chatDef && (
            <div className="modes" role="radiogroup" aria-label={tl.promptFormat}>
              <button id="mode-chat" className={'bt' + (chat.mode === 'chat' ? ' on' : '')} role="radio" aria-checked={chat.mode === 'chat'} onClick={() => setChat(c => ({ ...c, mode: 'chat' }))}>{tl.modeChat}</button>
              <button id="mode-raw" className={'bt' + (chat.mode === 'raw' ? ' on' : '')} role="radio" aria-checked={chat.mode === 'raw'} onClick={() => setChat(c => ({ ...c, mode: 'raw' }))}>{tl.modeRaw}</button>
            </div>
          )}
          {useChat ? (
            <div className="chatin">
              <div className="sysrow">
                <button className="linkish" onClick={() => setShowSystem(v => !v)} aria-expanded={showSystem}>{showSystem ? '▾' : '▸'} {tl.system}</button>
                {!showSystem && <span className="muted ell">{chat.system || tl.empty}</span>}
              </div>
              {showSystem && (
                <div>
                  <textarea id="system" className="sys" value={chat.system} onChange={e => setChat(c => ({ ...c, system: e.target.value }))} spellCheck={false} />
                  <button className="bt small" onClick={() => setChat(c => ({ ...c, system: chatDef!.defaultSystem }))} disabled={chat.system === chatDef!.defaultSystem}>{tl.restoreSystem}</button>
                </div>
              )}
              <label className="h" htmlFor="prompt" style={{ marginTop: 8 }}>{tl.user}</label>
              <textarea id="prompt" value={prompt} onChange={e => setPrompt(e.target.value)} spellCheck={false}
                placeholder={tl.askPlaceholder(CHAT_SAMPLES[0])} />
            </div>
          ) : (
            <textarea id="prompt" value={prompt} onChange={e => setPrompt(e.target.value)} spellCheck={false}
              placeholder={tl.typePlaceholder(SAMPLES[0])} />
          )}
          {nonAscii.length > 0 && (
            <p className="warn">
              {tl.nonAscii(<code>{nonAscii.slice(0, 12).join(' ')}{nonAscii.length > 12 ? ' …' : ''}</code>)}
              <br />
              <button id="clean-ascii" className="linkish warnfix" onClick={cleanAscii}>{tl.cleanAscii}</button>
            </p>
          )}
          {chatDef && !useChat && <p className="muted small" style={{ margin: '8px 0 0' }}>{tl.rawNote}</p>}
          <p className="h" style={{ marginTop: 10 }}>{tl.preview}<span>{ready ? <RoleLegend roles={roles} ids={tokens} counts /> : null}{tl.previewKeys}</span></p>
          {ready
            ? <TokenChips ids={tokens} roles={roles} className="preview" />
            : <div className="muted">{tl.previewWait}</div>}
          {useChat && ready && (
            <div className="explain">
              {tl.chatExplain(s => <code>{s}</code>)}
              <details><summary>{tl.showTemplate}</summary><pre className="tpl">{chatText({ system: chat.system, user: prompt })}</pre></details>
            </div>
          )}
          {load.model.stopTokens.length > 0 && <p className="muted small" style={{ margin: '8px 0 0' }}>{tl.stopsAt} {load.model.stopTokens.map(s => <code key={s}>{s}</code>).reduce<React.ReactNode[]>((a, c, i) => (i ? [...a, tl.or, c] : [c]), [])}</p>}
        </div>

        <div className="pn" id="output-panel">
          <p className="h hx">{tl.output}<span><label className="outflat"><input type="checkbox" checked={outFlat} onChange={e => { setOutFlat(e.target.checked); save('lsd.home.outFlat', e.target.checked) }} />{tl.outputFlat}</label>{!outAtEnd && <button className="outend" onClick={() => setOutAtEnd(true)}>{tl.outputToEnd}</button>}{session ? tl.outputState(session.generated.length, outState) : ''}</span></p>
          {/* the generated text of the current run; read only, so it is never mistaken for the prompt */}
          <textarea id="output" ref={outRef} className="out" readOnly value={outText} placeholder={tl.outputEmpty} spellCheck={false} aria-label={tl.output} onScroll={onOutScroll} onCopy={onOutCopy} />
          <p className="muted small" style={{ margin: '6px 0 0' }}>{tl.outputNote} {outFlat ? tl.outputFlatNote : tl.outputBreakMark}</p>
        </div>

        <div className="pn">
          <p className="h hx">{tl.model}<span>{tl.modelHint}</span></p>
          <div className="models">
            {models.map(m => (
              <button key={m.id} id={'model-' + m.id} className={'model' + (m.id === load.model.id ? ' on' : '')} onClick={() => onPickModel(m.id)} disabled={load.loading && m.id === load.model.id}>
                <span className="nm">{m.name}<small>{m.year} · {m.maker}</small></span>
                {m.id === load.model.id && <SafetyBadge checks={load.weights ? load.checks : []} blocked={!!load.blocked && load.blocked.source !== 'picked'} />}
                <dl>
                  <dt>{tl.mParams}</dt><dd>{m.params}</dd><dt>{tl.mBlocks}</dt><dd>{tl.modelValue(m.blocks)}</dd><dt>{tl.mHeads}</dt><dd>{m.heads}</dd>
                  <dt>{tl.mVocab}</dt><dd>{m.vocab}</dd><dt>{tl.mDownload}</dt><dd>{m.download}</dd>
                </dl>
              </button>
            ))}
          </div>
          {load.weights && <div style={{ marginTop: 10 }}>{tl.loadedFrom(load.model.name, <b>{t.engine(load.source)}</b>, load.weights.list().length, load.weights.totalParams().toLocaleString())}</div>}
          {load.loading && (
            <div>
              <div>{t.engine(load.phase)} · {mb(load.loaded)}{load.total ? tl.of(mb(load.total)) : ''}</div>
              <div className="progress"><i style={{ width: load.total ? `${(100 * load.loaded) / load.total}%` : '30%' }} /></div>
              <div className="muted small">{tl.firstStart(load.model.name, load.model.downloadMB)}</div>
            </div>
          )}
          {load.declined && (
            <div className="dlnote">
              <span className="muted">{load.declined === 'download' ? t.download.notDownloaded(load.model.name) : t.safety.notUsed}</span>
              <button className="bt small" onClick={onRetry}>{load.declined === 'download' ? t.download.again : t.safety.loadPublished(load.model.name)}</button>
            </div>
          )}
          {load.blocked && <BlockedPanel error={load.blocked} model={load.model} onRetry={onRetry} onReloadFresh={onReloadFresh} />}
          {load.error && (
            <div>
              <p className="err">{tl.loadError(load.error)}</p>
              {isLocalDev
                ? <p className="muted">{tl.devHint(<code>npm run download-model{load.model.id === 'gpt2' ? '' : ' -- ' + load.model.id}</code>, <code>public/models/{load.model.dir}/</code>, <code>model.safetensors</code>)}</p>
                : <p className="muted">{tl.hostedHint(<code>model.safetensors</code>)}</p>}
              <button className="bt" onClick={onRetry}>{tl.retry}</button>
            </div>
          )}
          <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
            <label className="bt">{tl.loadLocal}<input type="file" accept=".safetensors" hidden onChange={e => { pickFile(e.target.files?.[0]); e.target.value = '' /* so the same file can be chosen again */ }} /></label>
            <button className="bt" onClick={async () => { await clearWeightCache(); }}>{tl.clearCache}</button>
          </div>
        </div>

      </div>

      <div style={{ display: 'grid', gap: 14, alignContent: 'start' }}>
        <div className="pn">
          <p className="h">{tl.keyboard}</p>
          <div className="mn" style={{ lineHeight: 1.9, color: '#fff', fontWeight: 700 }}>
            {/* each shortcut stays on one line; a long line breaks only between shortcuts */}
            {tl.keys.map((k, i) => <span key={i}>{i > 0 && <br />}{k.split(' · ').map((part, j) => <span key={j}>{j > 0 && ' · '}<span style={{ whiteSpace: 'nowrap' }}>{part}</span></span>)}</span>)}
          </div>
        </div>
        <div className="pn">
          <p className="h">{tl.cmpTitle}<span>{tl.cmpHint}</span></p>
          <table className="cmp">
            <thead><tr><th /><th className={llamaCol ? '' : 'on'}>GPT-2 small</th><th className={llamaCol ? 'on' : ''}>SmolLM2-135M-Instruct</th></tr></thead>
            <tbody>{tl.diffs.map(([k, a, b]) => <tr key={k}><th>{k}</th><td className={llamaCol ? '' : 'on'}>{a}</td><td className={llamaCol ? 'on' : ''}>{b}</td></tr>)}</tbody>
          </table>
        </div>
        <div className="pn">
          <p className="h">{chatDef ? tl.sampleQuestions : tl.samplePrompts}<span>{chatDef ? tl.modelAnswers : tl.modelContinues}</span></p>
          {samples.map(t => <button key={t} className="sample" onClick={() => pickSample(t)}>{t}</button>)}
          {chatDef && <p className="muted small" style={{ margin: '8px 0 0' }}>{tl.tinyNote}</p>}
        </div>
        <div className="pn">
          <p className="h">{tl.howTitle}<span>{cfg && arch ? tl.ops(stepsPerToken(cfg.nLayer, arch)) : ''}</span></p>
          {cfg ? (
            <ol style={{ margin: 0, paddingLeft: 18, lineHeight: 1.9 }}>
              <li><b style={{ color: 'var(--B)' }}>{tl.howEmbedding}</b>{tl.howEmbeddingText(cfg.nEmbd)}</li>
              <li><b style={{ color: 'var(--R)' }}>{tl.howAttention}</b>{tl.howAttentionText(cfg.nLayer, cfg.arch === 'llama')}</li>
              <li><b style={{ color: 'var(--Y)' }}>{tl.howMlp}</b>{tl.howMlpText(cfg.nLayer, cfg.arch === 'llama')}</li>
              <li><b style={{ color: 'var(--G)' }}>{tl.howLogits}</b>{tl.howLogitsText(cfg.nVocab.toLocaleString())}</li>
            </ol>
          ) : <div className="muted">{tl.modelWait}</div>}
        </div>
      </div>
    </div>
  )
}
