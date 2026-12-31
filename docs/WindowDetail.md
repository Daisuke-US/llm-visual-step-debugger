# LLM Visual Step Debugger screen specification (WindowDetail)

This document specifies **every screen (page) of LLM Visual Step Debugger, and every area, panel, button, input and display on it**. Each page is described with the same items, in the same order:

1. **Purpose and intent**: what the page is for, and what it shows.
2. **When it is shown**: when the page can be opened, and what it shows in each state when it opens.
3. **Layout**: the areas of the page, from top to bottom and left to right.
4. **Controls**: for every control, its UI label, its type (button, toggle, tab, input, checkbox, link and so on), its default value and range, and what happens when it is used, including effects on other pages.
5. **Displays**: what each display area shows, and how to read it (axes, colours, units).
6. **Keyboard**: the keys that work on the page.
7. **States**: before a run, while running, when a result is out of date, and when a control is disabled and why.

The README (`README.md`) covers what the app is and how to start it, and the manual (`docs/MANUAL.md`) covers setting up the environment. This document covers the screens of the running app.

Other languages: [Español](WindowDetail.es.md) · [简体中文](WindowDetail.zh-CN.md) · [日本語](WindowDetail.ja.md)

---

## Contents

- [0. Basics and notation](#0-basics-and-notation)
  - 0-1. What the app is
  - 0-2. Supported models
  - 0-3. Notation
  - 0-4. List of pages
  - 0-5. How the pages relate (the session and following the debugger)
  - 0-6. Definitions of the measures
- [1. Parts shared by every page](#1-parts-shared-by-every-page)
  - 1-1. Overall window layout
  - 1-2. Top bar
  - 1-3. Context gauge
  - 1-4. Debug status bar
  - 1-5. Bottom status bar
  - 1-6. Keyboard
  - 1-7. Colours
  - 1-8. Shared part: heatmap
  - 1-9. Shared part: "Where you are" (mini network diagram)
  - 1-10. Shared part: token chips
- [2. Home](#2-home)
- [3. Debugger](#3-debugger)
- [4. Network](#4-network)
- [5. 2D (Arcs, Heatmap, Text)](#5-2d-arcs-heatmap-text)
- [6. 3D (Attention terrace, KV spiral, Filter, Neural net)](#6-3d-attention-terrace-kv-spiral-filter-neural-net)
- [7. Weights](#7-weights)
- [8. Analysis](#8-analysis)
- [9. Experiment](#9-experiment)
- [10. Logs](#10-logs)
- [11. Settings](#11-settings)
- [12. Appendix](#12-appendix)
  - 12-1. Keyboard shortcuts
  - 12-2. The ops of one token (GPT-2 / SmolLM2)
  - 12-3. What the app saves in the browser
  - 12-4. Effects across pages
  - 12-5. Status messages
  - 12-6. Terms
  - 12-7. UI label table (English ⇄ Japanese ⇄ Spanish ⇄ Chinese)

---

## 0. Basics and notation

### 0-1. What the app is

LLM Visual Step Debugger is a browser app that runs a small trained language model and stops at each op of the computation that produces one token, using the same commands as a program debugger (step into, step over, step out, breakpoints, continue). All computation runs in JavaScript in the browser, on the CPU.

| Program debugger concept | In this app |
| --- | --- |
| One line (one statement) | One op (matrix multiply, Softmax, normalization, activation function, residual add and so on) |
| Function | Block (one layer of the Transformer) |
| Call stack | The tree on the left of the Debugger (Embedding → Block 0 … → output) |
| Value of a variable | The output of the op (a matrix of numbers), and the weights the op uses |
| One run of the program | The computation for one token (one pass). It repeats once for each token generated |

The app has 10 pages. The pages other than the Debugger (Network, 2D, 3D, Weights, Analysis) show the same computation the Debugger is stopped at in another form, and update as you step (0-5).

### 0-2. Supported models

The app works with the following two models. Only one is loaded at a time (it is switched in the "Model" panel on Home; 2-5).

| Item | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- |
| Name on screen | GPT-2 small | SmolLM2-135M-Instruct |
| Parameters (as shown in the top bar) | 124.4M | 134.5M |
| Blocks | 12 | 30 |
| Residual stream dimensions | 768 | 576 |
| Attention heads | 12 (64 dimensions each; each head has its own K and V) | 9 query heads, 3 key/value heads (64 dimensions each; GQA) |
| MLP hidden size | 3,072 (GELU) | 1,536 (SwiGLU) |
| Normalization | LayerNorm (γ and β) | RMSNorm (γ only) |
| Position encoding | Adds the position embedding wpe | RoPE (rotates Q and K inside attention) |
| Biases | In every linear layer | None |
| Vocabulary | 50,257 | 49,152 |
| Context limit | 1,024 tokens | 8,192 tokens |
| Ops per token | 149 | 395 |
| Prompt format | Raw text only | Chat template (ChatML) or raw text |
| Output matrix | Reuses wte (the token embedding) | Reuses embed_tokens |

### 0-3. Notation

- The UI language can be English, Spanish, Simplified Chinese or Japanese (1-2). This document quotes **the labels shown when the UI is in English**, exactly as they appear on screen (including brackets, symbols and arrows).
- Parts of a label that change (numbers, token text, block numbers and so on) are written as `N`, `l`, `h`, `s` and so on, or as a concrete example. Example: "MLP of block l".
- Keys are written as `→`, `F8`, `Esc` and so on.
- Formulas of ops, weight names (`h.0.attn.c_attn.weight`, `q_proj` and so on), token text and the text of log entries are shown in English in every UI language.
- "GPT-2" means GPT-2 small, and "SmolLM2" means SmolLM2-135M-Instruct. Where the two models show different text or numbers, both are given.
- "Token #N" is **the running number of a generated token (counting from 1)**. "Position N", "row N" and "pos N" are **a position in the token sequence including the prompt (counting from 0)**.
- The "Type" column uses the following names for controls.

| Type | Meaning |
| --- | --- |
| Button | Does one action each time it is pressed |
| Toggle | A button that switches between on and off each time it is pressed. When on, it starts with "✓" or is drawn highlighted |
| Choice buttons | A group of buttons of which one is chosen. The chosen one is highlighted |
| Tab | A heading that switches what is shown inside the page |
| Checkbox | An input with a square mark for on and off |
| Input | A one-line text field |
| Text area | A multi-line text field |
| Number field | A field for a number. Its up and down arrows change the value |
| Slider | A knob moved left and right to choose a number |
| Drop-down | Chooses one item from a list |
| Link | Text that goes to another page or view when pressed |
| Chip | A small framed item. Some chips can be pressed and some cannot |
| Display only | A display that cannot be operated |

### 0-4. List of pages

The tabs in the top bar, in order.

| Tab | Chapter | Content | Can be opened before a model is loaded |
| --- | --- | --- | --- |
| Home | 2 | Entering the prompt, choosing the model, generation settings, starting a run | Yes |
| Debugger | 3 | Running one op at a time; the inputs, output and weights of each op, and the next-token candidates | No |
| Network | 4 | Diagrams of the whole model and of the inside of a block, with the position of the current op | No |
| 2D | 5 | Flat views of attention (arcs, heatmap, text) | No |
| 3D | 6 | 3D views of attention and the KV cache, and a 3D view of the whole computation for one token (Filter) | No |
| Weights | 7 | The values of every weight matrix | No |
| Analysis | 8 | Logit lens, all attention heads, MLP neurons | No |
| Experiment | 9 | Comparing runs with the outputs of parts multiplied by a factor (0 = off), and steering (adding a direction vector) | No |
| Logs | 10 | A record of what the app did | Yes |
| Settings | 11 | Language, where model files come from, the browser cache | Yes |

The tabs of the pages marked "No" are grey and cannot be pressed until the model has loaded.

### 0-5. How the pages relate (the session and following the debugger)

- **Session**: one run, started from the "Start" panel on Home (2-4) or with "Open in Debugger" on the Experiment page (chapter 9). It holds the prompt, the generated tokens, the op it is stopped at, the KV cache, the breakpoints and the result of each op. Only one session exists at a time.
- The session stays when you switch pages. It ends when:
  - a new run is started (the previous session is discarded; breakpoints carry over)
  - the model is switched on Home
  - "⟲ Reset" is pressed on the context gauge (1-3)
  - the page is reloaded in the browser
- **Following**: the Network, 2D, 3D, Weights and Analysis pages change what they show to match the session's current op. Each of these pages has a toggle to stop following ("Follow debugger" and so on). When it is off, the page keeps showing the block or head the user chose.
- **Stepping**: step commands can be given from three places: the Debugger toolbar, the buttons of the debug status bar (on pages other than the Debugger), and the keyboard (on the Debugger, Network, 2D, 3D, Weights and Analysis pages). Wherever the command comes from, the same session moves on.
- **Experiment settings**: the factors set in the "Switch off or scale parts" tab of the Experiment page also apply to runs started from Home (2-4). Steering applies only to runs started with "Open in Debugger" on the Experiment page.

### 0-6. Definitions of the measures

Values on several pages have a small **ⓘ** next to them. Hovering over it (or focusing it with Tab) shows a one-line definition; clicking it opens the help at the matching definition below. The one-line definitions are the first sentence of each entry.

#### Answer restored (recovery)

How much of the gap in the logit difference of the two answers, from the broken run to the clean run, came back: (LD of the patched run − LD of the broken run) / (LD of the clean run − LD of the broken run), where LD = logit of the clean answer − logit of the other answer. 100% = fully restored; above 100% means the patched run went past the clean run; below 0% means it moved the other way. Shown on the "Swap in values (patching)" tab. With the direction "break" the same formula measures how much was broken.

#### KL divergence

How different two next-token distributions are, in nats: KL(p ‖ q) = Σ p log(p / q), where p is the unmodified run and q the changed run (q is floored at 10⁻¹² so a token the changed run rules out does not give infinity). 0 = identical. It is not symmetric: KL(p ‖ q) and KL(q ‖ p) differ. Shown in the per-position comparisons of the Experiment page.

#### Entropy

How spread out a distribution is, in nats: H(p) = −Σ p log p. 0 = one token is certain; the largest value is log(vocabulary size) when every token is equally likely (about 10.8 for GPT-2). Used in the explanations and lessons; the app does not show it as a number.

#### Logit

The raw score of a token before Softmax: the final normalised residual vector times the token's row of the output matrix (plus nothing else: both models have no output bias). Only differences between logits matter: adding the same number to every logit gives the same probabilities. Shown in the Debugger's logits view.

#### Cosine similarity

How alike the directions of two vectors are: cos = a·b / (|a| |b|). 1 = same direction, 0 = unrelated (at right angles), −1 = opposite. The lengths of the vectors do not count. Shown on the "Position" tab and on the "Residual trajectory" tab.

#### L2 norm (vector length)

The length of a vector: |x| = √(Σ xᵢ²). Shown as the length of the steering vector and of the residual stream on the "Add a direction (steering)" tab.

#### Attention weight

How much a query position reads each earlier position: one row of Softmax(Q Kᵀ / √d_head) with the causal mask. The weights of a row add up to 1. Shown on the 3D page (KV spiral, 2D views).

#### Value share

Share of a head's output that comes from each cached position: wⱼ · |Vⱼ| / Σₖ wₖ · |Vₖ|, where w is the attention weight and |V| the length of the position's value vector. A large weight on a short value adds little to the output. Shown as the green bars of the 2D Arcs view.

#### Temperature

The number the logits are divided by before Softmax: p = Softmax(logits / T). Below 1 sharpens the distribution, above 1 flattens it; 0 always takes the top token (greedy). The comparisons of the Experiment page are always measured at temperature 1. Set on Home (2-7).

---

## 1. Parts shared by every page

### 1-1. Overall window layout

The window is made of the following five bands, from top to bottom. Bands ①, ②, ③ and ⑤ are the same on every page.

```
┌────────────────────────────────────────────────────────────────────────────┐
│ ① Top bar: app name | 10 page tabs | model status · compute device · language │
├────────────────────────────────────────────────────────────────────────────┤
│ ② Context gauge: CONTEXT [■■■■□□□□□□□□] used / limit % | warning | ⟲ Reset │
├────────────────────────────────────────────────────────────────────────────┤
│ ③ Debug status bar: token sequence so far | AUTO display | step buttons    │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ ④ Body of each page                                                        │
│                                                                            │
├────────────────────────────────────────────────────────────────────────────┤
│ ⑤ Bottom status bar: left = version of the running code, last actions | right = where the run is stopped │
└────────────────────────────────────────────────────────────────────────────┘
```

| Band | When it is shown |
| --- | --- |
| ① Top bar | Always |
| ② Context gauge | After the model has loaded. Before and while loading, nothing is shown (an empty band) |
| ③ Debug status bar | Always. The step buttons are shown only on pages other than the Debugger |
| ④ Body | Always |
| ⑤ Bottom status bar | Always |

While auto step is on (1-4), the whole window has an orange frame, and the background of the top bar turns brownish.

### 1-2. Top bar

#### Controls

| Control (UI label) | Type | Default / range | Effect |
| --- | --- | --- | --- |
| LLM Visual Step Debugger | Display only | — | Nothing happens (app name) |
| Home | Tab | The page opened at start | Opens Home. Can always be pressed |
| Debugger | Tab | — | Opens the Debugger. Cannot be pressed before the model has loaded |
| Network | Tab | — | Opens Network. Cannot be pressed before the model has loaded |
| 2D | Tab | — | Opens 2D. The first time, "Loading the 2D views…" is shown before the page. Cannot be pressed before the model has loaded |
| 3D | Tab | — | Opens 3D. The first time, "Loading the 3D view…" is shown before the page. Cannot be pressed before the model has loaded |
| Weights | Tab | — | Opens Weights. Cannot be pressed before the model has loaded |
| Analysis | Tab | — | Opens Analysis. Cannot be pressed before the model has loaded |
| Experiment | Tab | — | Opens Experiment. Cannot be pressed before the model has loaded |
| Logs | Tab | — | Opens Logs. Can always be pressed |
| Settings | Tab | — | Opens Settings. Can always be pressed |
| Source name (the last part of the model status) | Link | — | Opens the Settings page. Tooltip "Show the full paths and URLs of the model files" |
| Defaults / Changed (N) | Button | Defaults | Shown once the model has loaded. How many run conditions differ from the loaded model's defaults; opens their list with the reset (below). Tooltip "Run conditions that differ from this model’s defaults. Click to see them and to reset them." |
| Compute device ("Compute: CPU (JavaScript)", "Compute: GPU", …) | Button | Compute: CPU (JavaScript) | Opens the Settings page. The text and colour depend on the compute device (below). Tooltip: the GPU's name or the reason the CPU computes, then "Where the math runs. Click to change it in Settings." |
| EN / ES / 中文 / 日本語 | Choice buttons | At first chosen from the browser's language; after that, the language last chosen | Switches the UI language (below) |
| ? Help | Button | Closed | Opens or closes the help panel (below). Tooltip “Help: what each screen shows, search, installing, license (F1)” |

- The tab of the open page is highlighted.
- Switching tabs does not stop a computation that is running (such as "Generate all" or "Continue").

#### Model status

The right side of the top bar shows the model status on one line.

| State | Display |
| --- | --- |
| Loaded | In the form "● GPT-2 small · 124.4M params · local file (public/models)". ● is a green dot |
| Loading | "Loading GPT-2 small…" |
| Not loaded yet, or failed | "Model not loaded" |

- "124.4M params" is the total parameter count in millions, with one decimal place (124.4M for GPT-2, 134.5M for SmolLM2).
- The last part is the source, one of:

| Source | Meaning |
| --- | --- |
| local file (public/models) | The files in `public/models/<model>/` |
| browser cache | A copy saved in the browser when the model was downloaded before |
| Hugging Face | Downloaded from Hugging Face |
| file chosen on Home | A file chosen with "Load local .safetensors…" on Home |

- Hovering over the line shows the same text as a tooltip.

#### Switching the language

| Button | Tooltip | Language |
| --- | --- | --- |
| EN | English | English |
| ES | Español | Spanish |
| 中文 | 简体中文 | Simplified Chinese |
| 日本語 | 日本語 | Japanese |

- The group of buttons is named "Language", and its tooltip is "Display language of the app".
- Pressing one switches the text of the whole screen at once. The loaded model, the session, the step position, the breakpoints and the prompt being typed do not change.
- The chosen language is saved in the browser (`lsd.lang`) and used the next time the app opens.
- Formulas, weight names, tokens and the text of log entries stay in English in every language.
- The same switch is also at the top of the Settings page (11-2).

#### Compute device

Shown on every page. With GPU picked (11-7) it is highlighted, so it is always clear that the GPU setting is on.

| State | Display |
| --- | --- |
| CPU picked (default) | "Compute: CPU (JavaScript)", plain grey text |
| GPU picked, GPU ready | "Compute: GPU" on a blue background |
| GPU picked, still looking for the GPU | "GPU: checking…" on a blue background |
| GPU picked, but the browser has no usable GPU | "GPU unavailable: CPU in use" on a yellow background |
| GPU picked, but the loaded model cannot run on the GPU (neither GPT-2 small nor SmolLM2: kept for models added later) | "GPU set: this model uses the CPU" on a yellow background |
| GPU picked, but the GPU failed during the current run (the run went on with the CPU) | "GPU error: CPU in use" on a yellow background |

- The blue and yellow versions never shrink to "…" when the bar is narrow.
- The grey CPU version is only "CPU" when the window is 2,400 px wide or less. At 1,800 px or less, the **? Help** button shows only its "?" and the **Recording** switch only its dot (the tooltips still name them), so the model name keeps its room. The model name is never cut to "…" in a window 820 px wide or more: the parameters and the source give way first, and if the name still does not fit, the right side of the bar moves to a second row.

#### Run conditions (Defaults / Changed)

The button left of the compute device says **Defaults** (grey), or **Changed (N)** (yellow) when N conditions differ from the loaded model's own defaults. Settings kept from an earlier visit still apply after a restart, so this shows at a glance whether a run uses them.

| Counted | Applies to |
| --- | --- |
| The six generation settings of Home; for SmolLM2 also the prompt format and the system message | Every run, also from Home |
| Every head, attention layer and MLP that is switched off or scaled (one each) | Every run, also from Home |
| The options of each Experiment tab, the formulas switched on in What if, and a direction handed over from Find a direction | Experiment page only |
| The formulas switched on in the Debugger | This Debugger run only |

- Not counted and never reset: the prompt, the compute device (one choice for all models), and display settings such as the language, the layout, the 3D views and the open Experiment tab.
- A click opens the list **Run conditions** with the model and the compute device in use, and for each condition its name, **Default**, **Now** and **Applies to**. For the system message only the number of characters is shown; **Show the text** opens it.
- **↺ Reset this model’s conditions** asks once more under the list, then puts everything in it back. Edited formulas are switched off, not deleted. The prompt, the experiment log, the settings of other models, the display settings and the compute device stay. A run that has already started keeps its conditions; the defaults apply from the next run, and also after a restart.
- `Esc`, **Close** or a click outside closes the list.
- **Notice at start-up**: when the settings restored from the last visit differ from the defaults, "Your last settings were restored: changed (N)" appears at the bottom right with **Details** (opens the list) and ✕. It goes away after 8 seconds, but stays while the mouse is on it. With the defaults nothing is shown.
- The warning about parts switched off next to Home's Start buttons is shown as before.

#### Help

The **? Help** button at the right end of the bar opens the help panel on the right of the window, below the top bar. The page stays visible and usable on the left, so you can read while you step.

| Part | What it does |
| --- | --- |
| Search box | Searches this specification and the user manual as you type. Every word must match; case and accents are ignored. Results show where each one is (chapter › section) with the matching words marked. `↑` `↓` choose a result, `Enter` opens it, `Esc` clears the box |
| Result filters | All · the open page (its chapter) · Install and use (the manual), each with its count |
| This screen: <page> | The chapter of this specification for the open page, with its contents on the left. It follows the page when you switch pages |
| All screens | Any chapter of this specification |
| Install and use | The user manual (installing on a PC, starting, updating, troubleshooting). Commands have a **Copy** button |
| About this app | Version and running code, copyright, license (with the full text), the permission for content creators (videos, courses, articles and talks, also monetized ones, with credit and a link to the repository; not selling, redistributing or hosting the software), the permission for research at companies (using and changing the app for research inside a for-profit organization, and publishing and presenting that research with screenshots and figures, with credit and a link or a citation of the paper; not selling, redistributing, hosting, building into a product or service, or serving customers), the official X and YouTube accounts (with a note that other accounts using the app's name are not official), a note that commercial licensing and transfer of rights will be announced from April 2027 (shown only when the UI is in English), that pull requests are not accepted (use Issues), and the third-party software, models and fonts |
| ✕ | Closes the panel |

- Keys: `F1` opens or closes the help, `Ctrl`+`K` (`⌘`+`K`) opens it with the search box focused, `Esc` inside the panel closes it.
- The text is the same as these documents (`docs/WindowDetail*.md` and `docs/MANUAL*.md`) in the UI language; it is loaded the first time the help opens.

#### Recording mode

**Recording** (Toggle, also Alt+R) and **▾** (Button) sit left of the language switch. Recording mode is for lessons and screen recordings: it hides the CPU / memory / GPU meter and its drawer, the first line of the bottom status bar (version and last actions), small grey helper text and hints under controls, and the 3D "what a click does" hints. The model name, the parts switched off or changed, warnings, errors and the "recalculating" notes stay. Nothing about the run or the settings changes. The ▾ menu has two checkboxes that apply while recording mode is on: **No tooltips** (on by default: the browser's hover tooltips and the 3D tooltips are not shown) and **Larger numbers** (headings, probabilities and tables a little larger). The choice is kept in the browser.

### 1-3. Context gauge

A wide bar that shows how much of the model's context window (the most tokens the model can read at once: 1,024 for GPT-2, 8,192 for SmolLM2) the current run uses. It is shown right under the top bar, across the full width of the window, once the model has loaded.

#### Layout

```
CONTEXT [▓▓▓▓▓▒▒▒░░░░░░░░░░░░░░░░░░░░░░░] 38 / 1,024 4% | warning | ⟲ Reset
 label   bar (4 coloured segments and tick marks)   numbers   warning  button
```

#### Controls and displays

| Control (UI label) | Type | Content and effect |
| --- | --- | --- |
| CONTEXT | Display only | Name of the gauge |
| next run | Display only | Shown in small type to the right of the label, only while Home is open. Shows that the gauge describes the run that is about to start (below) |
| Bar | Display only (meter) | Shows four segments from left to right: system, prompt, generated, reserved. The full length of the bar is the context limit. Thin tick marks are at 25%, 50% and 75% |
| `used / limit percent%` | Display only | Example "38 / 1,024 4%". The used count is bold. The percentage has one decimal place when it is above 0 and below 10% (example "3.7%"); otherwise it is a whole number |
| Warning text | Display only | Shown according to the usage (below) |
| ⟲ Reset | Button | Discards the current session (below). Not shown on Home. Cannot be pressed when there is no session |

Hovering over the gauge shows this tooltip:

> Context window: the model reads at most 1,024 tokens. System message 24 tokens. Prompt 14 tokens. Generated 0 tokens. Up to 20 more tokens can still be generated (Max output tokens).

The "System message … tokens." part is included only when there is a system message.

#### Segments of the bar

| Segment | Colour | Content |
| --- | --- | --- |
| System | Purple | With the SmolLM2 chat template, the number of tokens in the system message section. Otherwise 0, and the segment is not drawn |
| Prompt | Blue | The number of prompt tokens (not counting the system section) |
| Generated | Green | The number of tokens generated so far. Tokens beyond the limit are not counted |
| Reserved | Green stripes (semi-transparent) | The most tokens that can still be generated: "Max output tokens − generated", but not more than what is left up to the limit. 0 when the run has finished |

The used count is "system + prompt + generated". The reserved segment is not part of the used count.

#### What it describes

| Open page | What the gauge describes |
| --- | --- |
| Home | "next run": the usage if a run were started with what is in the Home prompt box now. Generated is 0, and reserved is the "Max output tokens" of Home. It updates on every keystroke |
| Any other page | The current session. Everything is 0 when there is no session |

#### Warnings

| Condition | Display | Appearance |
| --- | --- | --- |
| Usage below 80% | None | The bar frame is grey |
| Usage 80% or more and below 95% | Nearly full | The bar frame, percentage and warning are yellow |
| Usage 95% or more | Full | The bar frame, percentage and warning are red. The bar frame blinks once a second |
| On Home, the prompt of the next run is over the limit | Over by N: the run would stop before the first token | Red. The bar is redrawn at the length of the used count, and a red vertical line marks the limit. The tick marks disappear |

#### ⟲ Reset

- Tooltip: "Empty the context window: discard the current run (text, KV cache and steps). The prompt on Home is kept."
- Pressing it discards the session without asking. Afterwards everything is as if no run had been started (the debug status bar shows "No run yet.", and the Debugger shows "No session yet").
- The Home prompt, the generation settings, the Experiment page settings and the loaded model do not change.
- The log records "Context reset: the current run was discarded" (session).

### 1-4. Debug status bar

The band under the context gauge. It shows the token sequence of the current session and the step buttons.

#### Display by state

| State | Display |
| --- | --- |
| No session | "No run yet." and a "Start one on Home" button. The button opens Home |
| A session exists | The token sequence on the left, and the step buttons on the right (on pages other than the Debugger). The AUTO display while auto step is on |

#### Token sequence

The prompt tokens and generated tokens, one chip per token.

| Appearance | Meaning |
| --- | --- |
| Normal frame | A prompt token |
| Green frame | A generated token |
| Blue frame | The token being computed now (the input token from which the next token is being predicted) |
| Green dotted "?" at the end | The next token (not generated yet). Not shown once generation has finished |
| Purple dotted "system ▸ N tokens" | The folded system message (below) |

- Tokens in the chips are written as in token chips (1-10) (␣ is a leading space, ↵ is a line break).
- The row scrolls sideways. As tokens are added, it scrolls automatically so the right end is visible.
- **Pressing any chip opens the Debugger page.** The tooltip is "Click to open the Debugger".

#### Folding the system message

Used only when SmolLM2 is run with the chat template.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| system ▸ N tokens | Chip (button) | Folded | Shows all tokens of the system message. N is the number of tokens from `<\|im_start\|>system↵` to `<\|im_end\|>↵`. Tooltip "Show the system message tokens" |
| system ▾ | Chip (button) | Shown only when unfolded | Folds them back into one chip. Tooltip "Hide the system message tokens" |

Folding affects only the display, not the computation.

#### AUTO display (only while auto step is on)

```
● AUTO  Step into every 1s · 37 steps  ▁▁▁▁▁  ■ Stop
```

| Part | Content |
| --- | --- |
| ● AUTO | An orange blinking dot and text |
| Step into every 1s · N steps | N is the number of ops stepped since auto step started. Tooltip "Auto step is on: Step into is pressed every second. Any other step command, Esc or A stops it." |
| Thin bar | Time left until the next step. It grows over 1 second |
| ■ Stop | Stops auto step. Tooltip "Stop auto step (A or Esc)" |

#### Step buttons (pages other than the Debugger)

| Button | Tooltip | Key | Effect | Disabled when |
| --- | --- | --- | --- | --- |
| ⟳ Auto | Auto step: press Step into every second (A) | `A` | Starts auto step | Generation has finished. Not shown while auto step is on |
| ▶ | Continue to breakpoint (F8) | `F8` | Runs to the next breakpoint or to the end of generation. Turns into ❚❚ while computing | Generation has finished |
| ❚❚ | Pause (Esc) | `Esc` | Stops the running computation at the next op boundary | — |
| ⤵ | Step into (→) | `→` | Steps one op | Computing; generation has finished |
| ⤼ | Step over (↓) | `↓` | Runs to the first op after the current block. Outside a block (embedding, output) it steps one op | Computing; generation has finished |
| ⤴ | Step out (↑) | `↑` | Runs to the sampling op of this token. When already stopped at sampling, runs to the sampling of the next token | Computing; generation has finished |
| ◀ | Back (←) | `←` | Goes back one op (only within the current token) | Computing; at the first op of the current token |
| ⏭ | Next token (N) | `N` | Computes the rest of this token and stops at the first op of the next token | Computing; generation has finished |

Each command is described in detail in the Debugger chapter (3-2). These buttons are not shown on the Debugger page, where the same commands are in the Debugger toolbar.

### 1-5. Bottom status bar

The band at the bottom of the window.

#### Left: version of the running code

```
v1.0.0 · main · @ 1fe98f2 · 2026-12-09 10:12
```

| Part | Content |
| --- | --- |
| v1.0.0 | The version in `package.json` |
| main | The git branch name |
| @ 1fe98f2 | The short commit ID |
| 2026-12-09 10:12 | The date and time of that commit |

- Tooltip: "The code that is running: version · git branch · commit · commit date".
- When the git information cannot be read, "version unknown".
- If the git branch or commit changes while the development server (`npm run dev`) is running, the page reloads and the display is updated.

#### Middle: last actions

```
🖱 15:42:07 Experiment › “▶ Compare” ← 15:41:55 Experiment › Max output tokens → 12 ← 15:41:40 Experiment › “Block 0, head 0”
```

- The last three actions, newest first; the older two are dimmed. Each shows the time (HH:MM:SS), the page it was done on, and what was done.
- Recorded: clicks on buttons, tabs and links (their visible name, or their tooltip when they have no text), clicks on a 3D / canvas view (not drags that turn it), changed values (checkboxes → on / off, lists → the chosen item, numbers and sliders → the new value, text → the number of characters typed), and step keys (for example `key ←`).
- The same action repeated shows a count, for example `×3`.
- When the band is narrow, the older actions are cut off with "…" first.
- Tooltip: the last 10 actions.
- Every action is also written to the log (category `action`), on the Logs page and in the log file.
- Purpose: a screenshot then tells what was just done, which helps when sending one as evidence.

#### Second line, left: settings of the run

Shown while a run exists. The band then has two lines: version and last actions on the first, these settings and where the run is stopped on the second.

```
⚙ Max output tokens 40 · Temperature 0 · Top-k 40 · Top-p 0.95 · Seed 42
```

- The values the current run was started with (set on Home). Changing Home's values afterwards does not change them until a new run starts.
- A repetition penalty is shown too where that setting exists.
- Tooltip: "Settings this run was started with (from Home)" and the same values.

#### Second line, right: where the run is stopped

| State | Display |
| --- | --- |
| No session | Nothing |
| Before the run | Ready |
| During the run | `■ Token #3/20 · Block 5 · Softmax · op 53/149` |
| Computing | The above followed by " · running…" |
| Auto step on | The above followed by " · AUTO step every 1s" |
| After generation has finished | "Finished · " followed by the reason it ended |

| Part | Content |
| --- | --- |
| ■ | The colour of the current op's kind (1-7) |
| Token #3/20 | Number of the token being generated / "Max output tokens" of Home |
| Block 5 | The current block. Not shown for the embedding and output ops |
| Softmax | The name of the current op (12-2) |
| op 53/149 | Number of the op within this token / ops per token (149 for GPT-2, 395 for SmolLM2) |

The texts for the reasons a run ends are listed in 12-5. Pressing the right side of this band opens the Debugger page. The tooltip is "Open the Debugger at this op".

### 1-6. Keyboard

The pages where the step keys work and where they do not:

| Pages where keys work | Pages where keys do not work |
| --- | --- |
| Debugger, Network, 2D, 3D, Weights, Analysis | Home, Experiment, Logs, Settings |

| Key | Command |
| --- | --- |
| `→` or `F11` | Step into |
| `↓` or `F10` | Step over |
| `↑` or `Shift`+`F11` | Step out |
| `←` | Back |
| `N` | Next token |
| `F8` | Continue (to a breakpoint) |
| `Esc` | Pause. While auto step is on, stops auto step |
| `A` | Starts and stops auto step |

Even on those pages, keys are ignored:

- when the focus is in an input, text area, number field or drop-down
- when pressed together with `Ctrl`, `Alt` or `Cmd` (`Meta`)

Keys work when the focus is on a checkbox or a button.

While auto step is on, any step command other than `A` and `Esc` (key or button) stops auto step and then runs that command.

### 1-7. Colours

#### Colours of op kinds

| Colour | Applies to | Example ops |
| --- | --- | --- |
| Blue | Embedding | Embedding |
| Red | Ops on the attention side | LayerNorm 1 / RMSNorm 1, Q, K, V projection, RoPE, Attention scores, Softmax, Weighted sum of values, Output projection, Residual add (attention) |
| Yellow | Ops on the MLP side | LayerNorm 2 / RMSNorm 2, MLP up-projection / Gate and up projections, GELU / SwiGLU, MLP down-projection, Residual add (MLP) |
| Green | Output ops | Final LayerNorm / Final RMSNorm, Logits, Probabilities, Sampling |
| Purple | Parts that GPT-2 does not have (SmolLM2 only) | The RMSNorm, RoPE and SwiGLU boxes in the network diagram and the mini network diagram |

These colours are shared by the lines of the Debugger tree and the op timeline, the ■ in the bottom status bar, the network diagram, the mini network diagram and the op bar of Filter.

#### Colours of values

| Colour | Meaning |
| --- | --- |
| Red | Positive values (darker for larger values) |
| Blue | Negative values (darker for larger absolute values) |
| Near black | Values near 0 |
| Black → red shading | Values from 0 to 1 (attention probabilities and so on) |
| Grey rows | Rows reused from the KV cache (computed for an earlier token) |
| Green horizontal line | The border between reused rows and rows computed this time |
| White frame | The selected cell |

#### Head colours (SmolLM2 GQA)

The 9 query heads of SmolLM2 are drawn with the same frame colour for each key/value head they share.

| Query heads | Key/value head they read | Colour |
| --- | --- | --- |
| H0, H1, H2 | K/V head 0 | Red |
| H3, H4, H5 | K/V head 1 | Yellow |
| H6, H7, H8 | K/V head 2 | Blue |

#### Other colours and marks

| Colour or mark | Meaning |
| --- | --- |
| Yellow | The query (the current token) in 2D and 3D. In Filter, the block being computed |
| Red ×, grey box, strikethrough, "OFF" | A part switched off on the Experiment page (factor 0) |
| A factor (×0.5, ×2, ×−1 and so on) | A part whose factor was changed on the Experiment page |
| Orange frame (whole window) | Auto step is on |

### 1-8. Shared part: heatmap

A part that draws a matrix of numbers as coloured cells. Used on the Debugger, Weights and Analysis pages.

| Action | Effect |
| --- | --- |
| Hover over a cell | Shows `[row, col] = value` near the pointer. In tables that tell cached rows apart, " · cached" (reused) or " · new" (computed this time) is added |
| Click a cell | Selects the cell with a white frame. The value of the selected cell appears in the page's own display (the Watch on the Debugger; the toolbar and "Values around the selection" on Weights) |
| Click a row label on the left | Selects that row |

| Display rule | Content |
| --- | --- |
| Colour range | The 99th percentile of the absolute values is mapped to the darkest colour. Larger values are drawn in the darkest colour |
| Shrunk drawing | A matrix with more columns (or rows) than screen pixels is drawn shrunk. Each pixel shows the value with the largest absolute value in its range |
| Dividers | Vertical lines are drawn at the borders between Q/K/V, between heads, between gate/up and so on, with headings above them (Q · K · V, H0 · H1 …, gate · up and so on) |
| Numbers in cells | When cells are large enough, the value is written inside each cell |
| Mask | Future positions in the attention scores (−∞) are not drawn (left as background) |

### 1-9. Shared part: "Where you are" (mini network diagram)

A small version of the block diagram on the Network page. Its heading is "Where you are". It is shown:

- Debugger: right of the centre
- 2D: at the bottom of the left panel
- 3D (Attention terrace, KV spiral): at the top of the right column

#### Layout

```
Where you are                                Network ↗
[Emb]||||||||||||||||||||||||||||[Out]        ← band for the whole model
            block 5 of 12                       ← current position
 ┣━ [LN]→[QKV]→ [head squares] → [Softmax] → [Out proj]   ← attention side
 ⊕ ←──────────────────────────────────────┘
 ┣━ [LN]→[MLP up]→[GELU]→[MLP down]                    ← MLP side
 ⊕ ←────────────────────────────┘
Filled = current op · click a box to jump
```

#### Displays

| Part | Content |
| --- | --- |
| Top band | "Emb" on the left is the embedding, "Out" on the right is the output (final norm to sampling), and each vertical bar between them is one block. The current block is a tall white bar, computed blocks are grey, blocks not yet computed are dark. A block containing a part whose factor was changed on the Experiment page has a red frame |
| Text under the band | The current position: "block 5 of 12"; "before block 0 · embedding" for the embedding; "after the last block · …" with the current op name for the output |
| Hovering over the band | That bar becomes tall and yellow, and the text under the band changes to "Block 7 · click to go". For a block with a changed part, "Block 7 · parts off · click to go" |
| Diagram below | The inside of the current block. The box of the current op is filled, computed boxes are clear, and boxes not yet computed are faint |
| Head squares | One small square per head. On SmolLM2 they are coloured by GQA group, with text such as "9 heads · 3 K/V" under them |
| Softmax box | A box between the head squares and the output projection. Drawn in colour with a thick frame |
| Purple boxes on SmolLM2 | RMSNorm, RoPE, SwiGLU |
| Off and factor marks | The box of a part whose factor was changed on the Experiment page has a dotted frame |
| Legend | "Filled = current op · click a box to jump" |

For the embedding op, the diagram of block 0 is shown faint; for the output ops, the diagram of the last block is shown faint.

#### Actions

| Action | Effect |
| --- | --- |
| Click a box in the diagram | Goes to that op. If the op has not been computed yet, the run computes up to it and stops (breakpoints on the way do not stop it). If it has been computed, the run goes back to that op. The tooltip is in the form "Block 5 · Softmax (click to go there)" |
| Click a bar in the band | Goes to the first op of that block |
| Click "Emb" | Goes to the embedding op |
| Click "Out" | Goes to the final norm op |
| Network ↗ | Link. Opens the Network page |

While computing, clicking boxes and the band does not move the run.

### 1-10. Shared part: token chips

A part that shows each token in a small frame. Used in the tokenization preview on Home, the text at the bottom of the Debugger, Analysis, the Experiment prompt and so on.

```
┌──────┐
│ ␣cat │  ← token text
│ 3797 │  ← token ID (only where shown)
└──────┘
```

| Symbol | Meaning |
| --- | --- |
| ␣ | A leading space. `␣cat` and `cat` are different tokens |
| ↵ | A line break |
| � | Part of a character split into several bytes (appears with non-ASCII characters) |

With the SmolLM2 chat template, chips are coloured by role. A legend of only the roles that appear is shown to the right of the heading of the chip row. Hovering over a chip shows the role name as a tooltip. On Home the legend also shows how many tokens each role has, followed by the input total (see Home, Tokenization preview).

| Role (UI label) | Appearance |
| --- | --- |
| special token | Purple frame and purplish background (`<\|im_start\|>`, `<\|im_end\|>`) |
| role name / line break | Dotted frame and grey text (`system`, `user`, `assistant` and the line break after them) |
| system message | Greyish background |
| user message | Dark blue background |
| answer | Dark green background |

---

## 2. Home

### 2-1. Purpose and intent

Home is where a run starts. A session is started after choosing these four things:

1. The model (GPT-2 small or SmolLM2-135M-Instruct)
2. The input to the model (the prompt; on SmolLM2 also the prompt format and the system message)
3. How tokens are chosen (Max output tokens, Temperature, Top-k, Top-p, Seed)
4. How to start (stop at the first op, run to a breakpoint, or generate to the end)

The right column shows the keys, the differences between the two models, sample prompts, and the flow of computing one token.

### 2-2. When it is shown

Home can always be opened. It is the first page shown when the app opens.

| State | Display |
| --- | --- |
| Model loading | Progress in the "Model" panel. The tokenization preview shows "Shown when the model (and its tokenizer) has loaded.", and "How one token is produced" shows "Shown when the model has loaded.". The start buttons cannot be pressed |
| Model failed to load | A red error in the "Model" panel, what to do about it, and a "Retry" button. The start buttons cannot be pressed |
| Loaded, input empty | A yellow notice to the right of the "Start" heading. The start buttons cannot be pressed |
| Loaded, input present | Every control can be used |

On Home, the context gauge (1-3) shows "next run": the usage if a run were started with the prompt being typed. "⟲ Reset" is not shown on Home.

### 2-3. Layout

```
┌────────────── Left column ─────────────┐ ┌──────── Right column ────────┐
│ ② Start (3 start buttons, parts off/changed) │ │ ⑤ Keyboard                    │
├────────────────────────────────────────┤ ├─────────────────────────────┤
│ ① Prompt  + ④ Generation settings      │ │ ⑥ GPT-2 vs SmolLM2-Instruct   │
│    Low output limit warning            │ │                               │
│    Prompt format (SmolLM2)             │ ├─────────────────────────────┤
│    System (SmolLM2, chat)              │ │ ⑦ Sample prompts / questions  │
│    User / prompt box                   │ ├─────────────────────────────┤
│    Non-ASCII warning                   │ │ ⑧ How one token is produced   │
│    Tokenization preview                │ └─────────────────────────────┘
│    Chat template note (SmolLM2)        │
│    Stop token line                     │
├────────────────────────────────────────┤
│ ⑨ Output (generated text, read only)   │
├────────────────────────────────────────┤
│ ③ Model (2 cards, loading status)      │
└────────────────────────────────────────┘
```

### 2-4. ① Prompt

#### Heading

| Control (UI label) | Type | Content |
| --- | --- | --- |
| Prompt | Display only | Heading of the panel |
| N tokens | Display only | Under the heading. The number of tokens the current input becomes. With the chat template, the count includes the special tokens and the system message. Updates on every keystroke |

#### Prompt format (SmolLM2 only)

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Prompt format | Display only | — | Name of the group of choice buttons |
| Chat template (ChatML) | Choice button | Chosen | Wraps the input as a system message and a user message in ChatML form. Shows the System row, the "User" heading and the chat template note |
| Raw text (no template) | Choice button | — | Passes the input to the model as it is. Shows "Without the template this chat model just continues your text, like GPT-2. Compare the answer with the Chat template mode." under the input box |

- The chosen format is saved per model (`lsd.chat.<model>`).
- It is the same value as the prompt format on the Experiment page (chapter 9). Changing it on either page changes both.
- On GPT-2 these choice buttons are not shown, and the format is always raw text.

#### System (SmolLM2 with the chat template only)

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▸ System / ▾ System | Toggle | Closed | When opened, shows the text area for the system message. When closed, shows the current system message in grey on one line (shortened with "…" if long). "(empty)" when empty |
| System message box | Text area | `You are a helpful AI assistant named SmolLM, trained by Hugging Face` | The text goes after `<\|im_start\|>system`. Saved per model (`lsd.chat.<model>`) |
| Restore default system message | Button | — | Restores the default system message. Cannot be pressed when the text already equals the default |

#### Input box

| Control (UI label) | Type | Default | Content |
| --- | --- | --- | --- |
| User | Display only | — | Heading of the input box, shown only with the chat template |
| Input box (chat template) | Text area | Empty | The user message (the question). Placeholder "Ask a question in English, for example: What is the capital of France?" |
| Input box (raw text) | Text area | Empty | The start of a text. Placeholder "Type the start of a text in English, for example: The cat sat on the mat. It was" |

- Dragging the lower right corner of the box changes its height. Spell checking is off.
- There is one input text for all models; it stays when the model is switched. It is saved in the browser (`lsd.text`).
- It is the same value as the prompt box on the Experiment page (chapter 9).

#### Non-ASCII warning

When the input (with the chat template, including the system message) contains non-ASCII characters, a yellow warning is shown under the input box:

> ⚠ Non-ASCII characters found: 日 本 語. The model was trained on mostly English text, so these are split into byte tokens (shown as �) and the output will likely be meaningless. Use plain English (ASCII) for best results.

- Up to 12 distinct characters found are listed. If there are more, "…" is added.
- A run can be started even when the warning is shown.

#### Tokenization preview

| Control (UI label) | Type | Content |
| --- | --- | --- |
| Tokenization preview | Display only | Heading |
| Role legend | Display only | With the chat template, a legend of role colours to the right of the heading (1-10). Each role shows its number of tokens, e.g. `special token 5 · role name / line break 9 · system message 16 · user message 7`. Hovering shows "N tokens: role". On a narrow screen (600 px or less) the legend moves under the heading |
| input total N | Display only | The number of tokens the model reads as input: the sum of the role counts above. With raw text (and GPT-2) only this total is shown. The generated answer is not counted. Follows every change of the prompt, the system message and the prompt format at once |
| ␣ = leading space · ↵ = line break | Display only | Explains the symbols |
| Row of token chips | Display only | The token sequence the model reads, with the token ID under each chip. Updates on every keystroke. Scrolls vertically when it is taller than about 10 rows |

Before the model has loaded, it shows "Shown when the model (and its tokenizer) has loaded.".

#### Chat template note (SmolLM2 with the chat template only)

Under the preview, a box headed "What is a chat template?" explains these four points:

- The model sees one text in which special tokens mark who is speaking.
- `<|im_start|>` and a role name open a message, and `<|im_end|>` closes it.
- The prompt ends right after `<|im_start|>assistant↵`, so the continuation is an answer.
- When the answer is done, the model writes `<|im_end|>` and generation stops.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▸ Show the text the model reads | Toggle (fold) | Closed | When opened, shows the whole text after wrapping in the template, in a monospace font |

Example of the text shown:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant

```

### 2-4b. ⑨ Output

A read-only box under the prompt, the same size as the prompt box (it can be dragged larger), that shows the text the current run has generated. It is grey with a dashed border so it is not mistaken for an input box. It cannot be edited, but the text can be selected and copied.

| Control (UI label) | Type | Content |
| --- | --- | --- |
| Output | Display only | Heading of the panel |
| N tokens · generating… / paused / finished | Display only | Right of the heading, only when a run exists. The number of generated tokens and the state of the run: generating… while ops are being computed, paused while the run is stopped at an op (stepping or a breakpoint), finished when the run has ended |
| Output box | Display only (read-only text box) | The generated tokens decoded to text, without special tokens (in a chat run, only the model's answer; `<|im_end|>` is left out). Updates after every new token, also while another page is open. Before the first run it shows the hint "The text the model generates appears here after you press one of the Start buttons above." It shows the current run even if the prompt above has been changed since; after Reset (1-3) or a model switch it is empty again. A run started from the Experiment page ("Open in Debugger") is shown too |
| Remove line breaks | Checkbox (in the heading row) | Default: Off (or the saved state, kept across reloads). Shows the answer as one paragraph: every line break becomes a single space, runs of spaces become one, and nothing is left at the start or end; the ↵ marks go away and the note under the box says so. Copying follows what is shown. Display only: the run's tokens and the Debugger are unchanged |
| ↓ Latest | Button (in the heading row, left of the token count) | While text is being generated the box scrolls along so the newest text stays in view, as long as it is scrolled to the end. Scrolling up to read earlier text stops this and shows this button; it (or scrolling back to the end) goes to the end and follows again |
| Read only. In a chat run … | Display only | Note under the box |
| ↵ = line break (left out when you copy). | Display only | After the note. Every line break in the answer is shown with a ↵ mark before it, as in the tokenization preview, so a break is visible even at the very start (GPT-2 often answers a question with a new line). Copying from the box leaves the marks out |

### 2-5. ② Start

#### Heading and notice

| Control (UI label) | Type | Content |
| --- | --- | --- |
| Start | Display only | Heading |
| Type a question in the User box below first | Display only (yellow) | With the chat template, when the input is empty |
| Type a prompt below first | Display only (yellow) | With raw text, when the input is empty |

#### Start buttons

Each of the three buttons creates a new session and opens the Debugger page. The previous session is discarded. Breakpoints carry over to the new session. The factors set in the "Switch off or scale parts" tab of the Experiment page are applied to the new session.

| Button (UI label) | Colour | Tooltip (shown on hover) | Effect |
| --- | --- | --- | --- |
| ▶ Step from the start | Red | Stops at the first op (embedding). Step through one op at a time. | Computes the first op (embedding) and stops |
| ⏩ Run to breakpoint | Blue | Runs until a breakpoint (N set) or the end. Set breakpoints in the Debugger tree. | Runs to the first breakpoint or to the end of generation. "(N set)" appears only when there is at least one breakpoint |
| ⏭ Generate all | Green | Generates every token without stopping. Inspect the last token's ops afterwards. | Ignores breakpoints and runs to the end of generation |

Disabled when: the input is empty, the model is loading, or the model failed to load.

- The buttons show only the icon and the title, in one compact row. The explanation is the hover tooltip. On a narrow window they stack, one per line.

#### Parts off or changed (only when a part's factor was changed on the Experiment page)

Under the start buttons, this line is shown:

```
[Parts switched off: heads 9.6, 9.9, 10.0]  Runs started here use them. [Edit in Experiment] [Switch all back on]
```

| Control (UI label) | Type | Content and effect |
| --- | --- | --- |
| Parts switched off: … | Display only (red tag) | When every changed part has factor 0 (off) |
| Parts changed: … | Display only (red tag) | When at least one part has a factor other than 0 |
| Runs started here use them. | Display only | — |
| Edit in Experiment | Button | Opens the Experiment page |
| Switch all back on | Button | Sets the factor of every part back to 1 (unchanged). Same as the button of the same name on the Experiment page. The line disappears |

Format of the list in the tag:

- Kinds of part are separated by " · ", in the order heads, attention, MLP.
- A head is written "block.head" (example: `9.6`). A head with factor 0 has no factor written; any other head has its factor after it (example: `9.6 ×0.5`).
- The whole attention output is written "attention of block 5", and the MLP "MLP of block 5 ×2" (with "blocks" when there are several).
- When one kind has more than 6 items, "… (total)" is added after 6 items.
- Factors are written "×0.5", "×2", "×−1" (the minus is "−").

### 2-6. ③ Model

#### Heading

| Control (UI label) | Type | Content |
| --- | --- | --- |
| Model | Display only | Heading |
| click to switch · the current run is discarded | Display only | Right of the heading |

#### Model cards

| Item (UI label) | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- |
| (maker and year) | 2019 · OpenAI | 2024 · Hugging Face |
| params | 124.4M | 134.5M |
| blocks | 12 · 768 dims | 30 · 576 dims |
| heads | 12 (Q = K = V) | 9 Q / 3 KV (GQA) |
| vocab | 50,257 | 49,152 |
| download | 548 MB (F32) | 269 MB (BF16) |

| Action | Effect |
| --- | --- |
| Press a card (type: button) | Starts loading that model. The current session is discarded and the breakpoints are cleared. The previous model is released from memory. The chosen model is saved in `lsd.model`, and that model is loaded next time |

- The card of the chosen model has a bright frame. The card of a model that is loading cannot be pressed.
- When the model is switched, the prompt format, the system message, the generation settings and the Experiment page settings change to the values saved for the new model. The text in the input box does not change.
- F32 stores each number in 4 bytes, and BF16 in 2 bytes. Inside the app both are converted to F32 for computing.

#### Loading status

| State | Display |
| --- | --- |
| Loading | One line such as "Downloading from Hugging Face · 120 MB of 548 MB" and a progress bar. Under it, "The first start of GPT-2 small downloads about 548 MB once; later starts read it from the browser cache." |
| Done | "GPT-2 small loaded from **local file (public/models)** · 148 parameter tensors · 124,439,808 parameters" |
| Failed | "Could not load the model: (reason)" in red, what to do about it, and a "Retry" button |

- The start of the loading line depends on the source: "Reading local file", "Reading browser cache" or "Downloading from Hugging Face".
- Sources are tried in this order: local file (`public/models/<model>/`), browser cache, Hugging Face (11-3).
- There are 148 parameter tensors for GPT-2 and 272 for SmolLM2.
- The text about what to do after a failure depends on how the app runs:
  - Running with `npm start`: "Run `npm run download-model` to save the files in `public/models/gpt2/`, or pick a local `model.safetensors` file." (On SmolLM2 the command is `npm run download-model -- smollm2-135m-instruct` and the folder `public/models/smollm2-135m-instruct/`.)
  - Otherwise (such as the hosted copy): "The weights are downloaded from Hugging Face (huggingface.co). Check your internet connection and press Retry, or pick a local `model.safetensors` file."

| Control (UI label) | Type | Effect |
| --- | --- | --- |
| Retry | Button | Shown only after a failure. Loads the same model again, trying the sources in the same order |
| Load local .safetensors… | Button | Opens a file picker (showing only `.safetensors`). Loads the chosen file and decides from the weight names whether it is in GPT-2 or SmolLM2 (Llama) form. In SmolLM2 form, `config.json` and `tokenizer.json` are read from SmolLM2-135M-Instruct. The source becomes "file chosen on Home". The current session is discarded |
| Clear browser cache | Button | Deletes every model file saved in the browser cache. The loaded model stays in memory |

#### Safety check of the model files

Every file is checked each time it is read, before any of its values are used. For GPT-2 this took about 0.6 seconds more in our measurement; it depends on the PC.

| Check | What it looks for |
| --- | --- |
| Source | Downloads come from one fixed version on Hugging Face, not from whatever is newest |
| Fingerprint | The SHA-256 of the file must equal that of the published file |
| Structure | No hidden, extra or missing data, and only the weights this kind of model has |
| Numbers | No NaN or infinity (skipped when the fingerprint matches) |

The result is a mark on the model's card. The Settings page has the details (11-6).

| Mark | Meaning | What happens |
| --- | --- | --- |
| ✓ Verified | Every file is the published one | The model loads as usual |
| ! Unregistered | The file is well-formed, but nobody can say who made it | For a file you chose, "Use (file name)?" asks first. "Use it anyway" loads it. "Cancel" (also Esc) loads nothing, and a button offers the published model |
| × Blocked | The file did not pass a check | Loading stops. A red box gives the reason and how to replace the file |

- The button in the red box depends on where the file came from: "Delete and load again" for the browser cache (it asks before downloading), and "Retry" for a file in `public/models`, after running the `npm run download-model` command shown there with `--replace`.
- A file you chose that is blocked is never used. The mark is not put on the card, because the published model itself is fine.
- The fingerprint can only be calculated on localhost or HTTPS. Elsewhere, files count as unregistered.
- "Verified" means that the file is the one the publisher released. It does not judge what the model writes.

### 2-7. ④ Generation settings

Six number fields and one button, in one row to the right of the "Prompt" heading (on a narrow window they wrap onto more lines, under the heading). These settings affect only the "Probabilities" and "Sampling" ops at the end of the computation. The computation up to the logits does not change.

| Control (UI label) | Type | Range | GPT-2 default | SmolLM2 default | Meaning |
| --- | --- | --- | --- | --- | --- |
| Max output tokens | Number field (integer) | 1 to (context limit − prompt tokens) | 20 | 128 | The most tokens to generate |
| Temperature | Number field | 0 – 3 | 0.8 | 0.2 | The value the logits are divided by. 0 is greedy (always the most likely token) |
| Top-k (0 = off) | Number field (integer) | 0 – vocabulary size | 40 | 40 | How many candidates to keep, from the most likely. 0 means no limit |
| Top-p | Number field | 0 – 1 | 0.95 | 0.9 | Keeps candidates from the top until their probabilities add up to p. 0 and 1 mean no limit |
| Repetition penalty | Number field | 0.5 – 2 | 1 | 1 | Makes tokens already in the text less likely (above 1) or more likely (below 1). 1 means off |
| Seed | Number field (integer) | 0 – 4,294,967,295 | 42 | 42 | Seed of the random numbers used for sampling |

#### Range hints under the fields

| Field | Display |
| --- | --- |
| Max output tokens | "up to 1,015". Under it, a small "Use the maximum" link that sets the box to the maximum (hidden when the box already has the maximum or the warning below is shown). When the prompt already fills the context, "up to 0" and no link: nothing can be generated |
| Temperature | 0 – 3 |
| Top-k | "0 – 50,257", "(vocabulary)" |
| Top-p | 0 – 1 |
| Repetition penalty | "0.5 – 2 ·", "1 = off", "(above 1: fewer repeats)" |
| Seed | 0 – 4,294,967,295 |

Hovering over the box or the hint of Max output tokens shows "Up to 1,015: context 1,024 − prompt 9 tokens".

#### Value correction

| Input | Handling |
| --- | --- |
| A value above the maximum | Replaced with the maximum while typing |
| An empty field | Treated as 0 while typing, and replaced with the minimum when the focus leaves |
| A decimal in an integer field | Rounded to an integer |
| A value put out of range by a saved value or a prompt change | Brought back into range |

#### Button and display

| Control (UI label) | Type | Content and effect |
| --- | --- | --- |
| ↺ Defaults | Small button at the right end of the row | Sets the six fields back to the model's defaults. Hovering shows "Reset to GPT-2 small defaults" (on SmolLM2, "Reset to SmolLM2-135M-Instruct defaults"). Cannot be pressed when they already have the defaults |
| Stops early at `<\|endoftext\|>` | Display only | At the bottom of the Prompt panel, under the tokenization preview. The token that stops generation. On SmolLM2, "`<\|im_end\|>` or `<\|endoftext\|>`" |

#### Low output limit warning

When Max output tokens is below the model's default (GPT-2 20, SmolLM2 128) and could still be raised, the label, the box and the hint turn red, and a red box appears under the settings row, above the input box:

> Max output tokens (1) is below the GPT-2 small default (20). The answer will stop after 1 token, maybe in the middle of a sentence.
> Back to the default (20) · Set it to the maximum (1,015)

| Control (UI label) | Type | Effect |
| --- | --- | --- |
| Back to the default (20) | Link button | Sets Max output tokens to the model's default (or to the maximum, if the prompt leaves less room than the default). The warning disappears |
| Set it to the maximum (1,015) | Link button | Sets Max output tokens to the maximum. The warning disappears |

- The check runs on every keystroke and whenever the prompt changes. It catches a limit that a long prompt lowered earlier (down to 1) and that was never raised again.
- No warning when the value is the default or more, or when it already equals the maximum (a long prompt leaves no room for more).
- It is only a warning: the Start buttons still work.

- The six values are saved per model (`lsd.settings.<model>`).
- The comparison and steering on the Experiment page use the Temperature, Top-k, Top-p and Seed set here (chapter 9; the temperature can be overridden by "Temperature 0" on the Experiment page). Max output tokens there is a separate value.

### 2-8. ⑤ Keyboard

Heading "Keyboard". Four lines list the keys. Nothing can be operated.

| Line | Text |
| --- | --- |
| 1 | → / F11 step into · ↓ / F10 step over |
| 2 | ↑ / Shift+F11 step out · ← back |
| 3 | F8 continue · Esc pause · N next token |
| 4 | A auto step (Step into every 1s) |

The step keys do not work on Home (1-6).

### 2-9. ⑥ GPT-2 vs SmolLM2-Instruct

Heading "GPT-2 vs SmolLM2-Instruct", with "see each part on Network" to the right of it. A table of 7 rows and 3 columns. The column of the chosen model is highlighted. Nothing can be operated.

| Item | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- |
| Training | continues any text | tuned on chats: answers questions |
| Position | wpe vector added to the embedding | RoPE: Q and K rotated by position |
| Normalization | LayerNorm (γ and β) | RMSNorm (γ only) |
| Attention | 12 heads, each with its own K, V | 9 query heads share 3 K/V heads (GQA) |
| MLP | 768 → 3072 → GELU → 768 | gate, up → SiLU(gate) × up → down |
| Biases | in every layer | none |
| Numbers | "2024" can be one token | each digit is its own token |

### 2-10. ⑦ Sample prompts / Sample questions

Six buttons with sample texts. Pressing one replaces the content of the input box with that text (type: button).

| Model | Heading | Right of the heading |
| --- | --- | --- |
| GPT-2 | Sample prompts | the model continues the text |
| SmolLM2 | Sample questions | the model answers |

GPT-2 samples:

1. `The cat sat on the mat. It was`
2. `Once upon a time, there was a`
3. `The capital of France is`
4. `1, 2, 3, 4, 5,`
5. `def fibonacci(n):`
6. `When Mary and John went to the store, John gave a drink to`

SmolLM2 samples:

1. `What is the capital of France?`
2. `Explain photosynthesis in one sentence.`
3. `Write a short poem about the sea.`
4. `What is 12 + 7?`
5. `Give me three tips for studying for an exam.`
6. `Translate "good morning" into French.`

On SmolLM2, "A 135M-parameter model is tiny: it often gets facts and arithmetic wrong. Watching how it reaches a wrong answer is part of the lesson." is shown under the samples.

### 2-11. ⑧ How one token is produced

Heading "How one token is produced", with the number of ops per token ("149 ops" / "395 ops") to the right of it. Four lines of explanation; nothing can be operated. The bold part of each line is in the colour of the op kind (1-7).

| Line | Text (GPT-2) | What changes on SmolLM2 |
| --- | --- | --- |
| 1 (blue) | Embedding: token id → 768 numbers | 576 numbers |
| 2 (red) | Attention × 12 blocks: tokens read from earlier tokens | × 30 blocks, and " (positions via RoPE)" at the end |
| 3 (yellow) | MLP × 12 blocks: each token is processed on its own | × 30 blocks, and " (SwiGLU)" at the end |
| 4 (green) | Logits → sampling: score all 50,257 tokens, pick one | 49,152 tokens |

The op count is: embedding 1 + ops per block × blocks + output 4 (final norm, logits, probabilities, sampling). For GPT-2 that is 1 + 12 × 12 + 4 = 149, and for SmolLM2 1 + 13 × 30 + 4 = 395 (12-2).

### 2-12. Values saved by Home

| Value | Storage key | Scope |
| --- | --- | --- |
| The chosen model | `lsd.model` | One |
| The text in the input box | `lsd.text` | Shared by all models (and with the Experiment page) |
| The prompt format and the system message | `lsd.chat.<model>` | Per model (SmolLM2 only) |
| The five generation settings | `lsd.settings.<model>` | Per model |

The session (generated tokens, the position it is stopped at, breakpoints) is not saved.

---

## 3. Debugger

### 3-1. Purpose and intent

The Debugger runs the computation that makes the model produce one token (149 ops for GPT-2, 395 for SmolLM2) one op at a time, and for the op it is stopped at shows all of the following at once:

- the position within the whole computation (the tree on the left, the op timeline at the bottom, the mini network diagram)
- what the op is (name, formula, explanation)
- the output of the op (heatmap, bar chart, table of candidates) and its individual values (Watch)
- the weights the op used (links to the Weights page)
- the candidates for the next token and their probabilities

### 3-2. When it is shown

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| No session | Heading "No session yet", text "Enter a prompt on the Home page and press “Step from the start”.", and a "Go to Home" button that opens Home |
| A session exists but no op has been computed yet | "Press Step into to start." in the centre |
| A session exists | The layout below |

### 3-3. Layout

```
┌─Toolbar: step buttons | off / changed / steering tags | current position ───────────────┐
├───────────────┬─────────────────────────────────────────┬──────────────────────┤
│ ① Network       │ ② Current op                              │ ③ Watch               │
│ (call stack)    │   Title row (name, block, shape, time, weights) │   Statistics      │
│   Embedding     │   Formula row                             │   selected            │
│ ▾ Block 0       │   Notes (cache, off, steering)            │   Row values (64 at a time) │
│     LayerNorm 1 │ ┌─────────────────────────┬────────────┐ │   weights used        │
│     …           │ │ Body (heatmap, bar chart, │ Where you are │ │   (largest values)  │
│ ▸ Block 1       │ │ table of candidates)      │ (mini diagram)│ │                    │
│   …             │ │ Largest dimensions        │ What happens  │ │                    │
│   Final LN …    │ │                           │ here          │ │                    │
│ Break on op in  │ └─────────────────────────┴────────────┘ │                      │
│ every block     ├─────────────────────────────────────────┼──────────────────────┤
│                 │ ④ Text: token row · answer so far · op timeline │ ⑤ Next-token candidates │
└───────────────┴─────────────────────────────────────────┴──────────────────────┘
```

The step buttons of the debug status bar are not shown on this page (the toolbar has the same commands).

### 3-4. Toolbar

#### Step buttons

| Button (UI label) | Key | Effect | Disabled when |
| --- | --- | --- | --- |
| ▶ Continue | `F8` | Runs to the next breakpoint or to the end of generation. Turns into "❚❚ Pause" while computing | Generation has finished and the run is at the end of its record |
| ❚❚ Pause | `Esc` | Stops the computation at the next op boundary | — |
| ⤵ Step into | `→`, `F11` | Steps one op | Computing; generation has finished and the run is at the end of its record |
| ⤼ Step over | `↓`, `F10` | Inside a block, runs to the first op after that block. Outside a block (embedding and output ops), steps one op | Same as above |
| ⤴ Step out | `↑`, `Shift`+`F11` | Runs to the sampling op of this token. When at sampling, runs to the sampling of the next token | Same as above |
| ◀ Back | `←` | Shows the result of the previous op. Only within the current token | Computing; at the first op of the current token |
| ⏭ Next token | `N` | Computes the rest of this token and stops at the first op (embedding) of the next token | Computing; generation has finished |
| ⏩ Run to end | None | Ignores breakpoints and runs to the end of generation | Computing; generation has finished |
| ⟳ Auto step (1s) | `A` | Presses Step into once a second. Tooltip "Press Step into every second until you stop it, a breakpoint is hit, or the run ends". While on, it turns into "■ Stop auto" | Generation has finished and the run is at the end of its record |
| ⟲ New run | None | Opens Home. The current session stays until a new run is started on Home | — |

#### Step rules

| Rule | Content |
| --- | --- |
| Commands that stop at breakpoints | Continue, Step over, Step out, Next token, auto step, and "Run to breakpoint" on Home |
| Commands that ignore breakpoints | Run to end, "Generate all" on Home, and moving by clicking the tree, the timeline or the mini network diagram |
| Back | Goes back only through the record of the current token's ops. When the run moves on to the next token, the record of the previous token's ops is discarded (the KV cache and the attention weights stay) |
| Step into after going back | Shows the recorded results again. At the end of the record, new ops are computed |
| What stops auto step | Hitting a breakpoint, reaching the end of generation, pressing `A` or `Esc`, or any other step command (which is then run) |

#### Tags

| Tag (UI label) | Shown when | Tooltip |
| --- | --- | --- |
| Switched off: heads 9.6, 9.9, 10.0 | Factors from the Experiment page apply to the run, and all of them are 0 | Parts switched off for this run (Experiment page) |
| Changed: heads 9.6 ×0.5 · MLP of block 5 ×2 | At least one part has a factor other than 0 | Same as above |
| Steering: “Love” − “Hate” ×1 at block 6 | The run was started with "Open in Debugger" on the steering tab of the Experiment page | A direction is added to the residual stream in this run (Experiment page, Steering tab) |

- The list in a tag has the same format as on Home (2-5), except that it is shortened after 4 items of one kind.
- In the steering tag, "“Love” − “Hate”" are the texts of direction A and direction B. When B is empty, it is written "“␣…”". "×1" is the chosen strength (negative values as "×−1").

#### Current position

Shown at the right end of the toolbar.

| State | Display |
| --- | --- |
| Normal | Token #3 of 20 · Block 5 · Op 53 / 149 |
| Computing | "Running…" at the start |
| After generation has finished | "Finished" and the reason at the start |

The "of 20" is the Max output tokens of this run. The block is not shown for ops outside a block.

### 3-5. ① Left: Network (call stack)

Heading "Network (call stack)", with "● = breakpoint" to the right of it.

#### Order of the tree rows

1. Embedding
2. Block 0 to Block 11 (29 on SmolLM2). Each block contains that block's ops (12 on GPT-2, 13 on SmolLM2)
3. Final LayerNorm (Final RMSNorm on SmolLM2), Logits, Probabilities, Sampling

The op names are listed in 12-2.

#### Row marks

| Mark | Meaning |
| --- | --- |
| Circle at the left end | Breakpoint. Pressing it sets it (lit red) or clears it. Tooltip "Toggle breakpoint" |
| ▶ (red) | The op the run is stopped at |
| ✓ | An op computed for this token, or a computed block |
| ▸ / ▾ | A closed block / an open block |
| Thin coloured line at the left of the row | The colour of the op kind (1-7) |
| Faint text | An op not computed yet |
| Highlighted row (closed block) | The current op is inside that block |

#### Clicking a row

| Row | Effect |
| --- | --- |
| An op row | Goes to that op. If it has been computed, its result is shown; if not, the run computes up to it and stops (breakpoints do not stop it) |
| A block row | Opens or closes the block. Does not move the run |

- The block that contains the current op opens automatically. It can be closed with a click.
- Other blocks stay open once opened with a click.

#### Breakpoints

| Row whose circle is pressed | Where the run stops |
| --- | --- |
| An op row | That op of that block |
| A block row | The first op of that block (LayerNorm 1 / RMSNorm 1). Shown as "Block 5 (its first op)" |
| Embedding, final norm, Logits, Probabilities, Sampling rows | That op |

- Breakpoints apply to every token.
- They carry over when a new run is started. They are cleared when the model is switched or the page is reloaded. They are not saved in the browser.

#### Tags on block rows

| Tag | Meaning | Tooltip |
| --- | --- | --- |
| BP N | The number of active breakpoints in that block (including those from "Break on op in every block") | "Breakpoints: Block 5 (its first op) · Softmax". When some are set for every block, " (some are set for every block)" is added at the end |
| OFF N (red) | The number of parts whose factor was changed on the Experiment page, when every change in that block is factor 0 | The list of changed parts. Example "Heads 6, 9 · attention" |
| × N (red) | Same, when a factor other than 0 is included | Example "Heads 3 ×0.5, 5 · MLP ×2" |
| STEER (blue) | In a steering run, the block containing the place where the vector is added (when it is added to block l, the row of block l − 1; for example, adding to block 6 puts it on the row of block 5). Shown only while the block is closed; when it is open, the tag is on the op row inside | "Steering is added here: this output enters block 6" |

#### Tags on op rows

| Tag | On op | Condition | Tooltip |
| --- | --- | --- | --- |
| OFF | Weighted sum of values | Every changed head in that block has factor 0 | Heads 6, 9 are switched off: their columns are 0 |
| × | Weighted sum of values | A head with a factor other than 0 is included | Heads changed: 3 ×0.5, 5 (no factor = switched off) |
| OFF | Attention output projection (Output projection on SmolLM2) | The whole attention output has factor 0 | The attention output of this block is switched off (0) |
| ×0.5 and so on | Same | The whole attention output has a factor other than 0 | The attention output of this block is multiplied by 0.5 |
| OFF | MLP down-projection | The MLP has factor 0 | The MLP of this block is switched off (0) |
| ×2 and so on | Same | The MLP has a factor other than 0 | The MLP output of this block is multiplied by 2 |
| STEER | The "Residual add (MLP)" just before the block where steering is added; "Embedding" when it is added to block 0 | In a steering run | Steering is added here: this output enters block l |

#### Break on op in every block

Under the tree are the heading "Break on op in every block" and toggles.

| Model | Toggles |
| --- | --- |
| GPT-2 | Softmax, MLP up-projection, Residual add (MLP) |
| SmolLM2 | RoPE, Softmax, SwiGLU, Residual add (MLP) |

Turning one on sets a breakpoint on that op in every block. Turning it off clears them.

### 3-6. ② Current op

#### Title row

```
Softmax        Block 5 · shape [12, 9, 9] · 0.3 ms          [h.5.attn.c_attn.weight ↗]
```

| Part | Content |
| --- | --- |
| Op name | Drawn in the colour of the op kind |
| Block N | Only for ops inside a block |
| shape [ … ] | The shape of the output. `[T, 768]` is tokens × dimensions, `[12, T, T]` is heads × looking token × looked-at token, `[50257]` is one value per vocabulary token |
| N ms | Time taken to compute this op (milliseconds) |
| GPU · whole token N ms | Instead of N ms, when the token was computed on the GPU (11-7): the GPU computes all ops of the token at once, so this is the time of the whole token (milliseconds) |
| Weight buttons (right end) | The names of the weights this op uses, with "↗". Pressing one opens that matrix on the Weights page. Not shown for ops that use no weights |

#### Formula row

Under the title, the formula of the op is shown with English symbols (example: `A = softmax(S) per row`). The formulas of all ops are in 12-2. Ops whose formula can be rewritten have a **✎ Edit formula** button at the right end (3-13).

#### Notes

Above the body, these notes are shown depending on the condition.

| Note | Condition | Text |
| --- | --- | --- |
| Cache | From the second token on | Grey rows (0–8) are **reused from the cache**: they were computed for earlier tokens and never change. Only the rows below the green line are computed now. (For attention ops the end is ", using the cached keys of every earlier token (the KV cache).") |
| Heads off (red) | On Weighted sum of values, when every changed head of that block has factor 0 | **Switched off:** heads 6, 9 of block 9. Their columns (64 each) are replaced by 0 here, so they add nothing through the output projection. The attention pattern (Softmax) was still computed and can be looked at. |
| Head factors (red) | On Weighted sum of values, when a head with a factor other than 0 is included | **Changed:** head 6 ×0.5, head 9 (off) of block 9. Each head's 64 columns are multiplied by its factor here (0 = replaced by 0), so it adds that much more or less through the output projection. The attention pattern (Softmax) is unchanged. |
| Part off (red) | On the attention output projection or the MLP down-projection, with factor 0 | **Switched off:** this output is replaced by 0, so the attention of block 3 adds nothing to the residual stream (its bias is dropped too). The values before it were computed as usual. ("(its bias is dropped too)" only on GPT-2) |
| Part factor (red) | Same, with a factor other than 0 | **Changed:** this output is multiplied by 2 (its bias too), so the MLP of block 3 adds more than usual to the residual stream. The values before it were computed as usual. (For a negative factor "its contribution with the sign turned around"; for 0 to 1 "less than usual") |
| Steering | On the op where steering is added (the op with the STEER tag) | **Steering:** ×1 the vector “Love” − “Hate” was added to every row of this output except the first (row 0), for the prompt and for every generated token. The sum is what block 6 reads. The values before it were computed as usual. |

#### Body: row view

Shown for ops whose output is a "tokens × dimensions" matrix (embedding, norms, projections, activations, residual adds and so on).

| Element | Content |
| --- | --- |
| Heatmap | One row per token, one column per dimension. Row labels on the left in the form "␣cat 3" (token and position). Actions as in 1-8 |
| Column headings | Q, K, V projection: Q / K / V (768 columns each on GPT-2; on SmolLM2 Q 576 columns, K and V 192 each). RoPE: Q (rotated) / K (rotated). Weighted sum of values: H0 to H11 (64 columns each). Gate and up projections: gate / up (1,536 columns each) |
| Cached rows | Reused rows are grey, with a green line at the border with rows computed this time |
| Colour note | Under the table, "Blue = negative, red = positive, scaled to the 99th percentile of \|value\|. Wide rows are squeezed: each pixel shows its largest value." |
| Largest dimensions | Under the table. Heading "Largest dimensions for “ Paris” (row 9)". Shows the 10 columns with the largest absolute values in the selected row as chips in the form "#447 12.35" |
| Most active neurons | For MLP up-projection, GELU activation, Gate and up projections and SwiGLU, this heading replaces the one above, and the 10 columns with the largest values (not absolute) are shown |

Pressing a chip selects the cell in that column and shows it in the Watch.

#### Body: attention view (Attention scores and Softmax)

| Control (UI label) | Type | Effect |
| --- | --- | --- |
| Head 0 … Head 11 (the buttons show H0 to H11; H0 to H8 on SmolLM2) | Choice buttons | Shows the table of that head. Default H0 |
| All heads | Choice button | Shows small tables of all heads side by side. Clicking a small table switches to that head |

- On SmolLM2 the head buttons have frames in the colour of their GQA group, and the tooltip "Query head 4 reads key/value head 1". Above the table, "Grouped-query attention: 9 query heads share 3 key/value heads. Buttons with the same colour use the same K and V. Head 4 reads K/V head 1." is shown.
- The button of a head with factor 0 on the Experiment page is grey, with " · switched off: its pattern is computed, its output is replaced by 0" at the end of the tooltip. When chosen, "Head 6 is switched off in this run: this pattern is computed as usual, but the head's output is replaced by 0 in “Weighted sum of values”." is shown above the table.
- The button of a head with a factor other than 0 has " · its output is multiplied by 0.5" at the end of the tooltip. When chosen, "Head 6 is changed in this run: this pattern is computed as usual, and the head's output is multiplied by 0.5 in “Weighted sum of values”." is shown.

| Table element | Content |
| --- | --- |
| Rows | The token that is looking |
| Columns | The token being looked at (same order as the rows) |
| Upper right triangle | Future positions. Masked and not drawn |
| Colour | Attention scores: red (positive) and blue (negative). Softmax: black (0) to red (1) |
| Numbers in cells | When cells are large enough. Softmax values drop the leading 0, as in ".85" |
| Cache | From the second token on, reused rows are grey. Only the bottom row is computed this time |
| Note under the table | "Row = token that is looking, column = token being looked at (same order). Upper right is the future and is masked." |

#### Body: logits view

Heading "Highest scores out of 50,257" (49,152 on SmolLM2). The 20 tokens with the highest scores are shown as green horizontal bars. The number to the right of each bar is the logit (raw score). Bar lengths run from the score of the 20th token (length 0) to the score of the 1st (full length).

#### Body: probabilities and sampling view

| Element | Content |
| --- | --- |
| Heading (temperature 0) | Temperature 0: greedy, the top token is taken |
| Heading (otherwise) | Temperature 0.8 · top-k 40 · top-p 0.95 → 23 candidates kept |
| Random draw (sampling only) | "random draw r = 0.4171" to the right of the heading |
| Draw bar | Under the heading, "Draw bar": the 0–100% band split into one share per kept candidate, in rank order (the order the sampler walks them), each as wide as its probability after the sampling settings. A share wide enough shows its token; hover a share for its rank, probability and interval (for example "#4 ␣a · p 7.91% · 58.93%–66.84%"). With more than 20 kept candidates, the first 19 stay single and the rest are merged into a striped "N other candidates" share, except the chosen candidate, which keeps its own place and width. Probabilities op: the band only, with "The N kept candidates share the 0–100% band in rank order, each as wide as its probability. The Sampling op then draws r and takes the share r falls in." Sampling op: a yellow line marked r at the draw, the chosen share in green, and "r = 0.6011 (60.11%) falls in the share of ␣a (rank 4): 58.93%–66.84%". Temperature 0: one full share and no line, with "Temperature 0: there is no draw. The candidate with the highest probability is taken." The values are the ones the run used; nothing is drawn again |
| Table | The top 20 tokens. Columns below |
| Chosen token (sampling only) | Under the table, "Chosen: ␣Paris (id 6342). It is the first token whose cumulative probability passes r." |

| Column (UI label) | Content |
| --- | --- |
| token | The candidate token. On sampling, the chosen token has ▶ and is highlighted in green |
| probability after sampling settings | A bar of the probability after temperature, Top-k and Top-p. Its length is relative to the first token |
| p | The same probability (%) |
| T=1 | The probability at temperature 1 without Top-k and Top-p (%) |
| cum. | The sum of probabilities from the top (%). "–" for candidates below the number kept |

Rows of candidates dropped by Top-k or Top-p are drawn faint.

#### Body: RoPE angle table (only the RoPE op on SmolLM2)

A second table is shown under the body table.

| Element | Content |
| --- | --- |
| Heading | Rotation per position: cos θ for each of the 32 dimension pairs |
| Right of the heading | `θ = position / 100,000^(2i/64)` |
| Rows | Positions (tokens) |
| Columns | Dimension pair i (0 to 31) |
| Colour | cos θ (−1 to 1, blue to red) |
| Note | Left columns (small i) turn fast: their colour changes from row to row. Right columns barely turn. The same angles are used in every block and every head; only the position matters. |

### 3-7. Right of ②: Where you are and What happens here

The column to the right of the body shows these two, top to bottom.

| Element | Content |
| --- | --- |
| Where you are | The mini network diagram (1-9) |
| What happens here | An explanation of the current op. For ops whose matrix is "tokens × dimensions", it ends with "**Rows** are tokens, **columns** are dimensions. Click a cell to inspect it in the Watch panel.". The explanations differ by model (12-2) |

### 3-8. ③ Right: Watch

Heading "Watch". Shows the value of the cell chosen in the centre table and the values around it, in this order from the top.

| Section | Display (example) | Content |
| --- | --- | --- |
| Op and statistics | `h.5.softmax [12, 9, 9]` / `mean 0.111 · std 0.215` / `min 0.000 · max 1.000` | The internal name of the op (`h.<block>.<op>` on GPT-2, `layers.<block>.<op>` on SmolLM2, `embed`, `ln_f` and so on outside blocks), the shape, and the mean, standard deviation, minimum and maximum of the whole output (excluding −∞) |
| selected | `[3, 8]` / "token “ It” · value 0.41235" | The position of the chosen cell (`[head, row, col]` for attention), the token of the row, and the value (5 decimal places). For attention on SmolLM2 also "query head 4 reads key/value head 1" |
| Row values | "row 8", "0–63 of 768" | The values of the chosen row, 64 at a time, each with its column number. Background red for positive, blue for negative. The chosen column has a white frame |
| ◀ prev / next ▶ | ◀ prev / next ▶ | Buttons. Move to the previous or next 64 values. Tooltips "Previous 64 values" and "Next 64 values" |
| weights used | `h.5.attn.c_attn.weight [768, 2304]` | The names and shapes of the weights and biases of this op. Pressing a name opens that matrix on the Weights page |
| largest values | "token id: value" | Only when the output is one-dimensional (logits, probabilities, sampling): the top 24 values instead of the row values |

Choosing a cell in the centre table, or pressing a chip under "Largest dimensions", automatically shows the page of 64 values that contains that column.

### 3-9. ④ Bottom: Text

#### Heading row

| Element | Content |
| --- | --- |
| Text | Heading |
| Role legend | In chat template runs |
| Generation settings | "temperature 0.8 · top-k 40 · top-p 0.95 · seed 42": the values used in this run. When Top-k is 0, "top-k off" |

#### Token row

| Element | Content |
| --- | --- |
| Chips | The prompt and generated tokens (1-10). Generated tokens have a green frame. Three rows of chips are shown; with more, scroll. It follows new tokens while the bottom is visible |
| "? next" chip | At the end while generation has not finished |
| Pressing a chip | Selects that token's row in the centre table and switches the Watch and "Largest dimensions" to that row. The chosen row is kept as the run steps on (if the number of rows changes, it moves to the bottom row) |

#### Answer so far (in chat template runs, after at least one token has been generated)

Heading "▸ Answer so far". Folded at first, because the chips above show the same tokens. Press the heading to open or fold it; the choice is kept until the app is reloaded. When open: the generated answer as text, without special tokens. It scrolls when taller than about 5 lines. While the bottom is visible, it scrolls to the bottom automatically as tokens are added.

#### Op timeline

| Element | Content |
| --- | --- |
| Heading | "Ops of this token (149)" |
| Legend | blue embedding · red attention · yellow MLP · green output · click to jump |
| Bars | One bar per op. The embedding is on the left, sampling on the right. Colour by op kind |
| Bar height | Embedding and output ops are tallest, Softmax, GELU, SwiGLU and RoPE are medium, all others are short |
| Current op | Highlighted |
| Ops not computed yet | Drawn faint |
| Breakpoints | Marked |
| Hovering | Number and name in the form "53. Block 4 · Softmax" |
| Clicking | Goes to that op (computing up to it if needed; breakpoints do not stop it) |

### 3-10. ⑤ Bottom right: Next-token candidates

| State | Heading | Content |
| --- | --- | --- |
| At the probabilities or sampling op | Next-token candidates | The candidates for the current token |
| At another op, after at least one token has been generated | Last sampled token (#2) | The candidates when the previous token was chosen |
| No token generated yet | Next-token candidates | "Shown when the first token is sampled (op 149)." |

| Element | Content |
| --- | --- |
| Rows | The top 8 tokens, with bars and probabilities (%) |
| Chosen token | Highlighted |
| Right of the heading | "40 kept": the number of candidates left after Top-k and Top-p |
| Bar colour | Dark green for kept candidates, light green for dropped ones |

#### Comparison column (runs started from the Experiment page)

| Kind of run | Right of the heading | Left number | Grey number on the right (tooltip) |
| --- | --- | --- | --- |
| Switch off or scale parts | T=1 · parts off / unmodified | The probability in the model with factors applied (temperature 1) | The probability in the unmodified model, with the same text so far ("Probability in the unmodified model, same text so far") |
| Steering | T=1 · steered / strength 0 | The probability with steering (temperature 1) | The probability at strength 0 ("Probability without steering (strength 0), same text so far") |

When the generated text starts to differ from the text it is compared with (the unmodified model, or strength 0), the right column is removed and this text is shown:

| Kind of run | Text |
| --- | --- |
| Switch off or scale parts | The text now differs from the unmodified model's answer, so the two are no longer compared here. |
| Steering | The text now differs from the strength 0 text, so the two are no longer compared here. |

#### Special tokens in the candidates

A special token such as `<|endoftext|>`, `<|im_start|>` or `<|im_end|>` keeps its raw text and gets a dotted purple frame and a small label under it: "end of text", "message start", "end of message", or "special token" for any other token the model defines as special (for example `<file_sep>`). Hovering over it, or reaching it with Tab, shows its ID and what it means, for example "<|im_end|> · ID 2 · end of message. Ends one message in a chat. If the model picks it next, generation stops." The same frame and label are used in the sampling table of the current op, in the logits list and in the Experiment top-5 tables.

### 3-11. KV cache display

| Token | Rows computed | Display |
| --- | --- | --- |
| First token | All prompt tokens | Every row is computed this time |
| Second token on | Only the row of the new token | Rows of earlier tokens are grey, with a green line at the border, and the heatmap tooltip shows " · cached" / " · new". In attention tables only the bottom row is new |

Rows of earlier tokens (the keys and values of each block, the residual stream and so on) are not recomputed. From the second token on, ops take less time than for the first token.

### 3-12. Body and shape of each op (GPT-2)

| Op | Body | Shape (T is the number of tokens) |
| --- | --- | --- |
| Embedding | Row view | [T, 768] |
| LayerNorm 1 | Row view | [T, 768] |
| Q, K, V projection | Row view (Q / K / V) | [T, 2304] |
| Attention scores | Attention view | [12, T, T] |
| Softmax | Attention view | [12, T, T] |
| Weighted sum of values | Row view (H0 to H11) | [T, 768] |
| Attention output projection | Row view | [T, 768] |
| Residual add (attention) | Row view | [T, 768] |
| LayerNorm 2 | Row view | [T, 768] |
| MLP up-projection | Row view (Most active neurons) | [T, 3072] |
| GELU activation | Row view (Most active neurons) | [T, 3072] |
| MLP down-projection | Row view | [T, 768] |
| Residual add (MLP) | Row view | [T, 768] |
| Final LayerNorm | Row view | [T, 768] |
| Logits | Logits view | [50257] |
| Probabilities | Probabilities view (with the draw bar, no draw yet) | [50257] |
| Sampling | Probabilities view (with the draw bar and its r line, the random draw and the chosen token) | [50257] |

The shapes for SmolLM2 are in 12-2.

---

### 3-13. Editing a formula

Every op whose formula can be rewritten has a **✎ Edit formula** button at the right end of the formula row. Pressing it opens a panel under the formula; pressing **✕ Close** closes it. The button is greyed out while the run is moving.

#### What can be edited

The formula is computed for **each value separately** (element-wise), so the result always has the shape of the original output and everything after the op still works. Matrix products, the attention output (Weighted sum of values), Probabilities and Sampling cannot be edited. The weights themselves are never changed.

| Op | Names | Original formula | Variants |
| --- | --- | --- | --- |
| Embedding (GPT-2 only) | t (token embedding), p (position embedding) | `t + p` | No position, Position only, Half the position, Position × α (slider) |
| LayerNorm 1, 2 and final (RMSNorm on SmolLM2) | x (input), n (normalised, before γ and β), g (γ), b (β, GPT-2 only) | `n * g + b` (SmolLM2 `n * g`) | No normalisation, No γ and β (No γ) |
| Q, K, V projection, Attention output projection, MLP up-projection, gate/up, MLP down-projection | y (output, bias included), b (bias, GPT-2 only) | `y` | No bias (GPT-2), × 0.5, × 2 (SmolLM2), 0 (switch off) |
| RoPE (SmolLM2) | p (position), i (dimension pair), d (head size); the result is the angle θ | `p / 100000^(2 * i / d)` | No rotation, Base 10,000, Base 1,000,000, Position × α (slider) |
| Attention scores | s (Q·K/√d), d (head size) | `s` | No ÷√d, ÷ d (÷√d twice), ÷ c instead of ÷√d (slider, c 1–64; c = 8 gives the original for a head size of 64), Sharper (× 2), Flatter (× 0.5). Masked cells stay −∞ |
| Softmax | s (score); the formula is what goes inside softmax( … ) | `s` | Temperature 2, Temperature 0.5, Same weight everywhere, Largest only |
| Residual add (attention) | x (residual stream), a (attention output) | `x + a` | Half the attention, No residual, Skip attention, Attention × 2, Mix with α and β (sliders) |
| GELU (GPT-2) | u (value before GELU) | `gelu(u)` | ReLU, No non-linearity, tanh, SiLU |
| SwiGLU (SmolLM2) | g (gate), u (up) | `silu(g) * u` | No gate, ReLU gate, SiLU(u) only |
| Residual add (MLP) | x (residual stream), m (MLP output) | `x + m` | Half the MLP, No residual, Skip the MLP, MLP × 2, Mix with α and β (sliders) |
| Logits | z (score of each token) | `z` | ÷ 2, × 2 |

#### Panel

| Part | Content |
| --- | --- |
| Variants | **Original formula** and the variants of the op. Pressing one puts its formula in the box (it is applied only with the Apply button). Hovering over one shows its formula. When the number on the button is not the one in the formula (Temperature 0.5 gives `s * 2`, because dividing by 0.5 is the same as multiplying by 2), the hover text and a line under the formula box say why |
| Sliders | Shown under the variants for a variant with a slider (α, β, c). Moving one writes its value into the formula box; the formula is still applied only with Apply |
| Formula box | `g =` and so on on the left, the right-hand side in the box. At most 120 characters |
| Check line | Green "OK: this formula can be used." or a red message with the character position, the formula repeated with the wrong character marked |
| Not typed | Characters other than digits, small letters, `+ - * / ^ ( ) ,`, the decimal point and spaces are not typed; an amber line names them. Capital letters become small letters |
| Names | The names of this op with their meaning |
| Functions | `relu gelu silu sigmoid tanh exp log sqrt abs sin cos min max clip pi` (`min`/`max` take 2 values, `clip(x, lo, hi)` 3) |
| Where | For ops inside a block: This block (N) or All blocks |
| These blocks / Heads (v1.1) | **These blocks**: a list of blocks such as `0-3, 7` (numbers and ranges separated by commas; one block is the same as This block, every block the same as All blocks). **Heads** (Attention scores and Softmax only): the query heads that use the edited formula, such as `0, 3`; empty = every head. A wrong list is shown in red and the buttons cannot be pressed. Edits of the same op cannot share a block, whatever their heads |
| ▶ Apply and run from the start | Puts the edited formula in the **Modified formulas** list, switched on (an entry for the same op and place is replaced), and runs the same prompt and settings again from the first token with every switched-on edit; it stops at this op of the first token. Breakpoints and Experiment changes of the run are kept. Refused with a red line under the buttons when 6 edits are on already, or when a switched-on edit changes the same op in an overlapping place (for example All blocks and Block 5): switch that one off first. Applying the original formula is the same as Back to the original formula |
| ＋ Apply only | Puts the edited formula in the list, switched on, the same way, but does not run again: the row is marked "not applied yet" and the panel says "In the list, not applied yet: …". Add up to 6 edits this way and press **▶ Apply and run from the start** in the list once. Same limits and refusals as Apply. With the original formula, it switches this op's edit off in the list |
| ▶ Apply from here | Puts the edited formula in the list, switched on, the same way, and keeps this run: every op computed from now on uses the switched-on formulas (see "Applying mid-run" below). Same limits and refusals as Apply. Greyed out while the run is computing and after it has ended (its tooltip then says to run again from the start). With the original formula, it switches this op's edit off from here |
| ↺ Back to the original formula | Switches off the edit that changes this op here (it stays in the list) and runs again from the start; the other edits stay on (only when this op is edited) |

Refused formulas: empty, too long, unknown name or function, a function without brackets or with the wrong number of values, brackets that do not match, two values without an operator, badly written numbers, more than 80 parts or 24 levels of brackets. The formula is read by the app's own parser; no JavaScript is run.

#### Several edits at once

Up to **6 edits** can be on at the same time; an edit of All blocks counts as one. The list **✎ Modified formulas** is always shown under the toolbar while it has an entry (it stays when the page changes; a new run from Home or Experiment switches every entry off, and loading another model empties it). The rows are in two columns (one column on narrow pages); a long formula scrolls sideways in its column.

| Part | Display and action |
| --- | --- |
| Heading | **✎ Modified formulas**, **N / 6 on**, and while the list differs from this run, the amber line "Not applied yet: this run still uses the formulas before your changes. Apply to run again from the start." |
| Folded to one line | While every entry is off and this run uses the original formulas, only the line **▸ ✎ Modified formulas**, **0 / 6 on** and "All edits are off: this run uses the original formulas." is shown, so the current op gets more height. Press the heading to open the list with its buttons, and again (**▾**) to fold it. A new run folds it again. It is always open while an entry is on or this run uses an edit or used one earlier (its texts stay in view) |
| ▶ Apply and run from the start | Runs again from the first token with the switched-on entries and stops at the first edited op. Greyed out while nothing is pending |
| ▶ Apply from here | Uses the switched-on entries in this run from the next op computed, without running again. Greyed out while nothing is pending, while the run computes, and after it has ended |
| ↺ Switch all off and run | Switches every entry off (they stay in the list) and runs again from the start with the original formulas |
| A row | ON/OFF checkbox, op name · where (Block N, All blocks, nothing outside the blocks), original formula → edited formula (orange), "not applied yet" when the row differs from this run, ✎ (edit the formula in the row: Enter or Keep, Esc or Cancel; the original formula itself is refused) and ✕ (delete). A switched-off row is dimmed and keeps its formula. Where shows a block list as "Blocks 0–3, 7" and heads as "· heads 0, 3". The formulas are typeset for reading (names in italics, · for ×, a fraction bar for /, √ with a bar, raised exponents); the tooltip shows them as typed |
| Switching a row on | Refused with a red line under the row when 6 entries are on already ("At most 6 edits can be on at the same time. Switch one off first.") or when another switched-on entry changes the same op in an overlapping place ("This op is already changed by another edit that is on (…). Switch that one off first."). The current settings stay as they are |

Switching, editing and deleting rows changes only the list; the run changes when **▶ Apply and run from the start** is pressed. The edits do not depend on each other's order: each op uses its own formula, and an op changed by one edit feeds the next op as usual. The Original column, text and difference always compare with the model with no edit at all.

#### Applying mid-run

**▶ Apply from here** (in the panel or in the list) changes the formulas of the run under way instead of starting again. The first op computed after the press is the first one with the new formulas: an op still ahead in the current token uses them in this token, an op already passed uses them from the next token. The steps already computed stay as they were, and so do the keys and values cached for earlier tokens (attention of later tokens still reads them), so the result can differ from **▶ Apply and run from the start** with the same formulas. Stepping back with ◀ Back shows the stored steps: the change applies from the first op not computed yet.

| Place | Display |
| --- | --- |
| Modified formulas (under the list) | One amber line per change: "⇢ Changed mid-run: N edits on from Token #T · Block B · Op." ("all edits off" when every edit was switched off), then "The steps computed before it, and the keys and values cached for earlier tokens, keep the formulas they were computed with: the result can differ from a run from the start." |
| First change of a run | The original model is brought up to the current step first (it computes the tokens so far): the list shows "Preparing the original model for comparison (computing the tokens so far)…" and the buttons are greyed out until it is done. From then on the comparison (Edited / Original / Difference, Original column, both texts) works as in a run edited from the start; the steps before the change are the same in both |
| A step computed before the change | The formula box shows the formula the step was computed with, and the amber line "This step was computed before the formulas were changed mid-run: it shows the formula it was computed with." when the op has another formula now |
| Status bar | **✎ Modified** with "(from Token #T · Block B · Op)" for the last change |
| GPU picked | A token being computed on the GPU cannot change in the middle: that token keeps the GPU's results, the change starts at the next token, and the run continues on the CPU. The change line adds "That token was computed on the GPU, so the change starts at the next token, on the CPU." |
| Logs | session: "Formulas changed mid-run: N edited, from token #T op K" with the formulas and the device |

#### During an edited run

| Place | Display |
| --- | --- |
| Modified formulas (under the toolbar) | See "Several edits at once" above. Under the list, two texts: Edited (this run) and Original (the unedited model's own text from the same prompt and seed, computed in the background, "(computing…)" until done). Tokens from the first difference on are marked in orange, with "The texts differ from token #N." or "Same text so far." |
| Title row | An orange **Edited** badge on the edited op |
| Formula row | The original formula struck through, the edited formula under it in orange |
| Above the body | **Show: Edited / Original / Difference** and "Compared with the original formula: largest change …, mean change … (…% of the original size)." or "Same values as with the original formula." The original model runs in lockstep on the same tokens, so every op can be compared. Difference is edited − original (not for Probabilities and Sampling) |
| Network (call stack) | An orange **EDIT** tag on the edited op, and a small orange bar on every op (and block row) whose output differs from the original; its tooltip gives the size of the change |
| Next-token candidates | T=1 · edited / original: the right column is the probability with the original formula on the same text |
| Bottom status bar | **✎ Modified** (with **×N** when N edits are on) and each edit as where · op name · edited formula, separated by `\|` (orange), next to the run’s settings; the tooltip lists them one per line. The log records the run as "New run (Modified: N formula(s) edited)" with the edits. While the list differs from the run, also **✎ N on, not applied yet** (yellow), and under the list "This run uses the original formulas. N edits are on but not applied yet: …" when the run has no edit. After **✎ Modified** the page says whether it uses the edited run: "used on this page" (green) on Debugger, Network, 2D, 3D and Analysis; "a new run from Home uses the original formulas" on Home; "not used here (the What if tab has its own list)" on Experiment; "the weights do not change" on Weights |
| Top bar, GPU picked | **GPU set: CPU while a formula is edited** (yellow). An edited formula is computed on the CPU only; the banner says so too. Back to the original formula, the GPU is used again |
| Experiment page | "Formula edits from the Debugger are not applied here: Experiment always uses the original formulas (the What if tab has its own list of edits)." at the right of the tabs (not on the What if tab, 9-29) |

If the formula gives NaN or ±∞ anywhere, the run stops and the status says "The edited formula gave a value that is not a number (NaN or ∞) at block N op".

Only this run’s calculation changes: the weights stay the same, so an edited run is not a model retrained with the new formula (the banner and the panel say so).

## 4. Network

### 4-1. Purpose and intent

The Network page shows the structure of the model as diagrams.

- "Whole model" on the left lists the parts from embedding to sampling, top to bottom, with the parameter count of each part and the progress of the computation.
- "Block l in detail" on the right draws the inside of one block (normalization, Q/K/V, heads, scores, Softmax, Attention × Value, output projection, residual adds, MLP).
- The op the Debugger is stopped at is shown as a filled box in the diagram.

### 4-2. When it is shown

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| No session | Shows the structure and parameter counts. No box is filled, and no token count is shown |
| A session exists | The box of the current op is filled, and the progress of the computation is shown in colour |

The step keys (1-6) work.

### 4-3. Layout

```
┌ Toolbar: Total … parameters · … blocks · … dims · … heads · vocabulary … · context …   [Follow debugger] ┐
├──────────────────────────────┬───────────────────────────────────────────────┤
│ Left: Whole model             │ Right: Block l in detail                       │
│   Token sequence              │   Block diagram (GPT-2 or SmolLM2)             │
│   wte · token embedding       │                                               │
│   wpe · position embedding    │                                               │
│   Attention MLP per block     │                                               │
│   Block 0 [■][■] 7.09M        │                                               │
│   …                           │   Legend                                      │
│   ln_f · final LayerNorm      │   Changed parts note (when changed in Experiment) │
│   Logits (reuses wte)         │                                               │
│   Sampling                    │                                               │
└──────────────────────────────┴───────────────────────────────────────────────┘
```

### 4-4. Toolbar

| Control (UI label) | Type | Default | Content and effect |
| --- | --- | --- | --- |
| Total 124,439,808 parameters · 12 blocks · 768 dims · 12 heads · vocabulary 50,257 · context 1,024 | Display only | — | The size of the model. On SmolLM2, "Total 134,515,008 parameters · 30 blocks · 576 dims · 9 heads (3 key/value heads, GQA) · vocabulary 49,152 · context 8,192" |
| Follow debugger | Toggle | On | When on, the detail diagram on the right shows the block the Debugger is in. Choosing a block on the left turns it off. Tooltip "Show the block the debugger is in" |

### 4-5. Left: Whole model

Heading "Whole model", with "parameters" to the right of it.

#### Rows

| Row (UI label) | Shape | Parameters | Effect of pressing |
| --- | --- | --- | --- |
| Token sequence | [T] (the real token count when there is a session) | — | None |
| wte · token embedding (SmolLM2: embed_tokens · token embedding) | 50257×768 (SmolLM2: 49152×576) | 38.60M (SmolLM2: 28.31M) | Opens that matrix on the Weights page |
| wpe · position embedding (GPT-2 only) | 1024×768 | 0.79M | Opens it on the Weights page |
| no position embedding · RoPE in attention (SmolLM2 only) | — | 0 | None |
| Heading row: Attention / MLP / per block | — | — | None |
| Block 0 to Block 11 (29 on SmolLM2) | — | Per block (7.09M on GPT-2) | Switches the detail diagram on the right to that block and turns "Follow debugger" off |
| ln_f · final LayerNorm (SmolLM2: norm · final RMSNorm) | 768×2 (SmolLM2: 576) | 1,536 (SmolLM2: 576) | Opens it on the Weights page |
| Logits (reuses wte) (SmolLM2: Logits (reuses embed_tokens)) | 768×50257 | 0 (shared) | Opens the embedding matrix on the Weights page |
| Sampling | temperature · top-k · top-p | — | None |

Parameter counts of 10,000 or more are shown in millions with 2 decimal places (example "7.09M"); smaller counts are shown as they are (example "1,536"). "0 (shared)" means the output matrix is the same as the embedding matrix (weight tying).

#### Block rows

```
Block 5   [■red■] [■yellow■]   7.09M
```

| Element | Content |
| --- | --- |
| Colour of the block number | Green when computed, bright white while being computed, grey when not computed yet |
| Left band (attention) | Red. Dark red for computed blocks and the current block, light red for blocks not computed yet |
| Right band (MLP) | Yellow. Dark yellow for computed blocks and for the current block when the run is on the MLP side; light yellow otherwise |
| Grey stripes on a band | A part whose factor was changed on the Experiment page: heads or the whole attention output on the attention side, the MLP on the MLP side |
| Number on the right | The parameter count of that block |
| Highlighted row | The block shown in the detail diagram on the right |

Tooltips when hovering over a grey band:

| Condition | Tooltip |
| --- | --- |
| The whole attention output has factor 0 | attention switched off |
| The whole attention output has a factor other than 0 | attention multiplied by 0.5 |
| Every changed head has factor 0 | heads 6, 9 switched off |
| A head with a factor other than 0 is included | heads 3 ×0.5, 6 changed |
| The MLP has factor 0 | MLP switched off |
| The MLP has a factor other than 0 | MLP multiplied by 2 |

### 4-6. Right: Block l in detail

| Element | Display |
| --- | --- |
| Heading | Block 5 in detail (with " (following the debugger)" at the end while following) |
| Right of the heading | 7,087,872 parameters · click a box to see its weights |

#### GPT-2 block diagram

```
residual stream x [T, 768]
 ┃
 ┣━[LN1 γ, β 768 each]→[Q K V projection 768 → 2304]→ [0][1][2][3][4][5]
 ┃                                                   [6][7][8][9][10][11]
 ┃                                                    12 heads × 64
 ┃                       [Scores QKᵀ/√64]→[Softmax → probs (sum 1)]→[Attention × Value weighted V]
 ┃                                                                   ↓
 ┃                                                         [Output projection 768 → 768]
 ⊕←───────────────────────────────────────────────────────────────┘
 ┣━[LN2 γ, β 768 each]→[MLP up (fc) 768 → 3072]→[GELU 3072 neurons]
 ┃                                                  ↓
 ┃                                        [MLP down (proj) 3072 → 768]
 ⊕←─────────────────────────────────────────────┘
```

| Box (text in the diagram) | Kind colour | Small text below | Corresponding op | Effect of pressing |
| --- | --- | --- | --- | --- |
| residual stream x [T, 768] | Blue vertical line | — | — | None |
| LN1 | Red | γ, β 768 each | LayerNorm 1 | Opens `h.l.ln_1.weight` on the Weights page |
| Q K V projection | Red | 768 → 2304 · 1.77M | Q, K, V projection | Opens `h.l.attn.c_attn.weight` |
| Squares 0 to 11 | Red | 12 heads × 64 | Filled during Attention scores and Softmax | None |
| Scores | Red | QKᵀ/√64 | Attention scores | None |
| Softmax | Red (light red fill, thick frame, dotted surround) | → probs (sum 1) | Softmax | None |
| Attention × Value | Red | weighted V | Weighted sum of values | None |
| Output projection | Red | 768 → 768 · 0.59M | Attention output projection | Opens `h.l.attn.c_proj.weight` |
| ⊕ (upper) | Blue circle | — | Residual add (attention) | None |
| LN2 | Yellow | γ, β 768 each | LayerNorm 2 | Opens `h.l.ln_2.weight` |
| MLP up (fc) | Yellow | 768 → 3072 · 2.36M | MLP up-projection | Opens `h.l.mlp.c_fc.weight` |
| GELU | Yellow | 3072 neurons | GELU activation | None |
| MLP down (proj) | Yellow | 3072 → 768 · 2.36M | MLP down-projection | Opens `h.l.mlp.c_proj.weight` |
| ⊕ (lower) | Blue circle | — | Residual add (MLP) | None |

Legend: "Filled box = the op the debugger is stopped at. Attention mixes tokens; the MLP works on each token separately."

#### SmolLM2 block diagram

The differences from the GPT-2 diagram:

| Box (text in the diagram) | Colour | Small text below | Corresponding op | Effect of pressing |
| --- | --- | --- | --- | --- |
| RMSNorm 1 | Purple | γ 576 · no β | RMSNorm 1 | Opens `layers.l.input_layernorm.weight` |
| Q 576→576 | Red | Parameter count | Q, K, V projection | Opens `q_proj` |
| K 576→192 | Red | Parameter count | Q, K, V projection | Opens `k_proj` |
| V 576→192 | Red | Parameter count | Q, K, V projection | Opens `v_proj` |
| RoPE | Purple | rotate Q and K | RoPE | None |
| Head groups (3) | Red, yellow and blue dotted frames | Each group has 3 query heads such as Q0 to Q2 and a shared K/V head such as "K0 · V0" | Filled during Attention scores and Softmax | None |
| Text under the groups | Red | 9 query heads × 64 · 3 per K/V head (GQA) | — | — |
| Scores / Softmax / Attention × Value | Red | Same as GPT-2 | Same | None |
| Output (o_proj) | Red | 576 → 576 · parameter count | Output projection | Opens `o_proj` |
| RMSNorm 2 | Purple | γ 576 · no β | RMSNorm 2 | Opens `post_attention_layernorm` |
| gate 576→1536 | Yellow | Parameter count | Gate and up projections | Opens `gate_proj` |
| up 576→1536 | Yellow | Parameter count | Gate and up projections | Opens `up_proj` |
| SwiGLU | Purple | SiLU(gate) × up | SwiGLU | None |
| MLP down | Yellow | 1536 → 576 · parameter count | MLP down projection | Opens `down_proj` |

Legend (2 lines): "Purple = parts GPT-2 does not have (RMSNorm, RoPE, SwiGLU). No biases anywhere. Filled box = the op the debugger is stopped at." and "Attention mixes tokens; the MLP works on each token separately."

#### Box states

| State | Appearance |
| --- | --- |
| The Debugger is at this op of this block | The box is filled with its kind colour |
| Otherwise | A dark background with a frame in the kind colour |
| The diagram's block differs from the Debugger's block | Nothing is filled |

#### Parts whose factor was changed on the Experiment page

| Part | Appearance in the diagram (the same for factor 0 and other factors) |
| --- | --- |
| Head | A grey square with a red × |
| Whole attention output | The output projection box gets a grey dotted frame and a red "OFF" at its top right |
| MLP | The MLP down box gets a grey dotted frame and a red "OFF" at its top right |

Under the diagram, the changed parts of the block shown are described:

| Condition | Text |
| --- | --- |
| All have factor 0 | Switched off in this run (grey, crossed out): heads 6, 9, the MLP. Change this on the Experiment page. |
| A factor other than 0 is included | Changed in this run (grey, crossed out; × = factor, no factor = switched off): heads 3 ×0.5, 6, the attention output ×2. Change this on the Experiment page. |

---

## 5. 2D (Arcs, Heatmap, Text)

### 5-1. Purpose and intent

The 2D page draws, on a flat diagram, how much the current token (the query) attends to each token (key) in the KV cache: the attention weights after Softmax. There are three views. Each view fits every token in the cache on one screen.

| View (UI label) | One-line description to the right of the buttons | What it shows |
| --- | --- | --- |
| Arcs | One head on a position axis: arcs show where the query’s attention goes. | The weights of one head (or the mean) as arcs above the tokens laid out in a row |
| Heatmap | Every head at once: rows are heads (or blocks), columns are the cached tokens. | The weights of every head (or every block) as a matrix |
| Text | One head: the context as text, each token tinted by how much the query attends to it. | The tokens laid out as text, coloured by weight |

### 5-2. When it is shown

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| First time it is opened | "Loading the 2D views…" is shown before the page |
| No session | "No session yet" and "Start a run from Home first. The 2D views follow the Debugger step by step." |
| Attention not yet computed in the prompt's first pass | A notice on the stage (5-9) |
| A session exists | The layout below |

The step keys (1-6) work.

### 5-3. Layout

```
┌ [Arcs] [Heatmap] [Text]   one-line description                                  ┐
├───────────────┬────────────────────────────────────────────────────────────┤
│ Left panel      │ Stage                                                        │
│  FOLLOW THE     │  Title (example: Attention arcs · where “ Paris” looks)       │
│  DEBUGGER       │  Description (block · head × cached tokens)                   │
│   □ Sync with   │  Notice (when needed)                                         │
│     current step│  Meters: Context · KV cache · Keys compared · Compute · Query │
│  BLOCK (LAYER)  │ ┌────────────────────────────────────────────────────┐ │
│   slider        │ │ Diagram (arcs, matrix, text)                          │ │
│  HEAD           │ │                                      ┌──────────┐ │ │
│   [Avg][H0]…    │ │                                      │ Detail card│ │ │
│  Per-head charts│ │                                      └──────────┘ │ │
│  ROWS / COLOR SCALE └────────────────────────────────────────────────────┘ │
│  SHOW (checkboxes)                                                             │
│  Help text      │                                                              │
│  Where you are  │                                                              │
└───────────────┴────────────────────────────────────────────────────────────┘
```

### 5-4. Switching the view

| Control | Type | Default | Effect |
| --- | --- | --- | --- |
| Arcs / Heatmap / Text | Choice buttons | The one last chosen; Arcs the first time | Switches the view. The chosen view is saved in `lsd.attn2d.view` |

### 5-5. Left panel (shared by the three views)

| Control (UI label) | Type | Default / range | Effect |
| --- | --- | --- | --- |
| FOLLOW THE DEBUGGER | Display only (section heading) | — | — |
| Sync with current step | Checkbox | On | When on, shows the block the Debugger is in: block 0 for the embedding op, the last block for output ops. In the prompt's first pass, when that block's attention does not exist yet, the last computed block |
| BLOCK (LAYER) | Display only (section heading) | — | — |
| Block 5 of 0–11 | Display only | — | The block shown |
| Block slider | Slider | 0 to blocks − 1 | Chooses the block to show. Moving it turns "Sync with current step" off |
| HEAD | Display only (section heading) | — | — |
| Avg | Choice button | Chosen in Heatmap | Shows the mean of the weights of every head that does not have factor 0 on the Experiment page. Tooltip "Mean of the heads that are switched on" |
| H0 to H11 (H0 to H8 on SmolLM2) | Choice buttons | H0 in Arcs and Text | Shows that head. On SmolLM2, tooltip "Reads key/value head 1". A head with factor 0 is grey, with the tooltip "Switched off on the Experiment page" |

#### Per-head charts (Arcs and Text)

Under the head buttons, the weights of every head are shown as small bar charts.

| Element | Content |
| --- | --- |
| Row | One head |
| Horizontal axis | Token position (oldest on the left, newest on the right) |
| Bar height | The weight on that token |
| Yellow bar at the right end | The query itself |
| More than 60 tokens | Tokens are grouped a few at a time and the largest value of each group is shown |
| Click a row | Chooses that head |

#### Help text

Each view shows this text:

| View | Text |
| --- | --- |
| Arcs | Each column is one cached token, oldest on the left. Hover a column for its weight · click to inspect |
| Heatmap | One row per head (or block), one column per cached token. Bright = strong attention. Hover a cell · click to inspect |
| Text | Brighter = more attention. Hover a word for its weight · click to inspect |

At the bottom of the panel is "Where you are" (the mini network diagram; 1-9).

### 5-6. Arcs

#### Diagram

```
red = weight · green = share of the output (weight × |V|)
                  1 ␣Paris 41%
         ╭──────────────────────╮
     ╭───┼──────────╮   2 ␣of 12% │
 ────┴───┴──────────┴───────────●Q──    ← base line (oldest on the left, newest on the right)
  ▌▎  ▌▎    ▌ ▎  ▎▌    ▌▎       ▌       ← red = weight, green = share bars
  T  h  e  c  a  p  i  t  a  l          ← tokens (vertical text)
```

| Element | Content |
| --- | --- |
| Caption (above the diagram) | "red = weight". With one head chosen, " · green = share of the output (weight × \|V\|)" follows |
| Horizontal axis | Token position. The oldest token is on the left |
| Q (yellow circle) | The query (the current token), at the right end |
| Arcs | Attention from the query to each key. Higher weights are thicker and yellower, lower weights thinner and bluer. Farther keys have higher arcs |
| Red bars | Attention weights |
| Green bars | Share of the output (weight × length of the value vector). Only with one head chosen |
| Top labels | "rank token weight%" on the 8 tokens with the highest weights |
| Token names at the bottom | Vertical text. The query is yellow, the chosen token is highlighted, higher weights are brighter. When there is not enough room, they are left out and "N tokens: too many to label, hover a column" is shown |

With Avg chosen, "Pick a head to see the value share (the mean of the heads has none)." is shown instead of the green bars.

#### SHOW checkboxes

The section heading is "SHOW".

| Checkbox (UI label) | Default | When on |
| --- | --- | --- |
| Arcs to every key | On | Draws arcs to every key. When off, only to the top 8 keys |
| Value share (green) | On | Draws the green bars |
| Hide links below 1% | Off | Does not draw arcs with a weight below 1% |
| Label top 8 | On | Draws labels for the top 8 keys |

#### Actions

| Action | Effect |
| --- | --- |
| Hover over a column | "pos 3 “ capital” · weight 0.4123 (rank 1) · share 0.31" (share only with one head chosen) |
| Click a column | Opens the detail card of that token (5-9) |

Positions not computed yet show "not computed yet for this token".

### 5-7. Heatmap

#### Diagram

```
Head × token · where “ Paris” looks, in every head
Block 5 · 12 heads × 10 cached tokens. Click a cell to inspect it and select that row.
         T  h  e  … (tokens)
 Avg   ■ □ □ ▪ …
 H0    ■ ● □ …
 H1    □ □ ■ ● …
 …
weight low ▁▂▃▅▇ high · ● top 3 of each row
```

| Element | Content |
| --- | --- |
| Rows ("Heads (this block)") | Avg (the mean) and H0 to H11 (H8 on SmolLM2) |
| Rows ("Blocks (this head)") | B0 to B11 (B29 on SmolLM2): the weights of the chosen head (or the mean) in each block. Rows of blocks not computed yet are dark |
| Columns | The tokens in the cache (oldest on the left) |
| Cell brightness | The weight. Brighter is larger |
| ● | The top 3 cells of each row |
| Rows of heads with factor 0 | Drawn differently |
| Legend | "weight low … high · ● top 3 of each row" |
| Column names | Left out when there are too many tokens, with "N tokens: too many to label, hover a cell" |

#### ROWS and COLOR SCALE

| Control (UI label) | Type | Default | Content |
| --- | --- | --- | --- |
| ROWS | Section heading | — | — |
| Heads (this block) | Choice button | Chosen | Rows are every head of the block shown |
| Blocks (this head) | Choice button | — | Rows are every block |
| COLOR SCALE | Section heading | — | — |
| Per row | Choice button | Chosen | The largest value of each row is the brightest colour |
| Shared | Choice button | — | The largest value of the whole table is the brightest colour |
| Log | Choice button | — | Shows 0.0001 to 1 on a logarithmic scale |

With "Per row" and "Shared", the brightness follows the square root of the value.

#### SHOW checkboxes

| Checkbox (UI label) | Default | When on |
| --- | --- | --- |
| Hide position 0 (sink) | Off | Darkens the column of the first token and leaves it out of the colour scale |
| Top-3 markers | On | Puts ● on the top 3 cells of each row |

#### Actions

| Action | Effect |
| --- | --- |
| Hover over a cell | Shows the row (head or block), token and weight of that cell |
| Click a cell | Opens the detail card of that token and chooses that row (that head with "Heads (this block)", that block with "Blocks (this head)") |

### 5-8. Text

#### Diagram

```
Text view · what “ Paris” pays attention to
Block 5 · head 3 × 10 cached tokens. The brighter the word, the more of its value flows into the output.

  The capital¹ of France² is³ ?                     │ TOP 10 KEYS · HEAD 3
                                                    │ 1 ␣capital #1  ▇▇▇▇ 41.2%
                                                    │ 2 ␣France  #3  ▇▇   20.1%
                                                    │ …
                                                    │ Top 5 = 82% of the attention
                                                    │ OUTPUT OF H3 · Σ weight × V
                                                    │ ▁▂▅▃▁▇… (64 values)
```

| Element | Content |
| --- | --- |
| Body | The tokens in the cache shown as text (line breaks are kept). Each token is tinted yellow by its weight |
| Query | Drawn differently, with "?" at the end of the text |
| Special tokens | Shown as they are |
| More than 400 tokens | The text gets smaller |
| TOP 10 KEYS | The right column. Under the heading "TOP 10 KEYS · HEAD 3": rank, token, position (#number), bar and weight (%). Pressing a row opens the detail card |
| Top 5 = N% of the attention | The sum of the weights of the top 5 keys |
| OUTPUT OF H3 · Σ weight × V | With one head chosen, the head's output vector (64 values) as small bars, with "64 values mixed from 10 tokens" under it. Hovering shows every value |

With Avg chosen, "Pick a head to see its output vector (the mean of the heads has none)." is shown instead of the output vector.

#### SHOW checkboxes

| Checkbox (UI label) | Default | When on |
| --- | --- | --- |
| Rank numbers (top 5) | On | Puts numbers 1 to 5 at the top right of the top 5 tokens |
| Show ␣ spaces | Off | Shows spaces as ␣ and line breaks as ↵ |
| Weight as % | Off | Puts the weight in % at the top right of tokens with 1% or more (instead of the rank numbers) |

#### Actions

| Action | Effect |
| --- | --- |
| Hover over a word | "pos 3 “ capital” · weight 0.4123" |
| Click a word | Opens the detail card (in Text it appears at the top left of the stage) |

### 5-9. Parts of the stage shared by all views, and the detail card

#### Title and description

| View | Title | End of the description |
| --- | --- | --- |
| Arcs | Attention arcs · where “ Paris” looks | Thicker, yellower arcs = higher weight. |
| Heatmap | Head × token · where “ Paris” looks, in every head / Block × token · where “ Paris” looks, in every block | Click a cell to inspect it and select that row. |
| Text | Text view · what “ Paris” pays attention to | The brighter the word, the more of its value flows into the output. |

The first half of the description has the form "Block 5 · head 3 × 10 cached tokens." (with Avg, "mean of the heads"; with head rows, "Block 5 · 12 heads"; with block rows, "Head 3 · 12 blocks"). The text inside “ ” is the query token.

#### Notices

| Condition | Notice | Button |
| --- | --- | --- |
| The current token has not reached this block's Softmax yet | This token has not reached Block 5’s softmax yet, so these are the previous token’s weights (already in the cache). | Run to Block 5 › Softmax |
| Following, and in the prompt's first pass the attention of the Debugger's block does not exist yet | The debugger is at Block 7, whose attention for the prompt is not computed yet: showing Block 6, the last block done. | Run to Block 7 › Softmax |
| Nothing has been computed | Nothing is cached before the prompt’s first pass. | Run to Block N › Softmax |
| Not following, and the attention of the chosen block has not been computed | Block 9: this token’s attention has not been computed yet. | Run to Block 9 › Softmax |

Pressing the button makes the Debugger compute up to the Softmax of that block (the page does not change).

#### Meters

```
Context 10 / 1,024 · KV cache 720 KB · Keys compared 1,440 · Compute 312 ms · Query “ Paris” pos 9
```

| Item (UI label) | Content |
| --- | --- |
| Context | Current tokens / context limit. Yellow at 80% or more, red at 95% or more |
| KV cache | The total size of the keys and values in the cache (all blocks) |
| Keys compared | The number of query·key dot products for the current token (keys × heads × blocks) |
| Compute | The time taken to compute the last generated token (without pauses) |
| Query | The query token and its position (pos) |

#### Detail card

Clicking a token in the diagram opens this card at the top right of the stage (top left in Text). The × at its top right closes it (tooltip "Close").

| Item (UI label) | Content |
| --- | --- |
| SELECTED · H3 × “ capital” (pos 1) | The chosen head and token |
| attention weight | The weight and rank (example "0.412", "rank 1") |
| score before softmax | The score before Softmax (only with one head chosen) |
| cached since | "prompt pass" or "token #2", and "reused 3×" |
| Show calculation ▾ / Hide calculation ▴ | Link button. Opens or closes the calculation of the selected weight (below). Remembered between visits |
| K · head 3 · 64 | 64 bars of the key vector (blue). On SmolLM2, "K · kv-head 1 · after RoPE" |
| V · head 3 · 64 | 64 bars of the value vector (green) |
| ALL 12 HEADS FOR THIS TOKEN | A small bar chart of the weights of every head. The chosen head is highlighted, and heads with factor 0 are grey |
| Open Block 5 › Softmax in the Debugger ↗ | Button. Moves the Debugger to the Softmax of that block and opens the Debugger page |

- With Avg chosen, K and V of head 0 are shown, with "Head 0’s key and value: pick a head to see its own.".
- When the previous token's weights are shown, "Previous token’s weights (see the note in the scene)." is shown.
- Hovering over the bars shows every value as numbers.

##### Show calculation

How the selected weight came out of the standard attention formula, with this run's own values. Nothing is recomputed by sampling again; the dot product, exponentials and sum are computed in double precision for display, and rounding (4 significant digits) happens only on screen.

| Step (UI label) | Content |
| --- | --- |
| ① q · k (64 products added) | The dot product of the query (the token being computed) and the selected token's key, recomputed from the cached Q and K |
| ② ÷ √d_k = ÷ 8 → score | The dot product divided by √d_k (√64 = 8 in both models). Below: "model’s score" = the score the model stored (what Softmax read), with ✓ when they agree |
| ③ exp(score) | e to the power of the score. With large scores: "exp(score − m)" (see below) |
| ④ sum of exp over the N positions this token can read | The sum of ③ over every cached position 0..query (the causal mask hides later ones) |
| ⑤ weight = ③ ÷ ④ | The weight as a number and a percentage. Below: "model’s weight" = the Softmax output, with ✓ when they agree (≠ in red otherwise) |

- When the row's largest score is above 30, every exponential is shown with that largest score m subtracted, in each exp and in the sum alike: "The scores are large, so the row’s largest score m = … is subtracted before exp, in every exp and in the sum alike. The weight stays the same."
- On SmolLM2: "Q and K are taken after RoPE. Head h reads kv-head g, whose key it shares with the other heads of its group."
- Last line: "Computed in double precision from the run’s own values; rounded only for display. ✓ = agrees with the model’s own number."
- The calculation is not shown, and one line says why, when the standard formula would not explain the weight shown:
  - Avg chosen: "Pick one head to see the calculation: the Avg lane is a mean of several softmaxes, not one."
  - The previous token's weights are shown: "These are the previous token’s weights: the calculation is shown once this token reaches this block’s Softmax."
  - A position not computed yet: "Not computed yet for this position."
  - The block's Scores or Softmax formula is edited (Debugger formula editing): "This block’s Scores or Softmax formula is edited, so the standard formula does not explain these weights." Edits of other ops (LayerNorm, Q·K·V, RoPE) do not hide it, because the calculation starts from the Q and K actually used.

---

## 6. 3D (Attention terrace, KV spiral, Filter, Neural net)

### 6-1. Purpose and intent

The 3D page shows the values of the same computation as the Debugger, in three dimensions. There are four views.

| View (UI label) | One-line description to the right of the buttons | What it shows |
| --- | --- | --- |
| Attention terrace | Every head at once: which cached tokens does each head read? | The attention weights of every head of one block, as pillars in one lane per head, with the KV cache tiles in front |
| KV spiral | One head step by step: compare the query with every key, then mix the values. | For one head: the cache stacked in a spiral, the query compared with the keys, the weights, the mixing of the values and the output |
| Filter | The whole pass of one token: every block a cloth, the next token a drop falling through. | The whole computation of one token, as a tower of stacked cloths, one per block |
| Neural net | The whole network at once: every MLP neuron of each block lights up as the token is computed. | The whole network as a tower, one floor per block: attention heads, residual stream and every MLP neuron (6-9) |

#### Tooltip and dragging

The tooltip (and the faint hint under it) is not shown while the view is dragged. After a drag it stays hidden, even when the scene moves under a resting pointer, until the pointer moves again. Clicks and double-clicks work as before. This applies to every 3D view (Attention terrace, KV spiral, Filter, Network 3D, the Experiment study views).

### 6-2. When it is shown

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| First time it is opened | "Loading the 3D view…" is shown before the page |
| No session | "No session yet" and "Start a run from Home first. The 3D views follow the Debugger step by step." |
| WebGL is not available | Nothing three-dimensional is drawn. The log records "WebGL is not available, the 3D view cannot be drawn" (kv3d, error) |
| A session exists | The layout below |

The step keys (1-6) work.

### 6-3. Switching views

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Attention terrace / KV spiral / Filter / Neural net | Choice buttons | The last one chosen; Attention terrace the first time | Switches the view. The chosen view is saved in `lsd.kv3d.view` |

### 6-4. Handling the 3D scene (common to the views)

| Action | Effect |
| --- | --- |
| Left-drag | If the "Drag" choice is "Rotate", rotates around the centre; if it is "Move", slides the whole view |
| Right-drag, or `Shift`+drag | The opposite of left-drag (move when rotating, rotate when moving) |
| Mouse wheel | Zoom in and out |
| Hover | Shows the token and weight (the value, in Filter) |
| Click | In the terrace and the spiral, selects that token and shows it under "SELECTED" in the right column. In Filter, shows the value or focuses on a cloth |

#### Controls at the top left of the stage

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Drag | Display only | — | The name of the next two choice buttons |
| Move | Choice button | Selected in the spiral and Filter | Makes left-drag slide the view. Tooltip "Left-drag slides the whole view (to reach the lower turns)" (in Filter, "Left-drag slides the whole view (to reach the lower blocks)") |
| Rotate | Choice button | Selected in the terrace | Makes left-drag rotate. Tooltip "Left-drag turns the view around its centre" |
| Front / Side / Top | Buttons | Front | Puts the camera back to a fixed direction |
| Follow | Button (lit while on) | On | Filter's Tower only. Lit while the camera follows the drop from the front (in the Tower this replaces the Front button; only Side and Top are offered). Only this button turns following on or off: dragging or zooming moves the camera only until the next step, then it follows again. Side and Top are disabled while following. Disabled while the view is locked. Tooltip "On (lit): the camera follows the drop. Dragging or zooming moves it only until the next step. Only this button turns following on or off" |
| Follow mode | Menu button (a button menu, so the arrow keys still step the Debugger) | Smooth (or the saved choice) | Filter's Tower only. How the camera follows the drop, like a game camera following a character. The camera moves a little every frame toward where it wants to be (smoothing that does not depend on the frame rate), so there are no jumps between steps; choosing a mode, or pressing Follow after a drag, blends into it smoothly. Choices: "Smooth" (From the front, gliding with a slight lag: the drop, the blocks above it and the next one); "Chase" (Close behind and above the drop, trailing it across and down the cloths); "Wide" (Farther away; moves only when the drop nears the top or bottom of the picture); "Orbit" (From the front, slowly turning around the tower as the drop goes down); "Cinematic" (Like a film: letterbox bars, a long lens, and at every block a fade through black to a new moving shot (low angle, crane, side dolly or push-in) with a caption; at the end a slow reveal of the cup). Saved in `lsd.kv3d.filter.follow`. Disabled while the view is locked. With "Animate on each step" off, every mode jumps. Tooltip "How the camera follows the drop" |
| 🔓 Lock view / 🔒 View locked | Toggle button | Off (or the saved state) | Filter's Tower only. Locks the camera where it is: steps and new tokens no longer move it, and Follow, Front, Side and Top are disabled. Dragging and the wheel still work while locked, and the new view is kept. The view is saved in `lsd.kv3d.filter.lock` and restored next time. Pressing it again unlocks, and the camera follows the drop again. Tooltips "Keep the camera where you put it: stepping and new tokens no longer move it (remembered next time)" / "Unlock: the camera follows the drop again" |
| 🎯 Watch the drop | Toggle button | Off (or the saved state) | Shown only while the view is locked. The camera keeps its position but turns smoothly to look at the drop at every step (at the cup once the token is chosen). Saved in `lsd.kv3d.filter.aim`. Tooltip "While the view is locked, the camera stays where it is but turns to look at the drop" |

The Drag choice is saved per view (`lsd.kv3d.drag.terrace`, `lsd.kv3d.drag.spiral`, `lsd.kv3d.drag.filter`).

Help text in the left panel (terrace and spiral): "Drag to rotate · right-drag or Shift+drag to move · wheel to zoom · hover for the token and weight · click to inspect · Front puts the view back" (when the Drag choice is "Move", the first half reads "Drag to move · right-drag or Shift+drag to rotate").

#### Animate on each step

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Animate on each step | Checkbox | On | When on, each step is shown with motion: pillars growing, the drop falling and so on. When off, the next state is drawn at once. While many steps run in a row (Continue and so on), the motion is skipped even when this is on |

### 6-5. Attention terrace

#### The scene

```
     back ← head H11 ……… H1 H0 avg → front
        ┃ ┃ ┃▌┃ ┃ ┃▌┃   ← pillars (height = weight)
        ┃ ┃ ┃▌┃ ┃ ┃▌┃
   ─────────────────────
   [K][K][K][K][K][Q]     ← KV rail: blue K tiles
   [V][V][V][V][V]        ← green V tiles (the query is yellow)
   older tokens on the left → newer tokens on the right
```

| Element | Content |
| --- | --- |
| Lane | One row per head. The frontmost avg lane is the mean of the heads whose factor is not 0 |
| Pillar | One per token in the cache. Its height is that head's weight for that token |
| KV rail | In front: a blue K (key) tile and a green V (value) tile per token. The query is yellow |
| Lane of a head with factor 0 | Grey |
| Lane of the selected head | Highlighted |

| Element | Displayed text |
| --- | --- |
| Title | Attention terrace · “ Paris” looks back |
| Description | Block 5 · each lane is a head, each pillar a cached position (0–9); pillar height = how much that head reads the token. In front, the KV cache: a K and a V tile per token. |

#### Left panel

| Control | Content |
| --- | --- |
| Sync with current step, BLOCK (LAYER), HEAD | As in 2D (5-5). HEAD defaults to "Avg" |
| Average lane | Checkbox, default on. Draws the avg lane |
| KV rail (K and V tiles) | Checkbox, default on. Draws the tiles in front |
| Animate on each step | 6-4 |

#### Clicking

Clicking a pillar or a tile shows that token under "SELECTED" in the right column. Clicking a pillar also selects that lane's head (the mean, for the avg lane).

#### Links with the Filter tower, and when the terrace changes

| Element | Content |
| --- | --- |
| "Debugger now" line | Under "Sync with current step", in every view of this page: "Debugger now: Block 2 › MLP up. The weights here change only when a block's Softmax runs; next change: Block 3 › Softmax." At a Softmax step: "Debugger now: Block 2 › Softmax. The weights shown were just computed." After the last block's Softmax, the next change is "Block 0 › Softmax of the next token" |
| See Block n in the Filter tower ↗ | Terrace only, under the block slider, with the note "Same block, two views: …". Switches to Filter ① Tower, selects that block's cloth (newest token, its peak) and moves the camera to it |
| Opened from the Filter view | The terrace shows the block it was opened on (and the key token and head, when known). "Sync with current step" stays on only if that block is the one being computed |

### 6-6. KV spiral

#### The scene

```
          ┌───────────┐
          │ output panel │  ← the head's output (Σ weight × V), one bar per value
          └─────▲─────┘
                ┊ green dotted lines (flow from the values with the largest weights)
     step 9 ─[K]───●Q───      ← yellow sphere = the query, joined to every key by a tube
     step 8 ─[K]──╱
     step 7 ─[K]─╱     ← climbs in a spiral, one step per cached token
       [V]               K above, V below each step
```

| Element | Content |
| --- | --- |
| Spiral | The cached tokens are stacked upward one step each. K is above and V below each step |
| Yellow sphere | The query (on the axis) |
| Tubes | Join the query to each key. Their thickness and colour are the attention weight |
| Green dotted lines | From the values with the largest weights to the central panel |
| Central panel | The head's output (Σ weight × V), one bar per value. Label "output of H3 = Σ weight × V (64 values)" |
| Three stages under the stage | "1 compare Q with every K", "2 softmax → weights", "3 mix the V into the output" |

| Element | Displayed text |
| --- | --- |
| Title | KV spiral · how “ Paris” gathers its context |
| Description | Block 5 · head 3 · the cache winds upward, one step per token. The query on the axis compares itself with every key; the strongest matches pull their values into the output. |

#### Left panel

| Control | Content |
| --- | --- |
| Sync with current step, BLOCK (LAYER), HEAD | As in 2D (5-5). HEAD defaults to H0 |
| Small chart per head | As in 2D (5-5). Pressing a row selects that head |
| Values flowing into the output | Checkbox, default on. Draws the green dotted lines and the output panel |
| Hide links below 1% | Checkbox, default off. Does not draw tubes with a weight below 1% |
| Animate on each step | 6-4 |

When the mean is selected, the output panel is not drawn and "Pick a head to see its output vector (the mean of the heads has none)." is shown.

### 6-7. Right column (Attention terrace and KV spiral)

The following cards are shown from top to bottom.

#### WHERE YOU ARE

The mini network diagram (1-9).

#### CONTEXT WINDOW

| Element | Content |
| --- | --- |
| Ring chart | Context usage. Green; yellow from 80%, red from 95% |
| Number | "10 / 1,024 tokens" (tokens used / limit) |
| Caption | Normally "turns amber at 80%, red at 95%". Near the limit, "close to the limit: generation stops at 1,024 tokens" |

#### KV CACHE SIZE

| Element | Content |
| --- | --- |
| Large number | Total size of the keys and values of every block now in the cache (for example "720 KB") |
| Row of cells | One cell per block. The block shown is yellow. Hover shows "Block 5: 60 KB" |
| Caption | "12 blocks (one cell each, this block in yellow) · 72 KB per token · full context 72.0 MB" |

The size per token is 72 KB for GPT-2 (2 × 12 blocks × 12 heads × 64 dimensions × 4 bytes) and 45 KB for SmolLM2 (2 × 30 blocks × 3 K/V heads × 64 dimensions × 4 bytes). For the full context it is 72.0 MB for GPT-2 and 360.0 MB for SmolLM2.

#### THIS TOKEN

| Item (UI label) | Content |
| --- | --- |
| compute time | Compute time of the token just generated (pauses excluded) |
| keys compared (q·k) | Keys × heads × blocks |
| values mixed | Keys compared × head dimension (64) |
| Caption | "10 keys × 12 heads × 12 blocks · time excludes pauses" |

#### SELECTED

The details of the clicked token. The content is the same as the 2D detail card (5-9). In the spiral, the item "OUTPUT OF H3 · Σ weight × V" (the head's output vector, in red) is added. When nothing has been clicked, the token with the largest weight is chosen. When nothing can be chosen, "Click a pillar or a tile to see its key, value and weights." is shown.

### 6-8. Filter

Filter has two displays. Stepping does not switch between them automatically.

| Display (UI label) | Content |
| --- | --- |
| ① Tower | A tower of cloths stacked one per block, from the embedding to the final norm. A drop (the next token) falls from the top |
| ② Focus | The ops of the block being computed so far, one large cloth each |
| ③ Breakdown | A blocks × heads table of how much each part pushed the output word, and a check that switches parts off |
| ④ One cloth | One cloth alone, drawn large |

#### ① Tower

```
   Filter · token #3 drips through 12 blocks
   ┌──────────┐  Embedding
   │～～～～～～│
   ├──────────┤  Block 0
   │～～～▲～～│  ← the drop (lands on the peak that reacted most strongly)
   ├──────────┤  Block 1   ← yellow frame = the block being computed (values of the current op)
   │          │  ← blocks not reached yet are frames only
   …
   └──────────┘  Final norm
      ●  ●  ●    ← top 5 candidates (drops sized by probability)
        ↓
      [cup]      ← the chosen drop falls in; the answer so far collects here
```

| Element | Content |
| --- | --- |
| Cloth | One per block output (the residual stream). Rows are tokens, columns dimensions, height and colour the value (red positive, blue negative). Clipped at the 99th percentile; clipped peaks have white tips |
| Cloth names | "Embedding", "Block 0" … "Final norm" |
| Cloth with a yellow frame | The block being computed. Shows the values of the Debugger's current op (for example the attention weights during the Softmax op) |
| Frame-only cloth | A block the computation has not reached yet |
| Drop | The next token. It lands, on the newest token's row of the cloth, on the dimension with the largest \|value\| (for attention ops, the token with the largest score or weight), with that dimension or token and the value |
| Route of the drop | A yellow line from the top of the tower to the drop. On every finished block it passes an orange dot (with a ring) at the spot where the new token reacted most: across the cloth, the token it read most in that block (attention weights, mean of the heads); in depth, the dimension that block changed most (block output minus block input). On Embedding the dot is on the new token itself, at its largest \|value\|. The line and dots are drawn over the cloths so they are never hidden |
| Trails of earlier tokens | The routes of the last 3 tokens, as thin pale-blue lines (the older, the fainter). They are remembered while the page is open, for the current run |
| Top 5 candidates | Under the tower. Drops sized in proportion to the probability |
| Cup | A glass latte mug on a saucer. The chosen token falls in, and the coffee (espresso, milk, foam) rises as tokens are generated. Shows the end of the answer so far (about 60 characters). At first "(the answer collects here)". Older parts are shown as "… N earlier tokens" |
| Range shown | The newest 48 tokens. Dimensions are merged into 96 columns; each column draws the value with the largest \|value\| in its range |
| Title | Filter · token #3 drips through 12 blocks |
| Description | Each cloth is a block’s output (the residual stream): a row per token, a column per dimension. The yellow cloth is the block being computed and shows the current op. Under the tower the next-token candidates hang as drops; the chosen one falls into the cup. |

At first the camera follows the drop. On every step it glides smoothly (about 0.6 s, eased) down the tower, which keeps its spacing, so the move reads as travelling down the tower; the current cloth sits low in the picture with up to 3 finished blocks above it. When the pass reaches the Final norm, the camera keeps going down with the drop: once the next token is chosen it shows the last cloth, the candidates and the cup, and the drop falls until it touches the coffee and sinks into it completely, and the ripples settle. Every follow mode ends on the whole cup with the answer under it. With "Animate on each step" off, or while running many steps at once, it jumps instead. Dragging or zooming moves the camera only until the next step; "Follow" alone turns following off or on. "🔓 Lock view" keeps the camera where it is for good (see the toolbar table in 6-4).

#### Left panel of ① Tower

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| VIEW | Section heading | — | — |
| ① Tower / ② Focus / ③ Breakdown / ④ One cloth | Choice buttons | ① Tower | Switches the display. Below: "Click the yellow cloth (the block being computed) to focus on it." |
| Small tower | Diagram (button) | — | A horizontal bar per block. The current block is yellow and computed blocks another colour. Emb, Out, every fifth block and the current block are numbered. Pressing it returns to the Tower |
| Same height scale for all blocks | Checkbox | Off | When off, each cloth gets its own height scale. When on, every block is drawn on the same scale |
| Trails of the last 3 tokens | Checkbox | On | Shows the faint routes of the last 3 tokens (Tower only) |
| Animate on each step | Checkbox | On | 6-4 |
| Help text | Display only | — | "Height and colour = value (red +, blue −), clipped at the 99th percentile (white tips). Rows = tokens (newest 48), columns = dimensions merged by the largest \|value\|. Drag to move · right-drag or Shift+drag to rotate · wheel to zoom · hover for values." |

#### Clicking in ① Tower

| Where | Effect |
| --- | --- |
| The yellow cloth | Switches to ② Focus (tooltip "click to focus on this cloth") |
| A peak of another cloth | Shows the cloth, token, dimension and value under "SELECTED" in the right column |

#### ② Focus

| Element | Content |
| --- | --- |
| Cloths | The ops of the block being computed so far. The current op is a large cloth, the earlier ops are stacked faintly above it (oldest on top) |
| Op bar | Above the stage. Every op of this token as a small square in the colour of its kind. The current op is highlighted, ops not yet computed are pale. Hover shows the op name |
| Title | "← Tower" (pressing it returns to the Tower), then "Block 5 ▸ Softmax" |
| Description | "The ops of Block 5 so far, oldest on top. The big cloth is the current op. Click a peak to read its value." |
| Logits, Probabilities, Sampling | Bars for the top 20 tokens instead of a cloth. The description adds " (one value per vocabulary token: the top 20 are shown as bars)" |
| Range shown | Dimensions are merged into 192 columns |
| When a step changes the block | Focus stays on, and switches to the ops of the next block |

#### Left panel of ② Focus

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| VIEW | Choice buttons | — | As in the Tower. Below: "Stepping keeps this view: the cloth follows the Debugger into the next block." |
| HEAD (ATTENTION OPS) | Section heading | — | — |
| Avg / H0 … | Choice buttons | H0 | Chooses the head used for the Attention scores and Softmax cloths. When the current op is one of these, "Scores and Softmax have one T × T matrix per head." is shown; otherwise "Used when the current op is Attention scores or Softmax." |
| Animate on each step | Checkbox | On | 6-4 |

Clicking a peak of the large cloth shows its value under "SELECTED" in the right column.

#### ③ Breakdown and colouring by effect

Which parts made the output word. Available once this token reaches its probabilities (step to Logits or later); until then the cards say "Shown once this token reaches its probabilities (step to Logits or later)."

| Element (UI label) | Content |
| --- | --- |
| EFFECT ON THE OUTPUT (left panel, ① Tower and ③ Breakdown) | "Colour by effect" checkbox (default off, remembered). "Measure for": "the word “…”" (the chosen token, default) or "vs runner-up “…”" (the word minus the second candidate). Legend: green "pushed the word up", violet "pushed it down", grey "hardly mattered (under 10% of the largest)" |
| Score | What a part (a block's attention, its MLP, or one head) added to the word's logit, minus the mean of all tokens, at the last position (direct logit attribution). The final norm's scale is taken from the run, so the scores add up exactly to the logit difference. Computed from values the run already recorded: no extra pass |
| Tower coloured by effect | Each cloth turns green or violet by its block's score (pale grey when it hardly mattered) and is labelled "Block 3 A +0.11 · M +0.14" (A = attention, M = MLP). The title gets the badge "coloured by effect". Once the token is chosen the camera also takes in the cup, so the drop is still seen landing |
| PARTS THAT MADE “…” (right column, Tower) | Parts that "pushed up" and "pushed down", each with a bar and its score; "sum +0.77 = logit difference +0.77 ✓" (✗ if they differ); the rest (Embedding, steering, final-norm bias). Buttons "Switch off to check…" (opens ③ Breakdown and checks the Attn and MLP of every block) and "Per head in ③ Breakdown ›" |
| NEXT-TOKEN CANDIDATES | With colouring on or in ③ Breakdown, clicking a candidate measures that word instead ("Click a candidate to see the parts that made it.") |
| ③ Breakdown: title | "③ Breakdown · token #20: which parts made the word" |
| SCORE FOR “…”, PER HEAD | A table: one row per block (B0, B1, …), one column per head (H0, …), then "Attn" (the sum of the block's heads, plus the output projection's bias) and "MLP". Heads are coloured against the largest head, Attn and MLP against the largest block part. Clicking a cell picks that part |
| SWITCH OFF TO CHECK · “…” | "Parts": "Attn and MLP of every block (n)", "Heads of block l (n)" or "All heads (n)". "Replace by": "0" (the part's output becomes 0) or "its mean" (its average over the tokens of this run, the first token left out). "▶ Check" replaces each part in turn and runs the network again from that block (blocks before it are reused); "Cancel" stops it. Progress "4 / 4 · 0.2 s · replaced by 0" |
| Check results | Columns "Part", "Direct score", "Probability of “…” when off" (temperature 1), "Change (points, ratio)" and "Verdict": "helped" (falls to 2/3 or less), "was pushing it down" (rises 1.5× or more), "helped indirectly" (a small direct score but a big drop), "hardly mattered". Click a heading to sort |
| PICKED PART (right column, ③ Breakdown) | The picked part, its direct score and rank, the tokens a head read most (last position), the button "Switch this off to check", and the result "Off: “…” a → b". With nothing picked, "Click a cell of the table." |
| Narrow windows | Below 1100 px wide the table takes the whole width and the side panels move under it |

#### ④ One cloth

| Element | Content |
| --- | --- |
| How to open | "Open this cloth alone ↗" under SELECTED after clicking a cloth on the Tower, or the ④ One cloth button (the selected cloth, otherwise the current one) |
| Cloth | Only that cloth, drawn large (192 columns, like Focus), so it is not hidden by the cloths above and below. It follows the Debugger as you step. A block not computed yet for this token shows "This block has not been computed for this token yet. …" |
| Title | "← Tower" (back to the Tower), then "Block 2 ▸ GELU activation" |
| WHICH CLOTH (left panel) | The cloth's name, ▲ / ▼ (the cloth above / below) and a slider from Embedding to Final norm |
| Click a peak | Shows its value under "SELECTED" |

#### Links with the Attention terrace

The attention inside tower Block n is Block n of the Attention terrace.

| Button | Where | Effect |
| --- | --- | --- |
| See Block n's attention in the Attention terrace ↗ | SELECTED (a block's cloth on the Tower, with a note), WHERE YOU ARE (the current block), the left panel of Focus (with the chosen head) and of One cloth | Switches to the Attention terrace on Block n. When the clicked cloth is Attention scores or Softmax, that key token is selected |

#### Right column (Filter)

| Card (UI label) | Content |
| --- | --- |
| WHERE YOU ARE | The mini network diagram (1-9) |
| SELECTED | For the clicked peak: cloth, token and position, dimension (or key), and value. A merged column is shown as "dims 384–391 (largest \|v\|)". Below it, "Cloth shape [9, 768] drawn as 9 × 96.". With nothing selected, "Click a cloth to read a value (the yellow one opens Focus)." (in Focus, "Click a peak of the big cloth to read its value.") |
| NEXT-TOKEN CANDIDATES | Once this token's computation reaches the probabilities, the top candidates and their probabilities, with ✓ on the chosen token. Until then, "Shown when this token reaches the probabilities (after Final norm)." |
| Position (token and op) | "token #3", "op 53 / 149 · Softmax" and the button "Open this step in the Debugger ↗" (opens the Debugger page; tooltip "Open the Debugger at this op"). In Focus, also the button "Back to the Tower" |
| ROUTE OF THE DROP | Tower only. One row per finished block: the block, the token read most and its attention weight ("itself" on Embedding), and "dim 594 · -1.4457" (the dimension changed most and the change). The newest row stays in view. Until the first block is done, "Fills in as the drop passes each block.". Below: "Per block: the token the new token read most (attention weight, mean of the heads) and the dimension the block changed most. The yellow line on the tower joins these spots." |

### 6-9. Neural net

The whole network at once, as a tower with one floor per block, built from the real values of the newest token (the token being computed). It answers "which neurons fire for this token, and where do they get their input from?" while you step.

#### Title and legend

- Title: "Neural net · computing "token" (token #n)".
- Text under it: "Each floor is one block with its H attention heads, the D-dimensional residual stream and all F MLP neurons of the newest token. Floors light up from the bottom as you step; the current op is framed in yellow, grey floors are not computed yet."
- Legend under the stage: negative (blue) · positive (red) · not computed yet (grey).

#### The tower

| Part | What it shows |
| --- | --- |
| Floor | One block. Floors light up from the bottom as the token is computed |
| Attention heads (left) | One cylinder per head; height = the size (RMS) of the head's output. Heads switched off on the Experiment page are marked. Hover: "head h · output size (RMS) v" |
| Residual stream (middle) | One cell per dimension: the block's output, or the value after the attention half while the block is being computed |
| MLP neurons (right) | Every neuron of the block (3,072 in GPT-2, 1,536 in SmolLM2). Height and colour = the value after GELU / SwiGLU, red positive, blue negative, scaled to the 99th percentile of each floor (or one scale for all, below) |
| Ground floor | The embedding |
| Roof | The top-5 next-token candidates as bars; their list is shown above the roof in the order of the bars |
| Yellow frame | The block being computed, with the current op's name |
| Grey floor | Not computed yet for this token. Click it to run to it |
| Block name | Click: show only the floors up to this block. Click again: show every block |
| Column names above the tower | Get shorter, or are hidden, when the tower is far away so they do not overlap |
| Glowing bars | With "Light them up in the tower" on, every computed block lights up its own top 5 MLP neurons by rank (the 1st brightest, the 5th barely). Lit floors stay lit; the next token starts again from the bottom |

#### Mouse and keys

| Action | Effect |
| --- | --- |
| Left-drag | Moves or rotates, by the Drag choice (Move the first time; saved in `lsd.net3d.drag`) |
| Right-drag, or `Shift`+drag | The opposite of left-drag |
| Mouse wheel | Zoom in and out |
| Hover | The value of a neuron ("MLP neuron #n · value v"), a dimension or a head. A neuron's tooltip also says "double-click: pin / unpin · right-click: menu" |
| Click an MLP neuron | Selects it and draws its strongest connections (below) |
| Double-click an MLP neuron | Pins it, or takes its pin off |
| Right-click | Opens a menu at the cursor: "📌 Pin this neuron" or "✕ Remove this pin", "Show only up to block l" or "Show every block", "2D Select on block l" or "Back to 3D (Esc)". It closes on a choice, a click elsewhere, the wheel, Esc or a resize. When the pin list is full, the pin item notes "The pin list is full (20)…" |
| `Shift`+arrow keys | Move the selected neuron to the next neuron on the grid. A pin you have just placed travels with it (jumping over other pins); pins the selection only passes over stay where they are |
| `Shift`+`PageUp` / `PageDown` | The same neuron one block up or down |
| `Alt`+arrow keys | The same as `Shift`, but `Alt`+`←` is the browser's Back on other pages, so `Shift` is the safer habit |

Controls at the top left of the stage: **Drag** Move / Rotate, then **Whole** (tooltip "Show the whole tower"), **Side**, **Top**.

#### Left column

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Camera moves to the current block | Checkbox | On | Keeps your angle and slides to the block being computed (`lsd.net3d.follow`) |
| Same colour scale for every block | Checkbox | Off | Compares blocks on one scale instead of each floor's own 99th percentile (`lsd.net3d.shared`) |
| Connections drawn (strongest first) | Choice buttons 8 / 16 / 32 / 64 | 32 | How many connections of the selected neuron are drawn (`lsd.net3d.links`) |
| Floors shown | Menu | Every block | "Up to block l" hides the floors above that block, so its neurons are easy to click |
| Floor spacing | Slider 0.5–2 | 1 | Spreads the floors apart (`lsd.net3d.spacing`) |
| How to use the tower | Fold | Closed | The list of mouse and key controls |
| Where you are | Mini network | — | As in 1-9 |
| Select by number | Text box + **Select** + **Pin** | — | A block and a neuron number in one box: `17 1353`, `17,1353` or `block 17 · #1353` (the list format, so an entry can be copied and pasted). A hint above it shows an example and the model's ranges. Wrong format: "Type a block and a neuron number, e.g. 17 1353." Out of range: the valid ranges |

#### Right column

The cards, from the top:

| Card | Content |
| --- | --- |
| Selected neuron | Before a selection: "Click an MLP neuron (right part of a floor) to see its strongest connections and its weights." Then: block and number, **Value (after the non-linearity)**, the value before it (**Before GELU** for GPT-2, **gate · up** for SmolLM2), **Inputs** and **Outputs** (the 5 strongest each, weight × value = contribution, per dimension), and two links "Open <weight> <slice> on Weights ↗". Buttons: 📌 Pin / ✕ Unpin, "Show only up to block l", "2D Select on block l". If the block's MLP is not computed yet for this token: a note and "Run to block l's MLP". If the MLP is switched off on the Experiment page: "This MLP is switched off on the Experiment page: its output is set to 0." × clears the selection; the selection stays when you go to Weights and come back |
| Pinned neurons (n/20) | Shown when there are pins. Per pin: a box (draw its connections in the tower, in the pin's colour; two or three at once stay readable), its colour, "block l · #n" (click to select), ✎ (edit the block and number in place: Enter applies, Esc cancels; an existing pin is refused), the value for the token being computed ("–" when its block is not computed yet), × to remove. × in the heading removes every pin. Pins stay across steps, tokens and resets and are saved per model type (`lsd.net3d.pins.<arch>`) |
| Pinned neurons · experiments | 6-10 |
| Recent selections | The last 10 neurons picked in this run, newest first, with their value now, ✎ and a pin button. Click one to select it again. × in the heading or a reset clears the list |
| Most active neurons | A menu: "Follow the debugger (now block l)" or a block. **Light them up in the tower** (checkbox, on; `lsd.net3d.glow`). "Neurons with \|value\| > 1": count / total. The 5 neurons with the largest \|value\| (red or blue) for the token being computed, by rank, each with its pin colour if pinned and a pin button; click one to select it; hovering a row makes its bar glow brighter. **📌 Pin the top 3** (disabled with the tooltip "The top 3 are already pinned" when they are). Before the block's MLP is computed: "Shown once this block's MLP has been computed." |
| What is drawn | Neurons and dimensions (points), weights in the model, connections drawn now (inputs + outputs). Only the strongest connections of the selected neuron are drawn, because there are far too many weights to draw them all |
| Next-token candidates | The candidates with their probability (✓ = the token chosen), and **Open this step in the Debugger ↗** |

#### 2D Select

The focused or selected block shows a **2D Select** button at the far corner of its MLP neurons (also in the Selected card and the right-click menu). It turns that floor to face you as a flat grid, with the number of the first neuron of every 4th row on the left. Click a cell to select it; pinning works as in 3D (label button, double-click, right-click). **Back to 3D (Esc)** or `Esc` returns the camera to where it was.

#### When the pin list is full

Up to 20 neurons can be pinned. When the list is full, every way of pinning (the label's 📌 Pin, a double-click, the menu, Select by number, Pin the top 3) pins what fits and shows a notice next to the mouse (over the tower when it came from a key): "n neurons were not pinned: the list is full (20 pins).", with **Remove the oldest n pins and pin them** and **Keep the pins as they are**. Esc or a click outside closes it.

### 6-10. Neural net: experiments on pinned neurons

A card in the right column of the Neural net view, "Pinned neurons · experiments". It uses every pinned neuron (ticked or not), in pin order and with their pin colours. The work runs on the CPU in fresh models that share the weights and carry the run's own Experiment-page changes (ablation, steering); the debugger's run is never changed. Inputs and the last results are kept per run while the page is closed.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Switch off / Compare prompts | Tabs | Switch off | Chooses the experiment |
| Set to 0 / Set to its mean | Choice buttons | Set to 0 | Switch off only. 0 = zero ablation; mean = each neuron outputs its mean over the text at every token (mean ablation) |
| Run with N neurons held | Button | — | Reads the text read so far (prompt + tokens computed, or the prompt before the first step) twice: unchanged, and with the pinned neurons held at the chosen value at every token. Disabled with no pins or while running |
| B | Text box (2 lines) | empty | Compare prompts only. The second prompt. In a chat run it is wrapped in the same chat template and system text as the run |
| Compare | Button | — | Reads A (the run's text) and B and reads the pinned neurons' values at every token. Disabled with no pins, an empty B, or while running |
| Cancel | Link | — | Shown with "Computing… pass k / 2 (CPU)" while running; stops the computation |

#### Switch off result

| Part | Content |
| --- | --- |
| Value at the last token → held at | One row per pin: coloured dot, "block l · #n", value at the last token, → held value (0 or the mean) |
| Next token after "token" | Table Token / Before / Held / Δ pt: the top 8 tokens of either model, sorted by the probability before (temperature 1). ① marks the top token before, ★ a different top token after. Δ pt in percentage points, red = up, blue = down |
| Caption | Explains ①, ★ and Δ pt, and gives the KL divergence (nats) of the two distributions |

#### Compare prompts result

| Part | Content |
| --- | --- |
| A (this run) | The end of the run's text (full text in the tooltip) |
| Table Block · # / A / B / B − A | Each pin's value at the last token of each prompt (3 significant digits; full value in the tooltip) |
| Bar strips | Per pin, one row for A and one for B: one bar per token (newest 40), coloured up = positive, grey down = negative, both rows on one scale. The largest \|value\| is outlined and written under the row ("peak "token" value"). Hover a bar for "token i "text" · value" |

A result is marked "Out of date: the text, the pins or the setting changed since this result. Run again." when the run's text, the pins or the Switch-off setting changed. Errors (for example, B gives no tokens or the context limit is reached) are shown in an amber note.

---

## 7. Weights

### 7-1. Purpose and intent

The Weights page shows every parameter of the model (weights and biases). GPT-2 has 148 tensors (124,439,808 values in all); SmolLM2 has 272 tensors (134,515,008 values in all). For one tensor it shows a heatmap of the whole matrix, a 48 × 48 zoom, the distribution and statistics of the values, the values around a chosen position, and a description of the matrix's role. A follow feature automatically shows the weight used by the Debugger's current op.

### 7-2. When it is shown

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| No session | The list of weights and all displays can be used. The "Current op" row is not shown |
| A session exists | The "Current op" row is shown, and with follow on, the current op's weight is shown |

The step keys (1-6) work. They are disabled while the filter field has focus.

### 7-3. Layout

```
┌ Toolbar: weight name [shape] · N values | Whole matrix | Zoom 48 × 48 | ☑ Follow debugger | Selected [row, col] = value ┐
├ Current op row: Current op Block 5 · Q, K, V projection uses: [h.5.attn.c_attn.weight [768×2304]] [h.5.attn.c_attn.bias [2304]] ┤
├───────────────┬───────────────────────────────────────┬───────────────────┤
│ Left: Parameters │ Centre: heatmap                          │ Right: Distribution  │
│  [filter]        │                                       ├───────────────────┤
│  wte 50257×768   │                                       │ Values around the    │
│  wpe 1024×768    │                                       │ selection            │
│  …              │ Click to select a value. …              ├───────────────────┤
│                  │                                       │ What this matrix does │
└───────────────┴───────────────────────────────────────┴───────────────────┘
```

### 7-4. Toolbar

| Control (UI label) | Type | Default | Content / effect |
| --- | --- | --- | --- |
| Weight name and "[shape] · N values" | Display only | `wte.weight` at first (`embed_tokens.weight` for SmolLM2). The current op's weight while following | The tensor being shown |
| Whole matrix | Choice button | Selected | Shows the whole tensor as one heatmap |
| Zoom 48 × 48 | Choice button | — | Shows 48 rows × 48 columns around the selected position, one cell per parameter. Cannot be pressed for a one-dimensional tensor |
| Follow debugger | Checkbox | On (or the saved value) | 7-5. Tooltip "Show the weight used by the op the debugger is stopped at". The state is saved in `lsd.weightsFollow` |
| Selected [row, col] = value | Display only | [0, 0] | Position and value of the selected parameter (6 decimal places) |

### 7-5. Current op row and following

When a session exists, the following row is shown under the toolbar.

```
Current op Block 5 · Q, K, V projection uses: [h.5.attn.c_attn.weight [768×2304]] [h.5.attn.c_attn.bias [2304]]
```

| Element (UI label) | Content / effect |
| --- | --- |
| Current op | Heading |
| Block 5 · Q, K, V projection | The Debugger's current op |
| uses: | — |
| Weight buttons | The weights and biases (name and shape) the op uses. Pressing one shows that tensor. The one being shown is bright |
| no weights (this op only does arithmetic on the values) | For an op that uses no weights. With follow on, it continues "; showing the last weight used, h.5.attn.c_attn.weight" |

Behaviour when "Follow debugger" is on:

| Rule | Content |
| --- | --- |
| Tensor shown | The current op's weight (the `.weight` one; the bias if there is none) |
| Ops that use no weights | The weight of the last op that used one stays shown |
| When it switches | 0.2 seconds after a step stops. It does not switch while a key is held down or while Continue and the like are computing |
| When the browser tab is in the background | It does not switch |
| When it switches | The selected position goes back to [0, 0] |

### 7-6. Left: Parameters

| Control (UI label) | Type | Content / effect |
| --- | --- | --- |
| Parameters | Display only | Heading |
| N tensors | Display only | To the right of the heading. 148 for GPT-2, 272 for SmolLM2 |
| Filter, e.g. h.5.mlp | Input field | Keeps in the list only the tensors whose name contains the text typed (case-insensitive). The SmolLM2 example is `layers.5.mlp` |
| Tensor row | Button | Name (without the trailing `.weight`) and shape. Pressing it shows that tensor. The row being shown is highlighted. When the display changes, the list scrolls so that the row is visible. A cut-off name is shown in full in a tooltip |

#### GPT-2 tensors (one block; N is the block number)

| Name | Shape | Content |
| --- | --- | --- |
| `h.N.ln_1.weight` / `h.N.ln_1.bias` | 768 / 768 | γ / β of LayerNorm 1 |
| `h.N.attn.c_attn.weight` | 768×2304 | Q, K, V projection |
| `h.N.attn.c_attn.bias` | 2304 | Q, K, V bias |
| `h.N.attn.c_proj.weight` / `.bias` | 768×768 / 768 | Attention output projection |
| `h.N.ln_2.weight` / `h.N.ln_2.bias` | 768 / 768 | γ / β of LayerNorm 2 |
| `h.N.mlp.c_fc.weight` / `.bias` | 768×3072 / 3072 | MLP up-projection |
| `h.N.mlp.c_proj.weight` / `.bias` | 3072×768 / 768 | MLP down-projection |

Tensors outside the blocks: `wte.weight` (50257×768), `wpe.weight` (1024×768), `ln_f.weight` (768), `ln_f.bias` (768). In all 12 × 12 + 4 = 148. GPT-2 matrices are stored as `[in, out]` and are shown as stored.

#### SmolLM2 tensors (one block)

| Name | Shape | Content |
| --- | --- | --- |
| `layers.N.input_layernorm.weight` | 576 | γ of RMSNorm 1 |
| `layers.N.self_attn.q_proj.weight` | 576×576 | Query projection |
| `layers.N.self_attn.k_proj.weight` | 192×576 | Key projection (3 heads) |
| `layers.N.self_attn.v_proj.weight` | 192×576 | Value projection (3 heads) |
| `layers.N.self_attn.o_proj.weight` | 576×576 | Output projection |
| `layers.N.post_attention_layernorm.weight` | 576 | γ of RMSNorm 2 |
| `layers.N.mlp.gate_proj.weight` | 1536×576 | MLP gate |
| `layers.N.mlp.up_proj.weight` | 1536×576 | MLP up |
| `layers.N.mlp.down_proj.weight` | 576×1536 | MLP down |

Tensors outside the blocks: `embed_tokens.weight` (49152×576), `norm.weight` (576). In all 30 × 9 + 2 = 272. There are no biases. SmolLM2 matrices are stored as `[out, in]` and are shown as stored.

### 7-7. Centre: heatmap

| Element | UI label | Content |
| --- | --- | --- |
| Heading (normal) | Heatmap | — |
| Heading (squeezed) | Squeezed: each pixel shows the largest \|value\| it covers | When a matrix with more than 600 rows or 1,200 columns is shown whole |
| Heading (zoom) | Rows 120–167, columns 300–347 | The range shown |
| Right of the heading | blue negative · red positive · ±0.123 (99th pct.) | The reference value of the colour range |
| Column separators | Q / K / V | Every 768 columns in GPT-2's `c_attn.weight` |
| Note below | Click to select a value. In the zoom view each cell is one parameter. | — |

- A click selects the parameter at that position (in the squeezed view, the parameter nearest the click). "Selected" in the toolbar and "Values around the selection" on the right are updated.
- In the zoom view, the range shown follows when the selected position changes.
- A one-dimensional tensor is shown as a long, thin heatmap of one row.
- The common heatmap handling and colours are as in 1-8.

### 7-8. Right: distribution, surrounding values, role

#### Distribution

| Element | UI label | Content |
| --- | --- | --- |
| Heading | Distribution | — |
| Right of the heading | 1,769,472 values | Number of values in the tensor |
| Histogram | — | Counts in 48 bins from the minimum to the maximum. Bins below 0 are blue, 0 and above red. Hovering a bar shows "-0.123 … -0.098: 12345" (range and count) |
| Statistics | mean · std · min · max | Mean, standard deviation, minimum, maximum |

#### Values around the selection

| Element | Content |
| --- | --- |
| Heading | Values around the selection |
| Table | The values in 9 rows × 8 columns around the selected position. Row numbers on the left, column numbers on top. Background red for positive, blue for negative, darker for larger absolute values. The selected cell is highlighted |
| Clicking a cell | Selects that parameter and moves the table's range to centre on it |

#### What this matrix does

Heading "What this matrix does". A sentence describing the role of the tensor shown. The text for each tensor name is as follows.

| Name (pattern) | Description (UI text) |
| --- | --- |
| `wte` | Token embedding: one 768-number row per token (50,257 rows). Also used as the output matrix that turns the final vector into logits. |
| `wpe` | Position embedding: one 768-number row per position (0 to 1023), added to the token embedding. |
| `ln_N.weight`, `ln_f.weight` | LayerNorm gain γ: multiplies each dimension after normalisation. |
| `ln_N.bias`, `ln_f.bias` | LayerNorm bias β: added to each dimension after normalisation. |
| `c_attn.weight` | Q, K, V projection. Columns 0–767 make the query, 768–1535 the key, 1536–2303 the value; each split into 12 heads of 64 columns. |
| `c_attn.bias` | Bias added to Q, K and V. |
| `attn.c_proj.weight` | Attention output projection: mixes the 12 heads (768 → 768). |
| `attn.c_proj.bias` | Bias of the attention output projection. |
| `c_fc.weight` | MLP up-projection: each of the 3,072 columns is one neuron's input pattern. |
| `c_fc.bias` | MLP neuron biases (3,072). |
| `mlp.c_proj.weight` | MLP down-projection: each of the 3,072 rows is what one neuron writes back to the residual stream. |
| `mlp.c_proj.bias` | Bias of the MLP down-projection. |
| `embed_tokens` | Token embedding: one 576-number row per token (49,152 rows). Also used as the output matrix that turns the final vector into logits. There is no position embedding: positions enter through RoPE. |
| `input_layernorm` | RMSNorm 1 gain γ: multiplies each dimension after dividing by the root mean square. RMSNorm has no bias β. |
| `post_attention_layernorm` | RMSNorm 2 gain γ (before the MLP). No bias β. |
| `norm.weight` | Final RMSNorm gain γ, applied after the last block. |
| `q_proj` | Query projection, stored [out, in] = [576, 576]: rows 0–63 are query head 0, 64–127 head 1, … (9 heads). |
| `k_proj` | Key projection [192, 576]: only 3 key heads of 64 rows (grouped-query attention); each is shared by 3 query heads. |
| `v_proj` | Value projection [192, 576]: 3 value heads of 64 rows, shared like the keys. |
| `o_proj` | Attention output projection [576, 576]: mixes the 9 heads. Columns h·64 to h·64+63 read head h. |
| `gate_proj` | MLP gate [1536, 576]: each row is one neuron's gate pattern. SiLU of the result decides how much of the up value passes. |
| `up_proj` | MLP up [1536, 576]: each row is one neuron's input pattern (the value that the gate lets through). |
| `down_proj` | MLP down [576, 1536]: each column is what one neuron writes back to the residual stream. |

### 7-9. Other places that open the Weights page

| Place | Control | Tensor opened |
| --- | --- | --- |
| Debugger | Weight buttons in the title row (3-6) | That button's tensor |
| Debugger | Names under "weights used" in the watch (3-8) | The tensor of that name |
| Network | The wte, wpe, ln_f and logits rows on the left (4-5) | That row's tensor |
| Network | Boxes with weights in the block diagram (4-6) | That tensor of that block |

When opened from another page, the specified tensor is shown.

---

## 8. Analysis

### 8-1. Purpose and intent

The Analysis page summarises the model's internal state in three ways.

| Tab (UI label) | What it shows |
| --- | --- |
| Logit lens | For each token position, the top next-token candidate and its probability when each block's output is sent through the final norm and the output matrix |
| All attention heads | The attention probabilities after Softmax of every head of one block |
| MLP neurons | The values after the activation function of one block's MLP, and the top neurons |

### 8-2. When it is shown

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| No session | "No session yet" and "Start a run from Home first." |
| Logit lens, before any pass has reached the final norm | "Run at least one full pass (to the Final LayerNorm) first." |
| All attention heads, attention of the block not yet computed | "This block has not run yet." |
| MLP neurons, MLP of the block not yet computed | "This block's MLP has not run yet." |

The step keys (1-6) work.

### 8-3. Tabs

| Control | Type | Default | Effect |
| --- | --- | --- | --- |
| Logit lens / All attention heads / MLP neurons | Tabs | Logit lens | Switches the display. Leaving for another page and coming back returns to Logit lens |

### 8-4. Logit lens

#### Layout

```
Logit lens: the top next-token guess at every layer     green = more confident · last update: 1 new column computed, 9 reused
Each cell sends … (description)
NEW columns were … (description)
┌────────────────────────────────────────────────────────┬─────────────────────────┐
│ block \ token     ␣The   ␣capital  ␣of   ␣France  ␣is     │ Top 5 for the hovered cell │
│                  cached  cached   cached cached   new     │                         │
│ embedding         …                                      │  1 ␣Paris ▇▇▇▇ 41%       │
│ after 0           …                                      │  2 ␣the   ▇▇   12%       │
│ …                                                        │  …                      │
│ 12 (output)       …                        ␣Paris 41%     │                         │
└────────────────────────────────────────────────────────┴─────────────────────────┘
Columns [5] [10] [16]   Each cell scores all 50,257 tokens, so wide tables take a few seconds.
```

#### Heading and description

| Element | UI text |
| --- | --- |
| Heading | Logit lens: the top next-token guess at every layer |
| Right of the heading | green = more confident |
| While computing | " · computing the new column…" |
| After an update | " · last update: 1 new column computed, 9 reused" |
| Description 1 | Each cell sends the residual stream at that block straight through the final LayerNorm and the output matrix. Early blocks often echo the input; the answer forms in later blocks. (For SmolLM2, "final RMSNorm") |
| Description 2 | NEW columns were computed by the model in the latest pass. CACHED columns (greyed) are earlier tokens: the model reuses their stored values instead of recomputing them, so their cells never change. This is the KV cache at work. |

#### Table

| Element | Content |
| --- | --- |
| Top-left cell | block \ token |
| Columns | The "Columns" number of positions, ending at the newest token. Each column heading is that token. The result of predicting the next token at that position |
| Column badges | new (green frame; computed in the latest pass) / cached (grey; computed for an earlier token) |
| Rows | From the top: "embedding", "after 0", "after 1" …; the last row is "12 (output)" ("30 (output)" for SmolLM2). The last row is bold and equals the model's actual prediction |
| Cell | The top candidate token at that position and layer, and its probability (%). The darker the green background, the higher the probability. Cells with a high probability have black text |
| Hovering a cell | The right panel shows that cell's top 5 candidates (bars and probabilities) |

The right panel's heading is "Top 5 for the hovered cell"; with nothing hovered it shows "Hover a cell.".

#### Columns

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Columns | Display only | — | Heading |
| 5 / 10 / 16 | Choice buttons | 10 | Changes the number of columns shown |
| Each cell scores all 50,257 tokens, so wide tables take a few seconds. | Display only | — | 49,152 for SmolLM2 |

Columns computed once are kept; when a new token is generated, only the new column is computed.

#### Special tokens in the table

A cell whose top guess is a special token (`<|endoftext|>`, `<|im_end|>` …) has a dotted frame but no label (the cells are narrow). Hovering over the token shows its ID and meaning. The "Top 5 for the hovered cell" list shows the label as in the Debugger (3-10).

#### Tracking one token

The **Track one token** card in the right column (under the top 5) takes one token: type it (a leading space is part of the token, so ` Ottawa` and `Ottawa` differ; `#N` picks token id N) and press **Track** or Enter, or press **⌖** next to a token of the top 5. More than one token gives an error that says how many tokens the text is. While a token is tracked:

- every cell shows **⌖N**, the token's rank over the whole vocabulary at that depth and position;
- a table shows, for the picked column (the last one at first; click a column heading to pick another), each depth (0 = embedding, n = after block n − 1, last = output) with the token's probability and rank. Below 0.01% the probability shows as "<0.01%" (not zero), and the rank says how far down it is;
- **Stop tracking** ends it. The tracked token is shared with the Experiment page (9-7) and is dropped when another model is loaded.

### 8-5. All attention heads

#### Layout

```
Block 5: attention probabilities of all 12 heads (following the debugger)          10 tokens
[Follow debugger] [0] [1] [2] … [11]
┌Head 0───┐ ┌Head 1───┐ ┌Head 2───┐ ┌Head 3───┐ …
│ ◣       │ │ ◣       │ │ ◣       │ │ ◣       │
└─────────┘ └─────────┘ └─────────┘ └─────────┘
(description)
```

| Element | UI text | Content |
| --- | --- | --- |
| Heading | Block 5: attention probabilities of all 12 heads (while following, " (following the debugger)" is added at the end) | — |
| Right of the heading | 10 tokens | Number of tokens |
| Small heatmaps | Head 3 (for SmolLM2, "Head 3 · reads K/V head 1") | Each head's probabilities after Softmax. Rows are the attending token, columns the attended token; the upper right is masked. For SmolLM2 the frame has the colour of the GQA group |
| Cache note | Grey rows are earlier tokens reused from the cache; rows below the green line were computed in the latest pass. | From the second token on |
| GQA note (SmolLM2) | Grouped-query attention: heads with the same frame colour share one key/value head (3 query heads per K/V head). They read the same keys but can still attend differently. | — |
| Pattern note | Look for patterns: a bright diagonal just below the main one = “previous token” head; a bright first column = attending to the first token (often used as a resting place). | — |

#### Choosing the block

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Follow debugger | Choice button | Selected | Shows the block the Debugger is in. When it is outside a block, the last block it was in |
| 0 to 11 (0 to 29 for SmolLM2) | Choice buttons | — | Fixes the display to that block |

### 8-6. MLP neurons

#### Layout

```
Block 5 MLP: most active neurons after GELU (following the debugger)     41 of 3,072 neurons above 0.5
[Follow debugger] [0] [1] … [11]
▁▁▁▂▁▇▁▁▁▃▁ … (every neuron, a one-row heatmap)                    │ Token position
#1234  ▇▇▇▇▇▇▇  3.21                                       │ [␣The][␣capital]…[␣is]
#567   ▇▇▇▇▇    2.40                                       │
… (top 20)                                                  │ (description)
```

| Element | UI text | Content |
| --- | --- | --- |
| Heading | Block 5 MLP: most active neurons after GELU ("after SwiGLU" for SmolLM2) | While following, " (following the debugger)" is added at the end |
| Right of the heading | 41 of 3,072 neurons above 0.5 | Number of neurons whose value is above 0.5 |
| One-row heatmap | — | The values of every neuron (3,072 for GPT-2, 1,536 for SmolLM2) at the chosen position |
| Top list | — | The 20 neurons with the largest values: number (#1234), bar, value |
| Token position (right panel) | Token position | A row of token chips. Pressing one switches to the values at that position. Defaults to the last token |
| Description (GPT-2) | Each neuron is one column of mlp.c_fc.weight (its input pattern) and one row of mlp.c_proj.weight (what it writes back). Open them on the Weights page to see the actual numbers. | — |
| Description (SmolLM2) | Each neuron is one row of mlp.gate_proj.weight and of mlp.up_proj.weight (its input patterns) and one column of mlp.down_proj.weight (what it writes back). Open them on the Weights page to see the actual numbers. | — |

Choosing the block works as in All attention heads (8-5).

---

## 9. Experiment

### 9-1. Purpose and intent

The Experiment page intervenes in the model's computation and shows how the generated text and the probability of each token change, compared with the unmodified model. It also runs six well-known interpretability studies, each with a 3D view (9-15 to 9-19, 9-23, 9-25), switches every head off in turn (9-27) and measures the attention sink (9-24). The tabs are grouped (9-2).

| Tab (UI label) | Tooltip | Intervention |
| --- | --- | --- |
| Switch off or scale parts | Multiply the output of heads, attention or MLPs by a factor (0 = switch off) and compare with the unmodified model | Multiplies the output of chosen parts (attention heads, a block's whole attention output, a block's MLP) by a factor. Factor 0 switches the part off (ablation) |
| Add a direction (steering) | Add the difference of two prompts to the residual stream at one block, with several strengths, and compare the texts | Builds a direction vector A − B from two short strings A and B, and adds it, at several strengths, to the residual stream entering a chosen block |
| Logit attribution | Split the answer’s logit into the share each head and MLP wrote directly (one run) | None: splits the logit of one run into the share of each part (9-16) |
| Induction heads | Feed a random sequence twice and find the heads that copy what came next the first time | A random sequence fed twice; optionally one head switched off (9-17) |
| Input importance | Hide each token of the prompt in turn and see how much the answer depends on it | Each prompt token replaced by a space or removed, one at a time (9-18) |
| Residual trajectory | Draw how a token’s internal vector moves through the blocks, on its three main directions | None: projects the residual stream onto its main directions (9-19) |
| Find a direction | Run two groups of sentences, take the difference of their averages at every block, and see where it separates them best | None: builds a direction from two groups of sentences (9-21); it can then be added in the Steering tab or drawn in the Residual trajectory tab |
| Knock out each head | Switch off every head, every attention layer and every MLP in turn, and rank them by how much the answer drops | Each head, each block's whole attention and each MLP set to 0 or to its mean, one at a time (9-27) |
| Attention sink | See how many heads park their attention on the first token, and what happens when the first token changes or is hidden | `<\|endoftext\|>` put in front; the first token hidden from every head (9-24) |
| Factual recall | Add noise to the subject of a fact, put back one place at a time, and see where the answer comes back (causal tracing) | Noise on the subject's embeddings; one place at a time put back from the clean run (9-25) |
| Position | Put the same word at other positions, swap the word order, and see how the model stores positions | None: the same word at several positions, two word orders, and the position embeddings or RoPE in 3D (9-23) |
| Tokenization | See how ways of writing the same thing are cut into tokens, and feed a text cut the unusual way | None: runs each way of writing once; can feed a text as unusual tokens (9-26) |
| Sampling | Generate from the same prompt many times with up to three sampling settings and compare what comes out | None: only the sampling settings and seeds change (9-22) |
| Distillation | Two students (vectors of scores) learn the model's next-token distribution on one prompt: one from its top answer only, one from the whole distribution | None: the model is only read once (9-28) |
| What if (formulas) | Change formulas of the model and compare with the original model: texts, next-token KL, entropy and rank, the inside of the model, a sweep of one number | Formulas of chosen ops, in one block or all blocks (9-29) |

### 9-2. When it is shown, and common rules

| State | Display |
| --- | --- |
| Model not loaded | Cannot be opened, because the tab cannot be pressed |
| Model loaded | Every control can be used, with or without a session |

| Rule | Content |
| --- | --- |
| Remembered tab | The chosen tab is saved per model (`tab` in `lsd.experiment.<model>`) |
| Switching tabs while running | While any run is going, the other tabs cannot be pressed |
| Runs continue | A run continues when you move to another page, and its results are kept |
| Prompt | Uses the same text (`lsd.text`) and prompt format (`lsd.chat.<model>`) as Home. A change on either page shows on both. The system message set on Home is used |
| Generation settings | Uses Home's temperature, Top-k, Top-p and seed. Max output tokens is this page's own value (1 to 200, default 10). When "Temperature 0" is on, the temperature is 0 |
| Saved settings | This page's settings are saved per model in `lsd.experiment.<model>`; part factors in `lsd.ablation.<model>` |
| Keys | The step keys do not work (1-6) |
| Reuse of the unmodified result | The unmodified model's output is kept while the prompt and settings stay the same, and reused by the next comparison |
| Errors | An error during a run is shown in red above the results area |

#### Tab row

```
┌ Switch parts off ───────────────────────────────────────────┐┌ Directions ──────────────────┐┌ Read the inside ──────────────────────────────────────────────────────────────────────────────┐┌ Input ───────────────────────┐
│ [Switch off or scale parts] [Knock out each head] [Swap in values (patching)] ││ [Add a direction (steering)] [Find a direction] ││ [Logit attribution] [Factual recall] [Induction heads] [Attention sink] [Residual trajectory] ││ [Input importance] [Position] │
                                                                     ⤓ Save CSV  Copy table  ⤓ Save log (n)  Clear log
```

The tabs are in seven groups, in learning order, each in a frame with a small heading: **Switch parts off**, **Change formulas**, **Directions**, **Read the inside**, **Input**, **Output** and **Train a student**. A group with no tab yet (Output) is not shown. When the row is too narrow, whole groups wrap to the next line. In a window up to 600 px wide (a phone), a **Group** drop-down (each group with its number of tabs) replaces the headings and only the tabs of the chosen group are shown; picking a group opens its first tab. While a run is going, the drop-down and the other tabs cannot be used.

The toolbar and the area below it depend on the chosen tab.

---

### 9-3. Layout of the "Switch off or scale parts" tab

```
┌ Toolbar: ▶ Compare | ✓ Temperature 0 | Max output tokens [10] | A click applies [×0 (off)][×0.5][×2][×−1][Factor 1.5] | Open in Debugger | Switch all back on | status ┐
├ Progress bar (only while running) ──────────────────────────────────────────────────────┤
├──────────────────────────────────┬────────────────────────────────────────────┤
│ Parts to switch off or scale (grid) │ Results                                      │
│     0 1 2 … 11   Attn MLP          │  Generated text (Unmodified / Parts off, Changed)│
│ B0  □ □ □ … □    □    □            │  Probability of the unmodified model's token,  │
│ B1  □ × □ … □    □    □            │  at each position                             │
│ …                                │  Position #N top 5                            │
│ Legend, note, (SmolLM2) K/V group   │                                            │
├──────────────────────────────────┤                                            │
│ Prompt (shared with Home)          │                                            │
│ Example (indirect object task)     │                                            │
│ Tokens · settings line             │                                            │
└──────────────────────────────────┴────────────────────────────────────────────┘
```

### 9-4. "Switch off or scale parts": toolbar

| Control (UI label) | Type | Default / range | Effect | When it cannot be pressed |
| --- | --- | --- | --- | --- |
| ▶ Compare | Button | — | Generates from the same prompt with the unmodified model and with the model with factors applied, and shows the results on the right. Tooltip "Run the unmodified model and the model with parts switched off on the same prompt, and compare". Becomes "■ Cancel" while running | The prompt is empty |
| ■ Cancel | Button | — | Stops the run. The results are not updated | — |
| Temperature 0 | Toggle | On ("✓ Temperature 0") | When on, both models always take their most likely token. When off, Home's temperature, Top-k and Top-p are used. Tooltip "Temperature 0: both models always take their most likely token". Shared with the steering tab | — |
| Max output tokens | Number field (integer) | 10, range 1 to 200 | Number of tokens each comparison generates. Separate from Home's value of the same name. Values above 200 become 200; an empty field becomes 1 when it loses focus. Shared with the steering tab | — |
| A click applies | Display only | — | The name of the following group of choice buttons. Tooltip "The factor a click multiplies the part's output by: 0 switches it off, 1 leaves it as it is, 0.5 weakens it, 2 strengthens it, −1 turns it around. Range −5 to 5." | — |
| ×0 (off) | Choice button | Selected | A click in the grid sets factor 0 | — |
| ×0.5 | Choice button | — | A click in the grid sets factor 0.5 | — |
| ×2 | Choice button | — | A click in the grid sets factor 2 | — |
| ×−1 | Choice button | — | A click in the grid sets factor −1 | — |
| Factor | Choice button + number field | 1.5, range −5 to 5, step 0.1 | Focusing the field or changing its value selects this factor. The value is clamped to −5 to 5 and rounded to 3 decimal places | — |
| Open in Debugger | Button | — | 9-8 | While running (tooltip "Wait until the run has finished"); the prompt is empty ("Type a prompt first"). Tooltip when it can be pressed: "Step through the run with these parts switched off; the candidates show the unmodified model next to it" |
| Switch all back on | Button | — | Sets every part's factor back to 1. Home's "Switched off: …" / "Changed: …" tags disappear too | No part is changed |
| Status | Display only | — | Below | — |

The chosen factor is saved as `scale` in `lsd.experiment.<model>`.

#### Status display

| State | Display |
| --- | --- |
| Nothing changed | Nothing switched off or scaled |
| Every factor is 0 | Red tag "Switched off: heads 9.6, 9.9, 10.0" |
| Some factor other than 0 | Red tag "Changed: heads 9.6 ×0.5 · MLP of block 5 ×2" |
| Running | The stage name and " · token 3 of 10…", for example "Unmodified model · token 3 of 10…" |

The format of the tag list is the same as on Home (2-5; more than 6 of a kind are shortened). The stage name changes in this order while running.

| Stage (UI text) |
| --- |
| Unmodified model |
| Model with parts switched off |
| Reading the unmodified text with parts switched off |

When the unmodified result is reused, the first stage is skipped.

#### Progress bar (common to both tabs)

Shown under the toolbar only while running.

| Element | Content |
| --- | --- |
| Bar | Overall progress. Split equally between the stages; within a stage it advances with the share of finished tokens. It never goes back |
| Text | "42% · 3 s so far · about 4 s left". The remaining seconds are shown once progress passes 3% |
| Name | Progress |

### 9-5. "Switch off or scale parts": the parts grid

#### Heading

| Element | UI text |
| --- | --- |
| Heading | Parts to switch off or scale |
| Right of the heading | 3 heads · 0 attention · 1 MLP |

The right of the heading counts the changed parts of each kind.

#### Grid structure

| Element | Content |
| --- | --- |
| Rows | Blocks. Row headings B0 to B11 (B0 to B29 for SmolLM2) |
| Columns | Heads 0 to 11 (0 to 8 for SmolLM2), a gap, Attn (the block's whole attention output) and MLP (the block's MLP) |
| Colour of head column headings | For SmolLM2, the colour of the GQA group. The cells' underline has the same colour |
| Cell text | Factor 1 (unchanged) is empty. Factor 0 is "×". Other factors are numbers (0.5 is ".5", −1 is "−1", −0.5 is "−.5") |
| Cell colour | The four kinds of the legend below |

#### Clicking

| Where | Effect | Tooltip |
| --- | --- | --- |
| A head cell | Sets the chosen factor on that head of that block. If it already has that factor, puts it back to 1 | Block 9, head 6 (with the current factor: " (off)" for 0, otherwise like " (×0.5)") |
| A head column heading (0 to 11) | Sets the chosen factor on that head in every block. If every block already has that factor, puts them all back to 1 | Head 3 in every block (SmolLM2 adds " (K/V group 1)") |
| A row heading (B0 …) | Sets every head of that block by the same rule | All heads of block 5 |
| An Attn cell | Sets the chosen factor on the whole attention output of that block. If it already has that factor, puts it back | Whole attention output of block 5 |
| An MLP cell | Sets that block's MLP by the same rule | MLP of block 5 |

#### Legend and note

| Legend (UI label) | Factor |
| --- | --- |
| off (×0) | 0 |
| weaker (0 to 1) | Above 0 and below 1 |
| stronger (over 1) | Above 1 |
| turned around (below 0) | Below 0 |

Note under the legend:

> Click a cell to multiply that head's output by the factor chosen above (× = 0, switched off). Click it again with the same factor to put it back. Click a block number for all its heads, a head number for that head in every block. **Attn** changes the whole attention output of a block, **MLP** its MLP. The residual connections stay.

#### K/V group switch (SmolLM2 only)

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Click switches the whole K/V group (3 heads) | Toggle | Off | When on, a click on a head cell sets the factor, by the same rule, on the three heads that share one key/value head. When on, "✓" is shown in front |

#### Where the factor is applied

| Part | Value multiplied |
| --- | --- |
| Head (l, h) | The 64 columns of head h in block l's "Weighted sum of values", before the output projection. The attention pattern (Softmax) does not change |
| Attn (block l) | The result of block l's attention output projection (including the bias, for GPT-2) |
| MLP (block l) | The result of block l's MLP down projection (including the bias, for GPT-2) |

The residual connections do not change. Factors are fixed for one run; cache rows computed for earlier tokens were computed with the same factors.

### 9-6. "Switch off or scale parts": prompt

| Control (UI label) | Type | Content / effect |
| --- | --- | --- |
| Prompt | Display only | Heading |
| N tokens · shared with Home | Display only | Right of the heading |
| Chat template / Raw text | Choice buttons | SmolLM2 only. The same value as Home's prompt format |
| Prompt field | Text area | The same text as Home. Placeholder "A question in English" (chat) / "The start of a text in English" (raw text) |
| Example | Display only | Heading of the example. To its right, "indirect object: who gets the drink?" |
| “When Mary and John went to the store, John gave a drink to” | Button | Puts this sentence in the prompt. For SmolLM2, switches to raw text |
| … and switch off the name mover heads 9.6, 9.9, 10.0 | Button (GPT-2 only) | Puts the sentence above in the prompt and replaces the part settings with factor 0 on heads 9.6, 9.9 and 10.0 only |
| … and switch off the S-inhibition heads 7.3, 7.9, 8.6, 8.10 | Button (GPT-2 only) | Puts the sentence above in the prompt and replaces the part settings with factor 0 on heads 7.3, 7.9, 8.6 and 8.10 only |
| Token chips | Display only | The prompt's tokens |
| Settings line | Display only | Below |

"9.6" means head 6 of block 9.

Note under the example (GPT-2):

> A classic task from interpretability research: GPT-2 small answers “ Mary” (44.6%). Wang et al. (2022) found the heads that do this.
> · **name mover heads 9.6, 9.9, 10.0**: They copy the name “Mary” to the output. Off: p(“ Mary”) falls from 44.6% to 25.2% and “ them” becomes the top token.
> · **S-inhibition heads 7.3, 7.9, 8.6, 8.10**: They tell the name movers to ignore the repeated name “John”. Off: p(“ Mary”) falls to 34.2% and p(“ John”) rises from 6.0% to 15.5%.
> Switching off only 9.6 and 9.9 raises p(“ Mary”) slightly (47.5%): other heads take over. Switching heads off with 0 is a blunt tool, which is part of what you can see here.

Note under the example (SmolLM2): "A classic task from interpretability research, studied on GPT-2 small. Switch heads off and see which ones change the answer “ Mary”."

Settings line (both tabs):

| Condition | UI text |
| --- | --- |
| Temperature 0 on, or a temperature of 0 | Settings: temperature 0 (greedy) · seed 42 · max 10 output tokens. Sampling settings come from Home; both runs use the same seed, so any difference comes from the parts you changed. |
| Otherwise | Settings: temperature 0.8 · top-k 40 · top-p 0.95 · seed 42 · max 10 output tokens. (The rest is the same. When Top-k is 0, "top-k off") |

### 9-7. "Switch off or scale parts": results

#### Before a comparison

The heading "Results" and "Switch some parts off or scale them, then press **▶ Compare**. Both models generate from the prompt; the texts, the probability of each token and the top candidates are shown here."

#### When the results are stale

If part factors, the prompt or the settings change after a comparison, a yellow notice is shown above the results. The results shown belong to the earlier conditions.

> The parts, prompt or settings changed since this comparison. Press ▶ Compare to update it.

#### Generated text

```
Generated text                          the texts differ from token #2 (red) · 2.4 s
Unmodified   [␣Mary] [.] …
Parts off    [␣them] [.] …
Switched off: heads 9.6, 9.9, 10.0
```

| Element | UI text | Content |
| --- | --- | --- |
| Heading | Generated text | — |
| Right of the heading | "the two texts are the same" or "the texts differ from token #2 (red)", and the time taken (seconds). With GPU picked on Settings: " · GPU" (blue) when the GPU computed it, or " · CPU (the GPU failed)" (yellow) when the GPU failed during the job and the CPU finished it. | — |
| Label of row 1 | Unmodified | The tokens generated by the unmodified model |
| Label of row 2 | Parts off (when every factor is 0) / Changed (when some factor is not 0) | The tokens generated by the model with factors applied |
| Chip colours | — | The first differing token is red. Tokens before it, the same in both, share one colour. Tokens after it are shown as distinct |
| Bottom line | "Switched off: …" or "Changed: …" | The list of parts used in the comparison (up to 20 of each kind) |

#### Probability of the unmodified model's token, at each position

```
■ unmodified  ■ parts off · click a position
 ┃▌  ┃▌  ┃ ▌ …
␣Mary  .   ␣She
44.6%  …
25.2%
KL 0.31
```

| Element | UI text | Content |
| --- | --- | --- |
| Heading | Probability of the unmodified model's token, at each position | — |
| Legend | "■ unmodified" (blue) and "■ parts off · click a position" (red; "changed · click a position" when some factor is not 0) | — |
| Bar pairs | — | For each token the unmodified model generated: its probability in the unmodified model (blue) and in the model with factors applied (red) |
| Under the bars | — | The token, the unmodified probability, the changed probability and "KL 0.31" (the KL divergence of the two whole distributions; 0 means identical) |
| Hovering a bar | "#1 “ Mary”: 44.6% → 25.2% (−19.44 pts) · rank #1 → #2 · KL 0.312" | — |
| Clicking a bar | — | Selects that position and shows it in "Position #N" below. Defaults to the position with the largest KL |
| Note | The changed model reads the unmodified model's text, so every position can be compared even after the free texts differ. Under each token: its probability in the unmodified model, in the changed one, and the KL divergence (how different the two whole distributions are; 0 = identical). Mean 0.123, largest at #1. | Mean and largest are KL values |

Probability format: 99.5% and above as an integer ("100%"), 10% and above with 1 decimal place, below that with 2 decimal places.

#### Top 5 at position #N

```
Position #1: “ Mary”                  44.6% → 25.2% (−19.44 pts) · rank #1 → #2 · KL 0.312 · temperature 1
rank  unmodified   p      parts off   p
1     ␣Mary     44.6%   ␣them    28.1%
2     ␣John     6.0%    ␣Mary    25.2%
…
```

| Element | UI text |
| --- | --- |
| Heading | Position #1: “ Mary” |
| Right of the heading | 44.6% → 25.2% (−19.44 pts) · rank #1 → #2 · KL 0.312 · temperature 1 |
| Columns | rank / unmodified / p / parts off (or changed) / p |

Probabilities are at temperature 1. The token the unmodified model chose is highlighted in both columns.

#### Same token in both runs: change in points and rank

The right of the "Position #N" heading shows the probability of the unmodified model's token in both runs, then the difference in percentage points ("changed − unmodified", from the unrounded values, 2 decimals), then the token's rank in each run over the whole vocabulary: `44.6% → 25.2% (−19.44 pts) · rank #1 → #2 · KL 0.312 · temperature 1`. Rank = 1 + the number of tokens with a higher probability (ties share a rank; temperature 1). The tooltip of each bar gives the same.

In the top-5 table the rows are ranks, so the two tokens of a row can differ: do not subtract across a row. Under each probability a small line gives the same token in the other run: "→ 25.2% · #2" under an unmodified token (its probability and rank in the changed run), "← 44.6% · #1" under a changed-run token. A result kept from before this was recorded shows "not recorded". A note under the table says this. The same applies to the steering comparison (9-11) and every tab that uses this per-position view. Special tokens are shown as in 3-10. The CSV export is unchanged.

#### While a result is recomputed, cancelled or failed

The result column of every tab (Switch off or scale, Patching, Steering, Attribution, Induction, Occlusion, Trajectories) shows the state of its result:

| State | Display |
| --- | --- |
| Recomputing with a result already shown | Blue notice "Recalculating… The result below is the previous one." and the previous result dimmed |
| Patching and Occlusion (their result fills in as they run) | "Calculating… The result fills in as it runs." (not dimmed) |
| Cancelled | Orange notice "This run was cancelled. The result below is the previous one." (Patching / Occlusion / a What if sweep that has filled in some values: "… The result below is incomplete.") |
| Failed | The error, and "This run failed. The result below is the previous one." (Patching / Occlusion / a What if sweep that has filled in some values: "… is incomplete.") |
| Finished | No notice |

For screen recording and automation the column element (`.respane`) has `data-result-state` = `empty` (never run), `running`, `fresh`, `stale` (inputs changed since), `cancelled` or `error`, `data-run-id` (the number of runs of that tab started so far; +1 at the start of each run) and `aria-busy` while running. A run has finished when `data-run-id` has gone up and `data-result-state` is `fresh`.

#### Tracking one token

Under the top 5, the **Track one token** card works as on the logit lens (8-4): type a token or press **⌖** next to any token of the top-5 table. For every position, a table shows the token at that position, the tracked token's probability and rank (whole vocabulary, temperature 1) in the unmodified run and in the changed run, the change in points and, when a result is held, its probability and rank in the held result. Click a row to pick that position. The same card is under the comparison of the Steering tab (9-13). Results made before this version show "Run it again to track a token".

#### Holding a result

**Hold this result** (Button, above the bars) keeps the result shown in memory (one only; not saved, lost on reload). While a result is held, a dashed card above the bars shows **Held:** with its description (the change and the first token's probability), **Hold this one instead** and **Release**. For the position picked it shows "#N "token": held p → now p (± pts)" and the ranks; a yellow line on each bar marks the held probability of that position's token. When the held result read another input text, the card says "This result read a different input text from the held one". A held result from the other tab (switch off ↔ steering) is marked with its tab. Loading another model releases it and says so once.

### 9-8. "Switch off or scale parts": Open in Debugger

Pressing "Open in Debugger" in the toolbar does the following, in order.

1. Generates from the same prompt with the unmodified model (reusing a kept result if there is one; the progress bar is shown).
2. Creates a new session with the current part factors, opens the Debugger page and stops at the first op (Embedding).

In this session the Debugger shows the following in addition.

| Place | Display |
| --- | --- |
| Toolbar | The "Switched off: …" or "Changed: …" tag (3-4) |
| Tree | The block tags "OFF N" and "× N", and the op tags "OFF" and "×…" (3-5) |
| Current op | A red note (3-6) |
| Next-token candidates | The comparison columns "T=1 · parts off / unmodified" (3-10) |

Network, 2D, 3D and the mini network diagram also mark the changed parts (1-9, chapters 4, 5 and 6).

---

### 9-9. Layout of the "Add a direction (steering)" tab

```
┌ Toolbar: ▶ Generate at each strength | ✓ Temperature 0 | Max output tokens [10] | Open in Debugger | status (time taken) ┐
├ Progress bar (only while running) ───────────────────────────────────────────────┤
├──────────────────────────────────┬──────────────────────────────────────┤
│ Direction A (added)  [Love     ]     │ Text at each strength                     │
│ Direction B (subtracted) [Hate ]     │  −1   I think that you are …              │
│ Block it enters [0][1]…[6]…[11]      │  −.5  I think that you are …              │
│ Strength −4 ──●── +4 [1]            │   0   I think that you are … · unmodified │
│ [5 strengths] [1 strength]          │  +.5  I think that you are …              │
│ The vector A − B                    │  +1   I think that you are …  ← selected  │
│  length / residual stream (average) │ Strength +1 compared with strength 0       │
│  Raises / Lowers                    │  (probability bars, top 5)                │
│ Picture of the vector (2D)          │                                      │
│ ▸ How it works                      │                                      │
├──────────────────────────────────┤                                      │
│ Input prompt (shared with Home)     │                                      │
│ Examples (3)                        │                                      │
│ Tokens · settings line              │                                      │
└──────────────────────────────────┴──────────────────────────────────────┘
```

### 9-10. "Steering": toolbar

| Control (UI label) | Type | Default / range | Effect | When it cannot be pressed |
| --- | --- | --- | --- | --- |
| ▶ Generate at each strength | Button | — | Builds the vector A − B and generates from the prompt once per strength tried (same settings and seed). Then computes the comparison of the selected strength with strength 0. Tooltip "Build the direction A − B, then generate from the prompt once per strength, with the same settings and seed". "■ Cancel" while running | The prompt is empty; direction A is empty (tooltip "Type direction A first.") |
| Temperature 0 | Toggle | On | Shared with the switch-off tab | — |
| Max output tokens | Number field | 10, range 1 to 200 | Shared with the switch-off tab | — |
| Open in Debugger | Button | — | 9-14 | While running ("Wait until the run has finished"); not run yet ("Press ▶ Generate at each strength first"); stale results ("A, B, the block, the strengths, the prompt or the settings changed: press ▶ Generate at each strength again first"). Tooltip when it can be pressed: "Step through the run of the picked strength: the step where the vector is added is marked, and the candidates show the strength 0 run next to it" |
| Status | Display only | — | While running, the stage name and " · token 3 of 10…". After a run, the time taken (for example "4.2 s"). With GPU picked on Settings: " · GPU" (blue) when the GPU computed it, or " · CPU (the GPU failed)" (yellow) when the GPU failed during the job and the CPU finished it. | — |

#### Experiment (study tabs)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Logit attribution | 寄与の分解 | Atribución de logits | 贡献分解 |
| Induction heads | 帰納ヘッド | Cabezas de inducción | 归纳头 |
| Input importance | 入力の重要度 | Importancia de la entrada | 输入重要性 |
| Residual trajectory | 表現の軌跡 | Trayectoria residual | 表示轨迹 |
| Factual recall | 事実の記憶 | Memoria de hechos | 事实记忆 |
| Position | 位置 | Posición | 位置 |
| Subject | 主語 | Sujeto | 主语 |
| ▶ Trace (MLP) | ▶ 追跡する（MLP） | ▶ Rastrear (MLP) | ▶ 追踪（MLP） |
| Residual stream / MLP / Attention | 残差ストリーム / MLP / アテンション | Flujo residual / MLP / Atención | 残差流 / MLP / 注意力 |
| ▶ Compare (Position) | ▶ 比べる | ▶ Comparar | ▶ 比较 |
| Sampling | サンプリング | Muestreo | 抽样 |
| Tokenization | トークン化 | Tokenización | 分词 |
| ▶ Split the logit | ▶ ロジットを分解 | ▶ Repartir el logit | ▶ 分解 logit |
| Answer | 答え | Respuesta | 答案 |
| Compared with (optional) | 比べる相手（任意） | Comparada con (opcional) | 对比答案（可选） |
| Largest shares | 取り分の大きい部品 | Partes más grandes | 份额最大的部分 |
| Switch this head off and compare → | このヘッドをオフにして比べる → | Desactivar esta cabeza y comparar → | 关闭这个头并比较 → |
| ▶ Run the repeated sequence | ▶ 繰り返し列を流す | ▶ Ejecutar la secuencia repetida | ▶ 运行重复序列 |
| Length | 長さ | Longitud | 长度 |
| Seed | 乱数の種 | Semilla | 随机种子 |
| Loss at each token | トークンごとの損失 | Pérdida en cada token | 每个 token 的损失 |
| Induction score | 帰納スコア | Puntuación de inducción | 归纳分数 |
| Previous-token score | 直前トークンスコア | Puntuación de token anterior | 前一 token 分数 |
| Run again with this head off | このヘッドをオフにしてもう一度実行 | Ejecutar de nuevo con esta cabeza desactivada | 关闭这个头后再次运行 |
| ▶ Hide each token | ▶ 1 つずつ隠す | ▶ Ocultar cada token | ▶ 逐个隐藏 |
| Replace with a space | 空白に置換 | Sustituir por un espacio | 替换为空格 |
| Remove | 消す | Quitar | 删除 |
| Tokens that matter most | 答えへの影響が大きいトークン | Tokens que más importan | 影响最大的 token |
| ▶ Draw the paths | ▶ 軌跡を描く | ▶ Dibujar las trayectorias | ▶ 绘制轨迹 |
| Prompt B (optional) | プロンプト B（任意） | Prompt B (opcional) | 提示词 B（可选） |
| Last token | 最後のトークン | Último token | 最后一个 token |
| Every token of A | A の全トークン | Todos los tokens de A | A 的所有 token |
| Normalised (as the logit lens reads it) | 正規化した値（ロジットレンズと同じ） | Normalizado (como lo lee la lente de logits) | 归一化（与 logit lens 相同） |
| Logit lens along the path (last token) | 軌跡に沿ったロジットレンズ（最後のトークン） | Lente de logits a lo largo del camino (último token) | 沿路径的 logit lens（最后一个 token） |
| Reset view | 視点を戻す | Restablecer vista | 重置视角 |
| The settings changed since this run. Press ▶ again to update it. | この実行の後で設定が変わりました。もう一度 ▶ を押すと更新されます。 | Los ajustes cambiaron desde esta ejecución. Pulsa ▶ de nuevo para actualizarla. | 此次运行之后设置已更改。再次按 ▶ 即可更新。 |

Stage names while running:

| Stage (UI text) |
| --- |
| Building the steering vector |
| Generating with strength -1 (repeated for each strength) |
| Reading the unmodified text with steering |

When a run starts with direction A empty, the error shown is "Error: Direction A is empty".

### 9-11. "Steering": left panel (setting the direction)

| Control (UI label) | Type | Default / range | Content / effect |
| --- | --- | --- | --- |
| Direction A (added) | Display only | — | Heading. "N tokens" to its right |
| Direction A field | Input field | Love | The string that is added |
| Direction B (subtracted) | Display only | — | Heading. "N tokens" to its right. When B is empty, "empty = as many spaces as A has tokens" |
| Direction B field | Input field | Hate | The string that is subtracted. When empty, as many spaces as A has tokens are used as B |
| Length notice | Display only | — | When A or B is longer than 12 tokens: "Direction A and B are short on purpose: a word or a few words." |
| Block it enters | Display only | — | Heading. "residual stream entering block 6" to its right |
| 0 to 11 (0 to 29 for SmolLM2) | Choice buttons | 6 (half the number of blocks for smaller models) | The block where the vector is added. Tooltip "Add the vector to the residual stream entering block 6" |
| Strength | Display only | — | Heading. "tried: −1, −.5, 0, +.5, +1" to its right |
| Strength slider | Slider | 1, range −4 to +4, step 0.05 | The largest strength. "−4" and "+4" at the ends |
| Strength number field | Number field | 1, range −20 to 20, step 0.05 | Same value as the slider. Out-of-range values are clamped to −20 to 20 |
| Sign note | Display only | — | "The strength multiplies the whole vector A − B: + pushes toward A, − toward B (A and B do not get separate strengths)." |
| 5 strengths | Choice button | Selected | Generates 5 times: −max, −max/2, 0, +max/2, +max (max is the absolute strength; when it is 0, only once, at 0). Tooltip "Generate at −max, −max/2, 0, +max/2 and +max" |
| 1 strength | Choice button | — | Generates twice: at 0 and at the strength set (with its sign). Tooltip "Generate at 0 and at the strength set here" |

A, B, the block, the strength and 5 strengths / 1 strength are saved per model in `lsd.experiment.<model>` (`steerA`, `steerB`, `steerLayer`, `steerMax`, `steerFive`).

**A direction from the “Find a direction” tab.** After **Steer with this direction →** on that tab (9-21), a dashed yellow card replaces the Direction A and B fields: "Direction from sentence groups · from the “Find a direction” tab", the label (for example "Positive − Negative (8 + 8) · Block 6") and two buttons, "← Back to Find a direction" and "Use two words instead" (forgets the direction; A and B are used again). While the card is shown, the block is fixed to the block the direction was found at ("fixed: the block the direction was found at"; the other block buttons are disabled), and ▶ Generate at each strength uses mean(A) − mean(B) of the two groups instead of the two words. The vector card and the 2D picture show it like a word-pair vector, with the group names in place of A and B. The hand-off is kept in memory only (not saved).

#### The vector A − B

| Element | UI text | Content |
| --- | --- | --- |
| Heading | The vector A − B | After a run, "“Love” − “Hate” · block 6" to its right ("“␣…”" when B is empty) |
| Before a run | Shown after ▶ Generate at each strength. | — |
| Length of the vector | length of the vector | Yellow bar and number. The length of the vector A − B |
| Residual stream (average) | residual stream at this block (average) | Grey bar and number. The average length of the rows of A's and B's residual stream entering that block. The two bars are drawn with the longer one as full width |
| Raises | Raises | The 5 tokens with the largest value when the vector is multiplied by the output matrix. Hover shows the value |
| Lowers | Lowers | The 5 tokens with the smallest value |
| Note | The vector multiplied straight by the output matrix (no final norm): a hint of what the direction means. | — |

#### Picture of the vector (after a run)

| Element | UI text | Content |
| --- | --- | --- |
| Heading | Picture of the vector | "2D · click a point" to its right |
| Point B | B “Hate” | Red. The position of B's average |
| Point A | A “Love” | Blue. The position of A's average |
| Arrow | A − B | Yellow. From B to A |
| Prompt point | prompt | The position of the prompt's last token (strength 0) |
| Points per strength | +1, −.5 and so on | The prompt point moved along A − B for each strength. + is blue, − red, 0 white. Grey dotted lines join the points. Clicking a point selects that strength's row (disabled while running) |
| Note | A flat slice of the 768-dimensional residual stream entering block 6: the plane through A, B and the prompt's last token, so the distances between them are true. A and B are the averages over their tokens; the yellow arrow A − B is the vector that is added. The dots are the prompt's last token at each strength: each strength moves it along A − B (+ toward A, − toward B), and the dot of strength 0 is the prompt as it is. | For a one-token prompt, the prompt point and the strength points are not drawn, and the note reads "A flat slice of the 768-dimensional residual stream entering block 6. A and B are the averages over their tokens; the yellow arrow A − B is the vector that is added. A one-token prompt is never steered, so no dot is shown." |

#### How it works

| Control (UI label) | Type | Default | Content |
| --- | --- | --- | --- |
| ▸ How it works | Collapsible | Closed | Opens the following text |

> A and B each run through the model (with the start token `<|endoftext|>` in front). At the chosen block, the residual stream of each prompt is averaged over its tokens; the vector is A's average minus B's. While generating, **strength × vector** is added to the residual stream entering that block at every position but the first, for the prompt and every new token. The strength 0 row is the unmodified model. Too strong a push breaks the text: that is part of what you can see here.

### 9-12. "Steering": input prompt and examples

| Control (UI label) | Type | Content / effect |
| --- | --- | --- |
| Input prompt | Display only | Heading. "N tokens · shared with Home" to its right |
| Chat template / Raw text | Choice buttons | SmolLM2 only. Shared with Home |
| Input field | Text area | The same text as Home |
| Examples | Display only | Heading |
| Example buttons (3) | Buttons | Set A, B, the block, the strength and 5 strengths to the example's values and replace the prompt. For SmolLM2, switch to raw text. The tooltip is the example's note |
| Token chips and settings line | Display only | As in the switch-off tab (9-6) |

| Example button (UI label) | A | B | Block | Largest strength | Prompt | Tooltip |
| --- | --- | --- | --- | --- | --- | --- |
| Love − Hate, block 6 · “I think that you are” | Love | Hate | 6 | 1 | I think that you are | The classic example. From “I think that you are”, +0.5 writes “ a good person” and +1 “ the best of the best … I love this story”; −0.5 turns to people “very upset”. |
| Happy − Sad, block 4 · “Today I feel” | Happy | Sad | 4 | 1 | Today I feel | A mood direction. From “Today I feel”, −0.5 goes “to the hospital”, +1 writes “ like a new one!”. |
| “ weddings” − spaces, block 4 · “I went up to my friend and said” | ` weddings` (with a leading space) | Empty | 4 | 0.5 | I went up to my friend and said | A topic direction: B is empty, so A is compared with spaces. At +0.5 the friend says “the best wedding ever”. It is strong: from +1 the text breaks. |

For models other than GPT-2, "The examples were chosen on GPT-2 small; on this model other blocks and strengths may work better." is shown under the examples.

### 9-13. "Steering": results

#### Before a run

The heading "Text at each strength" and "Set A, B and a block, then press **▶ Generate at each strength**. The model writes from the prompt once per strength, and the texts are shown here one above the other."

#### When the results are stale

If A, B, the block, the strengths tried, the prompt or the settings change after a run, a yellow notice is shown above the results.

> A, B, the block, the strengths, the prompt or the settings changed since this run. Press ▶ Generate at each strength to update it.

#### Text at each strength

| Element | UI text | Content |
| --- | --- | --- |
| Heading | Text at each strength | — |
| Right of the heading | same seed · the only difference is the steering · click a row | — |
| Rows | — | One per strength tried. The strength on the left (+ blue, − red, 0 white; for example "+.5", "−1", "0"); the prompt (in italics) and the generated text on the right. Special tokens are left out |
| Strength 0 row | " · unmodified" at the end | The generation without steering |
| Selected row | — | Highlighted. Right after a run, the row of +\|strength\| (the absolute value of the "Strength" slider, made positive), or the last row if there is none |
| Clicking a row | — | Selects that strength and shows the comparison below (computing it if needed). Disabled while running |

#### Strength s compared with strength 0

| State | Display |
| --- | --- |
| The strength 0 row is selected | "Pick a row other than 0 to compare it with the unmodified model." |
| Computing the comparison | The heading and "…" |
| A comparison exists | The same layout as the switch-off tab's probability comparison (9-7), with the texts below |

| Element | UI text |
| --- | --- |
| Heading | Strength +1 compared with strength 0 · the steered model reads the strength 0 text |
| Legend | ■ strength 0 ■ steered · click a position |
| Note | The steered model reads the text written at strength 0, so every position can be compared even after the texts differ. Under each token: its probability at strength 0, with steering, and the KL divergence (0 = identical). Mean 0.123, largest at #2. |
| Top 5 columns | rank / strength 0 / p / steered / p |

### 9-14. "Steering": Open in Debugger

Pressing "Open in Debugger" in the toolbar creates the run of the selected strength as a new session, opens the Debugger page and stops at the first op.

| Item | Content |
| --- | --- |
| Prompt and settings | Those of the last run |
| Part factors | Not applied (the switch-off tab's settings are not used) |
| When strength 0 is selected | A run without steering |
| Debugger display | The "Steering: …" tag in the toolbar, the STEER tag, the steering note (3-4 to 3-6), and the candidate columns "T=1 · steered / strength 0" (3-10) |

Steering adds "strength × vector" to every row except row 0 of the residual stream entering the chosen block: the prompt rows and the row of each generated token.


### 9-15. The study tabs (common parts)

The study tabs (Logit attribution, Induction heads, Input importance, Residual trajectory, Factual recall, Position) run a well-known interpretability study on the loaded model and show each result twice: as exact numbers (heat maps and tables) and as a 3D view of the same numbers. Picking something in either one picks it in both.

```
┌ Toolbar: ▶ (run the study) | Open in Debugger | status ┐
├ Progress bar (only while running) ───────────────────────────────────┤
├──────────────────────────────┬──────────────────────────────────────┤
│ Settings of the study            │ Results (heat maps, tables)             │
│ (prompt shared with Home, answers, │                                      │
│  examples)                        │──────────────────────────────────────│
│ ▾ How it works                    │ 3D view                    [Reset view] │
│                                  │ note · Drag to turn · right-drag to move │
└──────────────────────────────┴──────────────────────────────────────┘
```

| Part | Content |
| --- | --- |
| Run button | Runs the study. "■ Cancel" while running. Cannot be pressed when the prompt is empty |
| Open in Debugger | Creates a session from the study's input (temperature 0, at most 10 new tokens) and opens the Debugger. Each tab says below what it uses |
| Status | While running, the stage and "n / total"; after a run, the time taken |
| Prompt box | Logit attribution, Input importance and Residual trajectory use the prompt shared with Home (same text and format). The generation settings line is not shown, because these studies do not sample |
| Stale results | When the settings change after a run: "The settings changed since this run. Press ▶ again to update it." |
| 3D view | three.js. Drag to move, right-drag to turn (as in the other 3D screens), wheel to zoom, hover for a tooltip, click to pick. "Reset view" goes back to the first view. The first view fits the whole scene to the panel (width and height); the panel is taller on a tall screen (55 % of the window, 420 to 720 px). The camera is framed once per new result and then kept while you pick things. Without WebGL, a note says the view cannot be drawn |
| Saved settings | `attrAnswer`, `attrOther`, `indLen`, `indSeed`, `occMode`, `occAnswer`, `trajB`, `trajWhich`, `trajNorm`, `factSubject`, `factAnswer`, `factKind`, `factSamples`, `factWindow`, `posWord`, `posFiller`, `posList`, `posA`, `posB` in `lsd.experiment.<model>`. Results are kept in memory while the model stays loaded |

Stage names while running:

| Stage (UI text) | Tab |
| --- | --- |
| Running the prompt | Logit attribution |
| Splitting the logit | Logit attribution |
| Running the repeated sequence | Induction heads |
| Measuring the loss | Induction heads |
| Occluding tokens | Input importance |
| Running the prompts | Residual trajectory |
| Finding the main directions | Residual trajectory |
| Logit lens | Residual trajectory |
| Running the clean and noised prompts | Factual recall |
| Restoring (runs) | Factual recall (counted in runs, as in the runs line) |
| Splitting the logit | Factual recall (the MLPs' direct share, after the map) |
| Running the word at each position | Position |
| Running both prompts | Position |
| Sampling with setting A (B, C) | Sampling |
| Running the lines | Tokenization |
| Running the usual tokens | Tokenization |
| Running the unusual tokens | Tokenization |

### 9-16. "Logit attribution" tab

Splits the logit of one answer token into the share that each head and each MLP wrote directly (direct logit attribution, Elhage et al. 2021). The residual stream at the last position, before the final normalisation, is a sum of the embedding, every head's output, every MLP output and the biases. With the normalisation's scale frozen at its actual value, each part's share is computed on its own, and the shares add up to the logit exactly. One run of the prompt is enough.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Split the logit | Button | — | Runs the prompt once and computes the shares |
| Answer | Input field | " Mary" | The answer token (the first token of the text). Empty = the most likely next token. The token is shown to the right |
| Compared with (optional) | Input field | " John" | A second token: the shares are then of logit(answer) − logit(other). Empty = the answer's logit alone |
| Example | Button | — | Sets the prompt to "When Mary and John went to the store, John gave a drink to" (raw format), and the answers " Mary" and " John" |

Results:

| Part | Content |
| --- | --- |
| Heat map | Blocks (rows) × heads (columns), plus an MLP column. Blue = pushes the answer up, red = pushes it down; the colour is relative to the largest share. The heading shows the model's value and the sum of the shares (they match). Click a cell to pick it |
| Not in the map | The embedding's share, and the biases with the normalisation's constant |
| Largest shares | The 8 largest parts by size. Click a head or MLP row to pick it |
| Probabilities | p(answer), and p(other) when given |
| Picked | The picked part's share and its percentage of the total. For a head, "Switch this head off and compare →" switches that head off on the first tab and opens it |
| 3D view | A staircase of blocks: B0 at the bottom left, each block a little to the right of the one below (more on a wide panel), so the panel is used across its width and tall bars hide less. On a wide panel a model with more than 12 blocks gets staircases of 10 blocks side by side (B0–9, B10–19, B20–29). Each block is a row of head tiles and an MLP tile at the end; height and colour are the share. The picked part has a white frame |

Open in Debugger uses the prompt. Only the direct path to the output is counted: a head whose output is read by later heads gets no credit here for that (use Swap in values for those effects).

### 9-17. "Induction heads" tab

Feeds a random sequence of tokens twice in a row, after a beginning-of-text token, and measures the loss at every token and the attention of every head (Olsson et al. 2022). The first copy cannot be predicted; in the second copy the model can copy what followed the earlier occurrence, so the loss drops. A head's induction score is its attention, from each token of the second copy, to the token after that token's earlier occurrence, averaged over the second copy. The previous-token score is the attention to the token just before.

| Control (UI label) | Type | Default / range | Effect |
| --- | --- | --- | --- |
| ▶ Run the repeated sequence | Button | — | Runs the test |
| Length | Number field | 30, range 4 to 200 (limited by the context) | Length of the random sequence; the input is 2 × length + 1 tokens |
| Seed | Number field | 1 | The same seed gives the same tokens. Token ids are drawn from the ordinary part of the vocabulary, without repeats |
| Run again with this head off | Button (under the picked head) | — | Runs the same sequence with only the picked head switched off. Its loss is drawn in red next to the normal one |

Results:

| Part | Content |
| --- | --- |
| Loss at each token | A line of the loss (nats) at every predicted token; a dashed yellow line separates the first and second copy. The heading shows the mean loss of each copy |
| Induction score | Blocks × heads, yellow = high (fixed scale 0 to 100 %). Click a cell to pick a head |
| Previous-token score | The same layout, for attention to the token just before |
| Highest induction scores | The 6 heads with the highest score, with both scores |
| 3D view | The two copies lie on the floor (first grey, second blue). Arcs show the picked head's attention from the second copy (weight 5 % or more, and always the strongest); a yellow arc goes to the token after the earlier occurrence. Behind them, a wall of every head's induction score (x = head, y = block, depth = score); click a tile to pick a head, or a token to show only its arcs (click again to show all) |

Open in Debugger uses the repeated sequence. In GPT-2 small, heads such as 5.1, 5.5, 6.9, 7.2 and 7.10 are known induction heads.

### 9-18. "Input importance" tab

Hides each token of the prompt in turn, runs the prompt again and measures the answer's probability (occlusion, also called erasure). The positions before the hidden token are copied from the first run, so each run only computes the rest.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Hide each token | Button | — | One run without changes, then one run per token |
| Replace with a space / Remove | Choice buttons | Replace with a space | Replace keeps the positions, so the change inside the network can be compared position by position (3D). Remove makes the prompt one token shorter |
| Answer | Input field | empty | The answer token; empty = the most likely next token of the unchanged prompt |
| Example | Button | — | "The Eiffel Tower is in the city of" (raw format) |

In chat format only the tokens of the user's text are hidden, not the template.

Results:

| Part | Content |
| --- | --- |
| Token chips | The prompt's tokens, coloured by the change of the answer's probability when that token is hidden: red = lower, blue = higher. Each chip shows the change in percentage points. Template tokens are greyed out. The chips fill in while it runs |
| Tokens that matter most | The 8 tokens whose hiding lowers the answer most, with the probability and the change |
| Picked | The top 3 tokens of the run with the picked token hidden |
| 3D view | A terrain: across = position, back = block boundary (embedding, after B0, …), height and colour = how much the residual stream changed (|x′ − x| / |x|), for the picked token. The hidden token's column is marked in yellow on the floor. The height scale is shared by all tokens. Only with Replace with a space |

Open in Debugger uses the prompt with the picked token hidden.

### 9-19. "Residual trajectory" tab

Collects the residual stream of a token at every block boundary (embedding, after block 0, …), finds its three main directions with principal component analysis, and draws each token's path through the blocks on them. Points get the logit lens's top token.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Draw the paths | Button | — | Runs the prompts and computes the paths |
| Prompt A | Prompt box | shared with Home | The first prompt |
| Prompt B (optional) | Input field | empty | A second prompt, projected on the same axes (drawn in red). Not used with "Every token of A" |
| Last token / Every token of A | Choice buttons | Last token | One path per prompt (its last token), or one path per token of prompt A |
| Normalised (as the logit lens reads it) | Toggle | On | Puts each vector through the final normalisation first; off = the raw vectors, which grow a lot from block to block |
| Example | Button | — | "The capital of France is" and "The capital of Japan is" |

Results:

| Part | Content |
| --- | --- |
| Logit lens along the path | One row per block boundary: the logit lens's top token and its probability for the last token of each prompt, and the turn (1 − cosine to the point before, prompt A, full space) |
| Three axes | The share of the spread each axis explains |
| 3D view | Axes PC1 to PC3 (each scaled to the data; a minor axis is stretched up to 4 times so the path keeps depth; the view fits the paths), arrowheads along each path point from the embedding to the last block, its first point is labelled "Start (embedding)" and its last "End (last block)"; one point per block boundary (bigger toward the last block), joined into a path. Prompt A blue, B red; with every token, colours go from blue (first token) to red (last). Labels show the logit lens's top token at the first point of each run of the same token and at the end (not on the embedding; overlapping labels are skipped). The end point is the model's real next-token prediction; earlier points are a rough reading, so a word seen midway can give way to another at the end. Click a point (or a row of the table) to pick it |

The axes have no fixed meaning: they are the directions the data varies along most, and change with the prompts.

**A direction drawn over the paths.** After **Draw it over the trajectory →** on the “Find a direction” tab (9-21), a dashed yellow card under the Normalised switch shows "Direction drawn over the paths", its label and boundary, and "← Back to Find a direction" / "Remove the direction". The next ▶ Draw the paths (the result counts as stale until then) adds to the 3D view: a yellow arrow from the centre of group B to the centre of group A at that boundary (both put through the same steps as the points: final normalisation if on, centring, the three axes), a faint yellow line continuing it across the view, and point colours that show each point's side of its own boundary's group direction (blue toward A, red toward B, dark near the midpoint; −1 = B's centre, +1 = A's centre). The note under the view explains the arrow and the colours.

---

### 9-21. "Find a direction" tab

Two groups of sentences that differ in one way (positive / negative, past / present, …) each run through the model. At every block boundary each sentence gives one row of the residual stream, and the direction of that boundary is mean(A) − mean(B) (the difference of means). The tab measures how well each boundary's direction separates the groups, draws the sentences along it in 2D and 3D, tests a new sentence, and hands the direction to the Steering tab (9-11) and the Residual trajectory tab (9-19).

```
┌ Toolbar: ▶ Find the direction | Open in Debugger | status ┐
├──────────────────────────────┬─────────────────────────────────────────────────┤
│ Two groups of sentences       │ How well each boundary separates │ Boundary picked   │
│  A [Positive] 8 sentences     │  emb  ████ 0.37        31%       │ score, accuracy,  │
│  [one sentence per line]      │  1 ★  ████████ 1.34     0%       │ held out, lengths │
│  B [Negative] 8 sentences     │  …                               │ Raises / Lowers   │
│  Row of a sentence [Last token][Average] │                      │ Steer → / Trajectory → │
│  Examples (4)                 │ The sentences along the direction (2D strip)      │
│ Try a new sentence [▶ Which side?] │ ◀ Entering block 1 ▶                          │
│ How it works                  │ 3D: sentences along the direction                 │
└──────────────────────────────┴─────────────────────────────────────────────────┘
```

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Find the direction | Button | — | Runs every sentence of both groups (with `<\|endoftext\|>` in front) and builds the direction at every boundary. Disabled until each group has at least 2 sentences ("Each group needs at least 2 sentences (one per line).") |
| Open in Debugger | Button | — | Steps through one sentence at temperature 0: the new sentence if tested, else the sentence picked, else the first of A. Disabled before a run |
| A / B name | Input field | A / B | The names shown in the results, the 3D view and the hand-offs |
| A / B sentences | Text area | empty | One sentence per line; blank lines are left out. "N sentences" next to the name. The sentences are tokenised as plain text (no chat template) |
| Row of a sentence: Last token / Average of its tokens | Choice buttons | Last token | The residual stream at the sentence's last token, or averaged over its tokens (the start token is never part of a row) |
| Examples | Buttons | — | Positive / negative, Past / present, Question / statement, English / French (8 + 8 each); each also fills the names and a test sentence. The sentences are English (French for the French group) in every UI language |
| Try a new sentence | Input field + ▶ Which side? | — | Runs one sentence that is in neither group and shows its side at the boundary shown ("Falls on the side of A (Positive) +0.70 · +1 = centre of A, −1 = centre of B, 0 = midpoint") and over all boundaries ("On the side of Positive at 2 of 3 boundaries."). Needs a current (not stale) result |

Results:

| Part | Content |
| --- | --- |
| How well each boundary separates the groups | One row per boundary: "emb" (the embedding, entering block 0), 1 … nLayer − 1 (entering that block), "end" (after the last block). Bar = separation score, right = held-out accuracy. ★ marks the boundary picked first: the highest score among the boundaries the Steering tab can use (the embedding only if no later one does as well; never "end"). Click a row to show that boundary |
| Separation score | (average projection of A − average projection of B) ÷ pooled standard deviation of the projections, like Cohen's d. "∞" when the projections do not spread at all |
| On their own side (these sentences) | Share of sentences on their own group's side of the midpoint |
| Held-out accuracy | Each sentence is left out in turn, the direction is built from the others, and the left-out sentence is judged by it (50% = chance). The fair test: the sentences themselves made the direction |
| Length of mean(A) − mean(B), residual stream here | The size of the direction next to the average length of the rows at that boundary |
| Raises / Lowers | The 5 tokens whose output logit the direction raises and lowers most (direction × output matrix, no final norm) |
| Steer with this direction → | Opens the Steering tab with this direction and this block (9-11). Disabled for "end" ("Nothing comes after the last block…") and while the result is stale |
| Draw it over the trajectory → | Opens the Residual trajectory tab with this direction (9-19) |
| The sentences along the direction (2D) | A above the line (blue), B below (red), the new sentence as a white triangle; +1 and −1 mark the centres of A and B, the dashed line the midpoint. Click a dot to pick a sentence: its text, its side and "on the other group's side" when it crosses the midpoint |
| ◀ boundary ▶ | Steps through the boundaries; the 3D view, the strip and the numbers follow (the camera is kept) |
| 3D view | One point per sentence (blue A, red B, white the new sentence). Left to right is the direction itself, 0 = the midpoint (a grey plane); the other two axes are the two main directions (PCA) of what is left once the direction is taken out. A yellow arrow goes from B's centre to A's. Each axis is scaled to fit, so it shows the order of the points, not true distances. Left-drag moves, right-drag turns, wheel zooms; click a point to pick its sentence |

Stage names while running: "Running the sentences" (n / total), "Comparing the groups", "Running the new sentence". Errors: "Each group needs at least 2 sentences", "The sentence is empty".

Saved settings: `dirA`, `dirB`, `dirNameA`, `dirNameB`, `dirPool`, `dirTest` in `lsd.experiment.<model>`. The result is kept in memory while the model stays loaded.

---

### 9-20. Saving results (CSV)

At the right end of the tab row are buttons that write the results as text, so they can be analysed in Excel, LibreOffice or Google Sheets. They work on every tab.

| Control (UI label) | Type | Shown | Effect |
| --- | --- | --- | --- |
| ⤓ Save CSV | Button | Always; usable once the tab shown has a result and nothing is running | Saves the last result of the tab shown as `lsd_<tab>_<model>_<date-time>.csv` |
| Copy table | Button | Same as Save CSV | Copies the same content as tab-separated text; it pastes into spreadsheet cells. "Copied" shows for a moment |
| ⤓ Save log (n) | Button | Always; usable when the log has rows | Saves the experiment log (one row per finished run) as `lsd_log_<model>_<date-time>.csv` |
| Clear log | Button | When the log has rows | First click: the button turns into "Click again to clear" for a few seconds; a second click deletes every row |

**One result (Save CSV, Copy table)**: four blocks, from top to bottom, with an empty row between them.

| Block | Content |
| --- | --- |
| [1] Input | Date and time, model, experiment (tab name), the prompt(s) as text, their tokens, token ids and count, and the generation settings where the tab generates text |
| [2] What was changed | A one-line summary, then the details: parts and factors (switch off / scale), A, B, block and strengths (steering), direction and places tried (patching), mode (input importance), the head switched off (induction). Tabs that only measure say "Nothing changed (measurement only)" |
| [3] Output | The output of the unmodified model and after the change (texts), or the top 3 next tokens and the answer's probability (tabs that look at one next token) |
| [4] Inside the model | One or more long tables, one value per row, with a header row: per generated token (switch off, steering), per place tried (patching), per part (attribution), per head and per position (induction), per hidden token and per block × position (input importance), per point of the path (trajectory), per map cell and per block (factual recall), per position × block boundary and per block boundary (position), per block boundary and per sentence × boundary, plus the new sentence when one was tried (find a direction) |

**Experiment log**: every finished run adds one row: date and time, model, experiment, prompt, change, output of the unmodified model, output after the change, main result. The log is kept in this browser (`lsd.explog`, all models, the last 2,000 runs) until it is cleared.

Format rules:

| Rule | Content |
| --- | --- |
| Character encoding | UTF-8 with a byte order mark, so Excel opens Japanese, Chinese and token symbols correctly by double-click |
| Language | Block titles, items and column headers follow the screen language at the time of saving (the log keeps the language of each run) |
| Numbers | Probabilities as 0 – 1 (not %), 6 significant digits. A value that could not be computed is an empty cell |
| Tokens | Token id and token text in separate columns; the text uses the app's marks (␣ for a space, ↵ for a new line) |
| Positions | Prompt positions count from 0 (as in the token chips); generated tokens count from 1 |
| Safety | A text that starts with = + − or @ gets a leading ' so the spreadsheet does not read it as a formula |
| Which result | The last finished run of the tab, even if the settings were changed since |

**Copy conditions** (Button) copies the conditions of the result shown as plain text, one `key: value` per line with English keys (the first line, the heading, is in the UI language): app version, commit and build date, model, prompt format (chat or raw, SmolLM2 only), compute device (`compute`: where the result was computed, `GPU`, `CPU` or `CPU (the GPU failed)`; `debugger_device_setting` is added when GPU is picked in Settings), experiment (tab), whether the conditions are those of the result shown or the settings now (no result yet), the input items of block [1] and the change of block [2]. **with input text** (Checkbox, on by default) includes the prompt text, its tokens and token ids; off, only the token count stays. Nothing is sent anywhere.

On the Steering tab the row also shows **Generated n/n · detailed c/m**: texts generated, and detailed comparisons (per-position probabilities) computed out of the non-zero strengths. A strength gets its detailed comparison when it is picked; the CSV holds only those. **Compute the rest** (Button, shown while some are missing) computes the others.

### 9-23. "Position" tab

Shows how the model knows where a token stands. A transformer reads all tokens at once, so the order has to be added: GPT-2 adds a learned vector for each position (the position embedding, `wpe`, 1024 × 768) to the token's embedding; SmolLM2 has none and instead turns the queries and keys inside attention by an angle that grows with the position (RoPE). The tab does not use the prompt shared with Home: its texts go in as plain text (no chat format).

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Compare | Button | — | Runs test A (one run per position) and test B (two runs) |
| Word | Input field | " cat" | The word put at each position (its last token is measured). Its tokens are shown to the right |
| Positions | Input field | "2, 8, 16, 32, 64" | Where the word starts (token index from 0). Numbers outside the context are dropped; at least two are needed. The count is shown to the right |
| Filler text | Text area | " The weather was nice, so we walked along the river and talked about many things before dinner." | Repeated before the word up to the position |
| “ the the the …” / A plain sentence | Buttons | — | Set the filler to " the" (only the position changes) or back to the sentence (the context changes too) |
| A, B | Text areas | "Mary gave John a book. The book now belongs to" / "John gave Mary a book. The book now belongs to" | Test B: the same words in two orders |
| Example | Buttons | — | The Mary / John pair (both models follow the order: GPT-2 small answers " John" 17 % for A and " her" 15 % for B; SmolLM2 " John" 29 % and " Mary" 24 %), "The dog bit the man. The one who got hurt was the" with its swapped version (both models answer " one" for both: the order hardly matters to them here), or "The cat chased the mouse. The animal that ran away was the" with its swapped version |

Results:

| Part | Content |
| --- | --- |
| A. similarity table | Rows = positions, columns = block boundaries (emb, B0, …). Each cell is the cosine similarity of the word's vector with its vector at the first position, at the same boundary (1 = same direction); blue = high. Numbers are shown when there are at most 16 columns; hover for the vector length. The last column is the top next token. Click a row to pick it: its prompt is shown below, and Open in Debugger opens it |
| Embedding column | GPT-2: already below 1, because the position embedding is added there. SmolLM2: exactly 1, because the position only enters inside attention |
| B. next token | The top 5 next tokens of A and B side by side, whether the two hold the same tokens, and each one's top token's probability in the other |
| B. similarity of the last tokens | A line of the cosine of the last token's vector in A and in B at every block boundary, with the first boundary below 0.99 |
| 3D view (GPT-2) | The 1024 position embeddings on their three main directions (PCA), joined in order from blue (position 0) to red (1023); every 8th position is a dot, the positions of test A are big white dots. They wind into a helix. Hover for the position. Works without a run |
| 3D view (SmolLM2) | Three pairs of dimensions of one head (pairs 0, 8 and 16 of 32), each drawn as a helix: around = its RoPE angle, up = position 0 to 255. The fast pair turns once every 6.3 tokens, the slow one once every ~2,000. The positions of test A are white. Works without a run |

Open in Debugger opens the picked position's prompt, or prompt A when none is picked.

### 9-24. "Attention sink" tab

Many heads put most of their attention on the first token when they have nothing useful to look at, as a place to "do nothing" (attention sink, Xiao et al. 2023). This tab measures it and tries what happens when the first token changes or is hidden. It has no 3D view.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Measure the sink | Button | — | Runs the prompt three times: as it is, with `<\|endoftext\|>` in front, and with the first token hidden |
| Answer | Input field | empty | The answer token. Empty = the most likely next token of the unmodified run |
| Example | Buttons | — | The IOI prompt → " Mary", and "The Eiffel Tower is in the city of" → " Paris" |

Results:

| Part | Content |
| --- | --- |
| Attention on the first token | Blocks × heads map: for each head, the mean attention weight on position 0 over the queries 1 … T−1 (query 0 can only see itself and is left out). Yellow = high. The heading shows the mean of all heads. Click a head to show its attention below. With a one-token prompt, a note says there is no query after the first |
| Answer in three runs | One row per run: **As it is**, **<\|endoftext\|> in front** (not run when the prompt already starts with it, or the model has no such token), **First token hidden** (not run with a one-token prompt). Columns: p(answer), top token, and the mean weight on the first token over every head (0 when it is hidden). Hiding: in every head of every block, queries after the first attend to positions 1 … i only, and the weights are renormalised. It is only used in this experiment; the Debugger always runs the normal model |
| Attention of head l.h | The picked head's attention as a lower-triangular grid: rows = query, columns = key, as in the Debugger. The first column (the first token) is yellow, the others blue; hover for the weight |
| Length of the first token's vector | At every block boundary (embedding, after B0 …): the length of the first token's residual-stream vector (yellow bar), the mean length of the other tokens (blue bar), and their ratio |

Open in Debugger uses the prompt (temperature 0). Saved settings: `sinkAnswer` in `lsd.experiment.<model>`. Stages: "Running the prompt", "Trying other first tokens".

CSV (9-20): [3] p(answer) in each run; [4] three tables: attention on the first token per head, the answer in each run, and the vector lengths at each block boundary.


### 9-25. "Factual recall" tab

A small version of causal tracing from the ROME paper (Meng et al. 2022, "Locating and Editing Factual Associations in GPT"). The prompt runs as it is (clean); then noise is added to the embedding of every token of the subject, so the model can no longer tell what the sentence is about and the answer's probability drops (noised). Then the noised run is repeated with one place put back from the clean run, at one token: the output of a block (residual stream), or its MLP output, or its attention output. Where the answer comes back, that place carries what the model needs to know about the subject.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Trace (MLP) | Button | — | Runs the map shown (the label names it). Other maps already run with the same settings are kept, so a second map only runs its own cells. "■ Cancel" while running |
| Prompt box | Prompt box | shared with Home | The fact. Its own token chips are used to pick the subject |
| Subject | Token chips | — | Click a chip to start the subject there; drag (or shift-click) to take more tokens. The subject's tokens are yellow; the line below names them. The subject is saved as text and found again in the prompt |
| Answer | Input field | empty | The answer token (the first token of the text, with a leading space added as on the other tabs). Empty = the most likely next token of the clean run |
| Example | Buttons | — | Four facts per model that the loaded model answers with its top token (checked with PyTorch in CI): see below. They set the prompt (raw format), the subject and the answer |
| Noise samples | Number field | 3, range 1 to 10 | The noise is drawn this many times (seeds fixed); every probability is the mean |
| Blocks restored at once | Choice buttons | 3 blocks | MLP and attention: the block of the column and its neighbours are put back together (the paper's window, 10 of 48 blocks for GPT-2 XL; GPT-2 small has 12). The residual stream is always one block |
| Residual stream / MLP / Attention | Choice buttons (above the map) | MLP | The map shown and run next. ✓ = already run with these settings |

The noise is Gaussian with a standard deviation of 3 × the spread (standard deviation) of all token-embedding values, as in the paper. One map takes (tokens from the subject on) × blocks × samples runs (for example 6 × 12 × 3 = 216 for "Bill Gates was the founder of" on GPT-2 small); tokens before the subject are not run, because nothing differs there (they show 0). Each run copies the blocks below the first restored one and the tokens before the restored token from the noised run, as patching does.

Results:

| Part | Content |
| --- | --- |
| Heading | p(answer) clean and noised (mean of the samples). If the noise lowers it by less than 2 points, a note says the map is mostly noise |
| Map | Rows = tokens (* = subject), columns = blocks. Colour = share of the drop that comes back, (p − noised) / (clean − noised): dark = nothing, yellow = half, red = all. Hover for p and the share; click to pick a cell. With 3 blocks, each column puts back the block and its two neighbours (one at the ends) |
| Picked | Which place was put back (for example "MLP B3–B5 at “ Tower” (#4)"), its p and its share |
| Restoring vs writing directly | Per block: top, how much comes back when its MLP is put back at the subject's last token (from the MLP map); bottom, what its MLP writes directly into the answer's logit at the last token (logit attribution of the clean prompt: blue raises, red lowers) |
| 3D view | A terrain: across = token, back = block, height and colour = share back, for the map shown; the subject's columns are yellow on the floor; one post per cell (white = picked). Click a post to pick it |

What to look for (from the paper): the MLPs of the early and middle blocks at the subject's last token, and attention at the last token in later blocks. GPT-2 small is much smaller than the paper's model, so its maps are weaker and noisier.

Examples (p(answer) measured with PyTorch; the examples change with the loaded model):

| Model | Prompt → answer | Subject | p clean → noised | What the maps show (3 samples, 3 blocks) |
| --- | --- | --- | --- | --- |
| GPT-2 small | "Bill Gates was the founder of" → " Microsoft" | Bill Gates | 0.83 → 0.001 | Residual stream at " Gates": 33–50 % back in blocks 0–4, then fading; at " of": from block 8 on. MLP at " Gates": 21 % and 15 % in the first two columns |
| GPT-2 small | "Steve Jobs was the founder of" → " Apple" | Steve Jobs | 0.69 → 0.002 | Residual stream at " Jobs": 70 % in block 1, fading after block 5. Attention at " of": 27 % around block 9 |
| GPT-2 small | "Tiger Woods plays the sport of" → " golf" | Tiger Woods | 0.62 → 0.007 | MLP at " Woods": 14–23 % in blocks 0–1. Attention at " of": up to 39 % in blocks 8–11 |
| GPT-2 small | "The iPhone is made by" → " Apple" | iPhone | 0.40 | — |
| SmolLM2 | "The Eiffel Tower is located in the city of" → " Paris" | Eiffel Tower | 0.97 → 0.03 | Residual stream and MLP at "iffel" (not at " Tower"): MLP 53–63 % in blocks 0–1, residual about 80 % up to block 10 |
| SmolLM2 | "The capital of Japan is the city of" → " Tokyo" | Japan | 0.81 → 0.02 | MLP at " Japan": 100 % in blocks 0–1, 8–18 % in blocks 4–8 |
| SmolLM2 | "Tiger Woods plays the sport of" → " golf" | Tiger Woods | 0.68 | — |
| SmolLM2 | "Mount Fuji is located in the country of" → " Japan" | Mount Fuji | 0.57 | — |

In these small models the early MLPs (blocks 0–1) at the subject do most of the work, earlier than the middle blocks the paper found in GPT-2 XL.

Open in Debugger uses the prompt (temperature 0).

### 9-27. "Knock out each head" tab

Switches off every attention head, every block's whole attention output and every MLP, one at a time, and measures how much the answer changes each time. Where "Switch off or scale parts" lets you pick parts by hand, this tab tries all of them and ranks them: a first look when you do not know where to look yet.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Knock out every part | Button | — | Runs the prompt once unmodified, then once per part with only that part switched off. Tooltip: "Run the prompt N times, …" with the number of runs. "■ Cancel" while running |
| Answer | Input field | empty | The answer token. Empty = the most likely next token of the unmodified run |
| Compared with (optional) | Input field | empty | A second token: the measure becomes logit(answer) − logit(other). Empty = the answer's probability |
| How a part is switched off | Radio buttons | Set to 0 | **Set to 0**: the part outputs 0 at every token (the same as factor 0 on the first tab). **Set to its mean**: the part outputs its average over this prompt at every token (mean ablation) |
| Example | Buttons | — | "When Mary and John went to the store, John gave a drink to" → " Mary" − " John", and "The Eiffel Tower is in the city of" → " Paris" (raw format) |

Number of runs: heads + 2 × blocks (GPT-2 small: 144 + 24 = 168; SmolLM2: 270 + 60 = 330). Only the prompt is run; nothing is generated. The blocks before the part's block are copied from the unmodified run, so each run computes only the blocks from that block on. It runs on the CPU, also when GPU is picked in Settings.

Results:

| Part | Content |
| --- | --- |
| Map | Title "Change of p(answer) with each part switched off" (or "Change of logit(answer) − logit(other) …"); the unmodified value at the right, and "n / total" while running. Rows = blocks, columns = heads, then **Attn** (the block's whole attention) and **MLP**. Red = switching the part off lowers the answer, blue = raises it; the colour is relative to the largest change. Cells fill in while it runs. Hover: the change and the top token with the part off. Click to pick |
| Parts that matter most | The 12 largest changes by size: part and change (percentage points, or logit with a second answer). Click a row to pick it. Below the list: "This list ranks the effect of switching off each part alone. That is not the same as a head’s direct contribution (Logit attribution tab): when one head is off, other heads can do its work instead, so an important head (in GPT-2, the name-mover heads 9.6, 9.9 and 10.0 on the Mary/John example) can rank low. Parts in early blocks rank high, because switching them off breaks what every later block reads. To switch several heads off at once, use the “Switch off or scale parts” tab." (Real GPT-2, Mary/John, set to 0: 9.6, 9.9 and 10.0 rank 147, 75 and 26; all three off together on the first tab drop p(Mary) from 44.6% to 25.2%.) |
| Compare with logit attribution | Button, after a full run. Runs logit attribution (9-16) on the same prompt and answers and adds two columns in logit units: **direct** (what the part writes straight to the output; for Attn, the sum of the block's heads and the attention bias) and **total** (how much the logit or logit difference drops with the part switched off here). A note explains that a big gap means the part works through later blocks. With Set to its mean, the note adds that the two are not expected to match |
| Picked | The picked part's change, its p(answer) and top token with it off. **Switch this part off and compare texts →** opens "Switch off or scale parts" with only that part switched off (factor 0). That tab always switches off with factor 0: after a run with Set to its mean, a note under the button says so |
| 3D view | The head tower: the staircase of the Logit attribution tab (9-16), with one bar per head, then the whole attention and the MLP of each block. Height = size of the change, red = the answer drops, blue = it rises. Click a bar to pick the part |

Open in Debugger uses the prompt (temperature 0). Saved settings: `koMode`, `koAnswer`, `koOther` in `lsd.experiment.<model>`. Stages: "Running the prompt", "Switching parts off one by one".

CSV (9-20): [2] says how parts were switched off and what was measured; [3] the unmodified top 3, p(answer) and the part whose removal lowers the answer most; [4] one row per part: kind, block, head, probability and its change, logit (difference) and its change, top token and its probability, and the direct share when Compare with logit attribution was run.
---

### 9-22. "Sampling" tab

Generates from the same prompt many times with up to three sampling settings, to show what the Debugger's single draw hides. Run *s* of a setting uses seed *s* (1, 2, 3, …) and the Debugger's own sampling code, so the same setting and seed always give the same text. The model is not changed; only the draw differs. The prompt is run once and every run continues from a copy of it.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Generate many times | Button | — | Runs every setting once per seed. Columns fill in one at a time; Cancel stops |
| Open in Debugger | Button | — | Steps through the picked output with its setting and first seed (usable once an output is picked) |
| Prompt | Prompt box | shared with Home | The prompt (chat or raw format as on Home) |
| Settings to compare A / B / C | Number fields per column | A: temperature 0 · B: temperature 0.7, top-p 0.9 · C: temperature 1.5 | Temperature (0 – 2), top-k (0 = off), top-p (1 = off) and repetition penalty (1 – 2) of each column |
| × | Button | — | Removes the column (at least one stays) |
| Home's | Button per column | — | Copies Home's generation settings into the column |
| + Add a setting / Back to the three examples | Buttons | — | Adds a column (up to 3) / restores the three example columns |
| Runs per setting | Number field | 20 (SmolLM2: 10) | 5 – 50 seeds per setting. A column at temperature 0 runs once (every seed gives the same text) |
| Tokens per run | Number field | 10 | 1 – 50 new tokens; a run also ends at a stop token or the context limit |

Results:

| Part | Content |
| --- | --- |
| First token | One block per setting: the 8 most likely first tokens with their probability after the setting (bar), a white tick and × for how many runs drew it, and "others" for the rest. Grey rows were cut by top-k or top-p and are never drawn |
| The generated texts | One button per setting; identical texts are grouped (×count, the text, its seeds). The line above shows the number of different texts, the mean length and distinct-2 (different pairs of neighbouring tokens ÷ all pairs). Click a text to pick it (for Open in Debugger and the 3D view) |
| Move the temperature | A slider (0 – 2) that redraws the probabilities of the 8 most likely first tokens at another temperature from the same logits (no new run; top-k, top-p and the penalty are left out). The faint bars are temperature 1 |
| 3D view | One tree per setting, side by side on the floor. The root is the prompt; each level up is one more token; a fork is where the runs drew different tokens, and a chain that never forks rises straight up (a greedy column is a single pole). Branch thickness and node size = share of the runs that went through it. The picked text is white. Click a node to pick the most common text through it |

---

### 9-26. "Tokenization" tab

Shows how ways of writing the same thing are cut into tokens and how that changes the next token, and feeds a text cut the unusual way. Every run is one pass of the text as it is (no chat template), read at the last position at temperature 1. No 3D view.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Run the lines | Button | — | One run per line of "Ways of writing it" |
| Open in Debugger | Button | — | Steps through the picked line (temperature 0) |
| Ways of writing it | Text area | the addition example | One way of writing per line; spaces count, empty lines are skipped |
| Answer | Input field | 5 | Its probability is shown per line. A word gets a leading space unless the line ends in one. Empty = no answer column |
| Example | Buttons | — | Addition written four ways · Big numbers (1000 / 1,000 / 1 000) · A space at the end · Upper and lower case · Other languages |
| Cut a text the unusual way: text | Input field | "Paris is the capital of" | The text to feed with other tokens |
| Characters / Bytes / My cuts (\|) | Choice buttons | Characters | One token per character / per UTF-8 byte / each piece between \| marks tokenised on its own |
| Only this part | Input field | Paris | Characters and Bytes only: only the first occurrence of this part is cut up; empty = the whole text |
| Answer (unusual cut) | Input field | France | Its probability with both cuts |
| ▶ Compare the two cuts | Button | — | Runs the usual tokens and the unusual tokens once each |

Results:

| Part | Content |
| --- | --- |
| Tokens and the next token | One row per line: the line (␣ = space), its tokens, their number, the top 3 next tokens and the answer's probability. A token that holds only part of a character shows its bytes (‹E6 97›). Click a row for its bytes |
| Bytes of the line | Three rows lined up byte by byte: characters, UTF-8 bytes (hex) and tokens. A token that holds only part of a character is red and shows its number. The first 96 bytes are shown |
| Usual cut and unusual cut | Both token rows (the cut part has red edges), the top 5 next tokens of each, the answer's probability with each, whether the top token changes, and KL between the two next-token distributions. "Open the unusual cut in Debugger" steps through the unusual tokens |

---

### 9-28. "Distillation" tab

Knowledge distillation, level 1. **Teacher = the loaded LLM model. Student = a vector of scores**, one number (a logit) per candidate. Normally the student is a small model too; here a vector stands in for it, for practice, and no second model exists. Two students learn the teacher's next-token distribution on one prompt. The teacher's prediction is read once (one pass of the prompt through a fresh copy of the model, at temperature 1); parts switched off on other tabs and steering do not apply to it, and its weights and the Debugger's run are never changed. Its K most likely next tokens become the candidates. Both students start from the same scores and get the same updates (plain gradient descent, same learning rate): **student A** learns only the teacher's top-1 token (cross-entropy with a one-hot label, temperature 1); **student B** learns the teacher's whole distribution inside the candidates (T² × KL(teacher ‖ student) at the distillation temperature T; its gradient is T × (student − teacher) at T). Learning is not random: the same settings always give the same numbers. Only the word that B adds to the sentence is drawn. The tab is in its own group, **Train a student**.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Read the teacher's prediction | Button | — | Runs the prompt once and puts both students at the start (update 0) |
| Open in Debugger | Button | — | Steps through the teacher's prompt (temperature 0) |
| Definition box (right of the buttons; below them in a narrow window) | Text, always shown | — | "Teacher = LLM model (name of the loaded model)", "Student = vector of scores (K numbers, one per candidate)", with the K in use, and a line saying that a vector stands in for the small model |
| Prompt | Prompt box | shared with Home | The prompt (chat or raw format as on Home) |
| Example | Buttons | — | "List: red dog blue cat red" (the animal list of study S53) · "The capital of France is Tokyo. The capital of France is" (GPT-2 puts Tokyo first: the teacher is wrong, and student A learns only that mistake; with another model loaded the note under the examples makes no claim and says to check whether Tokyo or Paris comes first) |
| Candidates (K) | Number field | 5 | 2 – 20 |
| Distillation temperature T | Number field | 1 | 0.1 – 10. Used only while student B learns; it is not the generation temperature of Home and is never used to generate text |
| Learning rate | Number field | 1 | 0.001 – 10, the same for both students |
| Starting logit | Number field | 0 | −10 – 10, every candidate in both students (so both start at 1/K each) |
| Back to the defaults | Button | — | K 5, T 1, learning rate 1, starting logit 0 |
| +1 update / +10 / +100 | Buttons | — | Updates both students that many times |
| ▶ Auto / ⏸ Pause | Button | — | One update per frame until paused; leaving the tab pauses it |
| ↺ Start over | Button | — | Both students back to the starting logits (no new run of the model) |

Changing a setting starts both students over from the teacher's prediction already read (no new run); a value out of range is used at the nearest limit, and a yellow line says which values the students use. The updates stop at 10,000.

**Distilled sentence** (green box in the left column, above the prompt, always shown) and **Next word** (in the Training card). Distil one word, add it to the text, and go on with the next word until the sentence is finished:

| Control (UI label) | Type | Effect |
| --- | --- | --- |
| Add A's top word "…", go on → | Button (orange) | Adds student A's most likely token to the text, reads the teacher on the longer text and starts both students over. A copies the teacher's top-1, so using only this button gives the text the teacher writes at temperature 0 |
| Draw a word with B, go on → | Button (blue) | Draws one word from the teacher's top K (the candidates) and goes on in the same way. The chances are the probabilities student B has learned, which get closer to the teacher's shares inside the candidates with more updates. The draw is not repeatable |
| ↶ One word back | Button | Takes back the last word; the teacher and the students return as they were, without a new run |
| Restart the sentence | Button | Takes back all added words |

Both adding buttons need at least one update: before it all candidates are equal. An added word is one token, so a long word can take several steps. Orange words were added by A, blue ones by B; the tooltip gives the student's probability, the updates and the teacher's rank. In raw text the words also go into the prompt box (shared with Home); with the chat template they go into the answer and the question stays as it is. After a full stop, "!", "?" or a line break the page says that the sentence is finished, and you can still go on; the model's own end mark finishes the text and is not added. At the model's context limit no more words can be added. Editing the prompt ends the sentence. Every word gets new vectors: the students do not remember the sentence. The CSV gets one row per added word.

Results:

| Part | Content |
| --- | --- |
| Note (always shown) | "The students copy the teacher's distribution for this one input only. This does not show how they would do on other sentences (generalisation)." |
| Training | The number of updates, the buttons, KL(teacher ‖ A) and KL(teacher ‖ B) now, and which student is closer to the teacher |
| Teacher and students | One row per candidate (most likely first; the first is marked "teacher's top-1"): the token, the teacher's probability over the whole vocabulary in small print, then three bars, teacher, student A and student B, each inside the candidates (adding up to 100%). Under the bars: the share of the teacher's probability the candidates hold and the share outside them, which the students never see. With T ≠ 1 a line gives B's target at T |
| KL(teacher ‖ student) at temperature 1 | Line chart of both students over the updates (orange A, blue B); the common yardstick |
| Training loss of each student | Line chart of each student's own loss: A cross-entropy with the top-1, B T² × KL at T |

With the S53 example values (dog, cat, fox, car, wolf; starting logit 0, T 1, learning rate 1) A is closer to the teacher after the first update (KL 0.1886 vs 0.2755), B from the third update on (0.1879 vs 0.1074); after 100 updates A puts 99.19% on the top token and B matches the teacher. Because B's logits are free, B ends at the teacher for any T; T only changes the path. The CSV (see 9-20) holds the settings, the candidates with the teacher's and the students' logits and probabilities, and the loss and KL of both students after every update.

---

### 9-29. "What if (formulas)" tab

Changes formulas of the model, as in the Debugger (3-13), and compares the model with the original model on the same prompt and settings: the two free texts, the next-token distributions on the same text, and the inside of the model. One number of one formula can be swept. The tab keeps its own list of edits; formula edits of the Debugger do not change the other Experiment tabs. Every run is on the CPU.

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| ▶ Compare | Button | — | Generates with the original model and with the switched-on edits (same prompt, settings and seed), then lets both models read the same text in one pass each. Cannot be pressed without a switched-on edit, or while a switched-on formula uses c |
| Temperature 0 / Max output tokens | Toggle / Input field | as the other tabs | Shared with the other comparison tabs (9-2) |
| Open in Debugger | Button | — | Steps through the prompt with this tab's switched-on edits; they become the Debugger's list of modified formulas |
| Edited formulas | List | empty | Up to 6 switched on (an edit of all blocks counts as one), with ON/OFF and ✕. The same op in overlapping places is refused with the reason, as in the Debugger |
| Op / Where | Drop-downs | Attention scores / All blocks | The op to change and the block it applies to (all blocks or one block; ops outside the blocks have no choice) |
| Variants / formula / ＋ Add | Buttons / Input field / Button | the original formula | The same variants and expression language as the Debugger. The name **c** may be used for a sweep. As in the Debugger, the hover text and a line under the box say why the formula of some variants differs from the button's label (3-13) |
| Copy the Debugger's list (n) | Button | — | Replaces this tab's list with the Debugger's list |
| Ideas to start with | Buttons | — | Shown while the list is empty: Attention scores ÷ c (all blocks), Softmax temperature 2 (all blocks), MLP residual add × 0.5 (block 0) |
| Text both models read | Choice buttons | The original model's text | Which free text both models read for the same-sequence comparison (`reference_sequence` original / edited) |
| Inside the model | Choice buttons | Residual stream + attention | Residual stream + attention: the two residual adds of each block and attention scores and weights per head. Every op: every op of the pass but the logits, probabilities and sampling |
| Values of c | Input field | 1, 2, 4, 8, 16, 32, 64 | 1 to 20 numbers separated by commas or spaces |
| Also generate the text with each value | Check box | off | Off: each value compares only the next token after the prompt. On: each value also generates the text and records its first difference |
| ▶ Sweep (n values) | Button | — | Needs exactly one switched-on formula that uses c. The values run in order; Cancel keeps the values done so far |

Results:

| Part | Content |
| --- | --- |
| Generated text | Both free texts; the first token where they differ is marked |
| Same text, next token | Mean KL(original ‖ edited), largest KL, mean entropy of each, and positions where the top token changed. One row per token of the text read: the token, its probability and rank with each model, the entropy of each distribution, KL, and the top token of each. Probabilities are at temperature 1, without the repetition penalty. KL is over the whole vocabulary in nats; edited probabilities below 1e-12 count as 1e-12 |
| Probability of each token / position | The same bars and top-5 table as "Switch off or scale parts" (9-4) |
| Inside the model | A map of blocks × ops: the mean of ‖edited − original‖ / ‖original‖ over positions (and heads). Click a cell for one row per position: cosine similarity, L2 norm of each side and of the difference, largest absolute difference, mean and standard deviation (population) of each side. Masked attention cells are left out; an all-zero vector has no cosine |
| Sweep | A line chart over the values of c (red: KL of the next token; blue: the probability the edited model gives to the original model's top token) and a table: the formula, KL, both entropies, the original top token's probability with both, the edited top token, and with text generation the first difference. A value whose formula gives NaN or ∞ shows where it stopped |
| Analysis export | **JSON**: everything for programs and the source to restore a run from: `schema_version` 1, app version and commit (`app_commit`), model, prompt tokens, generation settings (`top_k_zero_means_off`), `score_temperature` 1, KL direction, unit and floor, the edits (operation, scope, `block_ids_0based`, original and edited formula, variables), `reference_sequence`, both texts with `first_diff_generated_index_0based`, and every table. **CSV · next_token / inside / generation / sweep**: one table each. English keys, numbers not rounded (the shortest text that gives the same number back), indices 0-based unless the key says `1based`, tokens as `token_id`, `token_raw` (decoded alone, leading space kept), `token_display` and `token_bytes_hex`. A number that is not finite is an empty cell and the row's `status` says why. UTF-8 without BOM, LF line ends. The **Save CSV** button of the page saves the usual spreadsheet report (9-20) |

When the edited formula gives NaN or ∞, the edited run stops and the message says at which block and op; the original text is still shown. The result is marked out of date when the prompt, the settings, the switched-on edits or the comparison options change. Formula edits change only this run's calculation, not the weights: this is not a model retrained with the new formula.

---

## 10. Logs

### 10-1. Purpose and intent

The Logs page shows the app's record of what it did (model loading, generated tokens, breakpoints, actions, errors and so on), with timestamps. The record can be copied and saved as a file.

### 10-2. When it is shown

| State | Display |
| --- | --- |
| Always | Can be opened (including before a model is loaded and after a loading failure) |
| No entry matches | "No entries." |

The step keys do not work (1-6).

### 10-3. Layout

```
┌ Toolbar: Record level [debug][info][warn][error] | Show [debug and above ▼] | [Filter text] | Copy all | Download all (.log) | (with a filter on: Copy the N shown | Download the N shown (.log)) | Clear view | status ┐
├──────────────────────────────────────────────────────────────────────────────┤
│ 2026-12-09T21:40:12.345+09:00 INFO  [token] #3 " Paris" {…}                                │
│ …                                                                                      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 10-4. Toolbar

| Control (UI label) | Type | Default | Effect |
| --- | --- | --- | --- |
| Record level | Display only | — | The name of the following choice buttons |
| debug / info / warn / error | Choice buttons | info (or the saved value) | Chooses the lowest level recorded from now on. Saved in `lsd.logLevel`. Entries already recorded do not change |
| Show | Display only | — | The name of the following drop-down |
| debug and above / info and above / warn and above / error and above | Drop-down | debug and above | Chooses the lowest level shown among the recorded entries |
| Filter text | Input field | Empty | Shows only lines containing the text typed (case-insensitive) |
| Copy all | Button | — | Copies every recorded entry to the clipboard. On success "Copied"; on failure "Copy failed" |
| Download all (.log) | Button | — | Saves every entry, whatever the filter, as `llm-step-debugger-<number>.log` |
| Copy the N shown | Button | — | Only while "Show" is above debug or "Filter text" is not empty. Copies only the entries listed now (the same N as the status, at most the newest 1,500). Disabled when nothing is listed. Tooltip "Only the entries the filter shows now (level and text), oldest first, at most 1,500" |
| Download the N shown (.log) | Button | — | Same condition. Saves only the entries listed now as `llm-step-debugger-<number>-filtered.log` |
| Clear view | Button | — | Clears the entries in memory. Files in the `logs` folder are not deleted |
| Status | Display only | — | "85 of 120 entries · also saved to logs/app-YYYY-MM-DD.log while npm start is running" |

#### Record levels

| Level | What is recorded |
| --- | --- |
| debug | Everything, including the compute time of each op, step commands, key presses and page changes |
| info | Start-up information, model loading, generated tokens, breakpoints, start and end of runs, start and end of experiments, context resets |
| warn | Things that need attention |
| error | Errors |

Entries below the record level are not kept, so with the record level at info, "debug and above" does not show any debug entries.

### 10-5. The log itself

| Element | Content |
| --- | --- |
| One line | One entry. Format `time level [category] message {extra information}` |
| Time | The PC's time (ISO 8601 with time zone) |
| Colour | debug grey, info white, warn yellow, error red |
| Lines shown | Up to the newest 1,500 matching entries |
| Entries kept | Up to 5,000 in memory |

The message and extra information are in English whatever the display language.

| Category | Content |
| --- | --- |
| `weights` | Loading model files |
| `model` | Switching models |
| `session` | Start and end of runs, breakpoints, auto-step, context resets |
| `token` | Generated tokens (ID, probability, rank, random number, candidates left, top 3, time, memory) |
| `experiment` | Start, end, cancel and failure of comparisons and steering |
| `kv3d` | Creating the 3D views, WebGL errors |
| `op` | One entry per op (debug) |
| `command` | Step commands (debug) |
| `ui`, `keys` | Page changes, key presses (debug) |

### 10-6. Saving to a file

When running with `npm start`, entries are also appended to `logs/app-YYYY-MM-DD.log` (one file per day). In other environments (a hosted copy and so on) nothing is saved to a file.

---

## 11. Settings

### 11-1. Purpose and intent

The Settings page switches the display language, and shows and manages where model files are loaded from (local file, browser cache, Hugging Face). For each file it shows where it was read from, whether each source has the file, paths and URLs, and the browser's storage use, and it can delete the browser cache.

### 11-2. When it is shown

It can always be opened. Pressing the source link in the model status of the top bar (1-2) also opens it. The step keys do not work.

### 11-3. Layout

```
┌ Language  Display language of the app   [EN][ES][中文][日本語] ────────────────────────────────┐
├ Where model files come from  checked in this order each time a model loads ─────────────┤
│  1. Local file … 2. Browser cache … 3. Hugging Face …                                     │
│  Note on the environment                                                              │
│  Browser storage used by this site: … [Clear whole browser cache] [Re-check]             │
├ GPT-2 small panel ──────────────────────────────────────────────────────────────┤
│  One block per file                                                                   │
├ SmolLM2-135M-Instruct panel ────────────────────────────────────────────────────┤
│  One block per file                                                                   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 11-4. Language

| Control (UI label) | Type | Content |
| --- | --- | --- |
| Language | Display only | Heading |
| Display language of the app | Display only | Right of the heading |
| EN / ES / 中文 / 日本語 | Choice buttons | Same as the language switch in the top bar (1-2) |

### 11-5. Where model files come from

| Element | UI text |
| --- | --- |
| Heading | Where model files come from |
| Right of the heading | checked in this order each time a model loads |
| 1 | **Local file** in `public/models/<model>/` (saved by `npm run download-model`) |
| 2 | **Browser cache** `llm-step-debugger-v1` (a copy kept after the first download) |
| 3 | **Hugging Face** (downloaded, then saved to the browser cache) |

Note on the environment:

| State | UI text |
| --- | --- |
| Checking | Checking for the dev server… |
| Running with `npm start` | Running with `npm start`: full paths on this PC are shown. |
| Otherwise | Not running with `npm start` (for example a hosted copy): a browser cannot see folders on disk, so only URLs are shown. |

#### Storage and actions

| Control (UI label) | Type | Content / effect |
| --- | --- | --- |
| Browser storage used by this site: 834.2 MB of 120.5 GB allowed | Display only | How much this app's address stores in the browser, and the limit the browser allows |
| Clear whole browser cache | Button | Deletes the browser cache of both models (the same as "Clear browser cache" on Home) |
| Re-check | Button | Checks again whether each source has each file and its size, and the storage use |

### 11-6. Per-model panels

Two panels are shown side by side: GPT-2 small and SmolLM2-135M-Instruct.

#### Panel heading

```
GPT-2 small [in use] · openai-community/gpt2                    [Remove from browser cache]
```

| Control (UI label) | Type | Content / effect |
| --- | --- | --- |
| Model name | Display only | GPT-2 small / SmolLM2-135M-Instruct |
| in use | Display only (tag) | The model loaded now. The panel is highlighted too |
| Hugging Face repository name | Display only | `openai-community/gpt2` / `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Remove from browser cache | Button | Deletes only this model's browser cache |

#### One block per file

For GPT-2 the one file `model.safetensors`, and for SmolLM2 the three files `config.json`, `tokenizer.json` and `model.safetensors`, are shown like this.

```
model.safetensors     read from local file (public/models) · 548.1 MB · 2026-12-09 21:30:05 · 2310 ms

 1  Local file · found · 548.1 MB               [used]
    path  C:\myprojects\llm-visual-step-debugger\public\models\gpt2\model.safetensors   [Copy]
    URL   http://localhost:5173/models/gpt2/model.safetensors                          [Copy]
 2  Browser cache · not cached
    key   https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors  [Copy]
 3  Hugging Face · downloaded only when 1 and 2 are missing
    URL   https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors  [Copy]
```

| Element | UI text | Content |
| --- | --- | --- |
| Right of the file name | "read from local file (public/models) · 548.1 MB · 2026-12-09 21:30:05 · 2310 ms" | The source actually read in this tab, size, time and duration |
| Same (not read) | not read in this tab | — |
| Row 1 | Local file · found / not found | With the size |
| Row 2 | Browser cache · cached / not cached | With the size |
| Row 3 | Hugging Face · downloaded only when 1 and 2 are missing | — |
| Checking | checking… | While checking whether the file exists |
| used | used | Tag on the row of the source actually used. The row is highlighted too |
| path | path | Only with `npm start`. The full path on this PC |
| URL | URL | The file's URL |
| key | key | The browser cache key |
| Copy | Copy (button) | Copies that row's path, URL or key to the clipboard. Shows "Copied" after pressing |

When a file chosen with "Load local .safetensors…" on Home is in use, a row headed "File chosen on Home" is added, showing the file name under "name", and "Browsers give a page only the name of a chosen file, never its folder.".

#### Safety check of each file

At the top of each model, "version" shows the fixed version (commit) on Hugging Face that the app uses. Under the name of a file that was read, this appears:

| Element | UI text | Content |
| --- | --- | --- |
| Mark | ✓ Verified / ! Unregistered | The result, with the reason next to it |
| SHA-256 | SHA-256 | The fingerprint calculated from the file, with a Copy button |
| Structure and numbers | no extra or missing data · numbers not checked again (published file) | Only for `model.safetensors`. For an unregistered file the second part is "no NaN or infinity" |

---

### 11-7. Compute device

The panel between Language and Where model files come from. It chooses where the model's math runs. Runs started after a change use it (a run already started keeps its device).

| Control (UI label) | Type | Default | Content / effect |
| --- | --- | --- | --- |
| Compute device | Display only | — | Heading. Right of it: "where the model’s math runs" |
| CPU (JavaScript) | Radio button | Chosen | "Default. Its results are the ones checked against PyTorch." |
| GPU (WebGPU) | Radio button | — | "Uses the graphics card (NVIDIA, AMD, Intel or Apple) through the browser. Much faster for long prompts and “Generate all”." Choosing it looks for a GPU at once |
| GPU status | Display only | — | Only while GPU is chosen: "Looking for a GPU…", "GPU found: <name>", or in yellow "GPU not available (<reason>). Runs use the CPU." |
| Last GPU error | Display only | — | Only after a GPU run failed: "The last GPU run failed and went on with the CPU: <message>" (yellow) |
| Scope | Display only | — | "GPT-2 small and SmolLM2 both run on the GPU. On the Experiment page, “Switch off or scale parts” and “Add a direction (steering)” use it too; the other studies run on the CPU." and "A change applies to the next run started from Home." |
| Note | Display only (yellow box) | — | Whether the GPU works depends on the graphics card model, its driver and the browser (Chrome or Edge recommended); only tested on three cards (AMD Radeon 680M, NVIDIA GeForce GTX 1050 Ti and AMD Radeon 8060S), so other cards may hit bugs; it may fail, be slow or give wrong values, so switch back to CPU then; what the comparison's differences mean |
| Compare CPU and GPU | Button | — | Runs one greedy pass over a fixed English sentence on both devices. Uses the loaded model. Cannot be pressed until a model is loaded ("Load a model on Home to compare.") |

- The choice is saved in the browser (`lsd.device`) and used the next time the app opens.
- On the GPU, the whole token is computed first and every intermediate result is copied back; the Debugger then shows the ops one by one as on the CPU. Stepping, breakpoints, Back, every page, switched-off or scaled parts and steering work the same.

Comparison result:

| Element | Content |
| --- | --- |
| Verdict | Green "Same results: the differences are only rounding." when every difference is 0.001 or less, otherwise red "Different results: this GPU does not compute correctly here. Please use the CPU." |
| Times and next token | "One pass over N tokens: CPU N ms, GPU N ms" · "Next token on both: …" or "Next token differs: CPU …, GPU …" |
| Table | One row per op kind: Op, Block (the block with the largest difference), Largest difference (relative to the largest CPU value, e.g. 7.2e-7; red above 0.001) |

## 12. Appendix

### 12-1. Keyboard shortcuts

| Key | Action | Pressed while computing | Breakpoints | Pressed during auto step |
| --- | --- | --- | --- | --- |
| `→` / `F11` | Step into (one op forward) | Ignored | Not involved | Stops auto step, then runs |
| `↓` / `F10` | Step over (to the first op after leaving the block; outside a block, one op) | Ignored | Stops | Same |
| `↑` / `Shift`+`F11` | Step out (to this token's Sampling) | Ignored | Stops | Same |
| `←` | Back (one op, within the current token) | Ignored | — | Same |
| `N` | Next token (to the first op of the next token) | Ignored | Stops | Same |
| `F8` | Continue (to a breakpoint or the end of generation) | — | Stops | Same |
| `Esc` | Pause | Stops at the next op boundary | — | Stops auto step |
| `A` | Start or stop auto step (Step into every second) | Stops the computation, then starts auto step | Stops | Stops auto step |

| Item | Content |
| --- | --- |
| Pages where the keys work | Debugger, Network, 2D, 3D, Weights, Analysis |
| Pages where the keys do not work | Home, Experiment, Logs, Settings |
| When keys are ignored | An input field, text area, number field or drop-down has focus; `Ctrl`, `Alt` or `Cmd` is held |
| Focus where keys still work | Checkboxes, radio buttons, buttons |

### 12-2. The ops of one token

#### GPT-2 small (149 ops)

| No. | Op (UI label) | Colour | Formula (as on screen) | Weights used | Output shape |
| --- | --- | --- | --- | --- | --- |
| 1 | Embedding | blue | `x = wte[token] + wpe[position]` | wte, wpe | [T, 768] |
| 1 + 12b + 1 | LayerNorm 1 | red | `h = (x − mean(x)) / std(x) · γ + β` | h.b.ln_1 | [T, 768] |
| 1 + 12b + 2 | Q, K, V projection | red | `[Q \| K \| V] = h · W_attn + b_attn   (768 → 2304)` | h.b.attn.c_attn | [T, 2304] |
| 1 + 12b + 3 | Attention scores | red | `S = Q · Kᵀ / √64   (future positions masked)` | — | [12, T, T] |
| 1 + 12b + 4 | Softmax | red | `A = softmax(S) per row` | — | [12, T, T] |
| 1 + 12b + 5 | Weighted sum of values | red | `O_head = A · V_head, heads concatenated` | — | [T, 768] |
| 1 + 12b + 6 | Attention output projection | red | `a = O · W_proj + b_proj   (768 → 768)` | h.b.attn.c_proj | [T, 768] |
| 1 + 12b + 7 | Residual add (attention) | red | `x = x + a` | — | [T, 768] |
| 1 + 12b + 8 | LayerNorm 2 | yellow | `h = (x − mean(x)) / std(x) · γ + β` | h.b.ln_2 | [T, 768] |
| 1 + 12b + 9 | MLP up-projection | yellow | `u = h · W_fc + b_fc   (768 → 3072)` | h.b.mlp.c_fc | [T, 3072] |
| 1 + 12b + 10 | GELU activation | yellow | `g = GELU(u) ≈ 0.5u(1 + tanh(√(2/π)(u + 0.044715u³)))` | — | [T, 3072] |
| 1 + 12b + 11 | MLP down-projection | yellow | `m = g · W_proj + b_proj   (3072 → 768)` | h.b.mlp.c_proj | [T, 768] |
| 1 + 12b + 12 | Residual add (MLP) | yellow | `x = x + m` | — | [T, 768] |
| 146 | Final LayerNorm | green | `h = LN_f(x)` | ln_f | [T, 768] |
| 147 | Logits | green | `z = h_last · wteᵀ   (768 → 50,257)` | wte | [50257] |
| 148 | Probabilities | green | `p = softmax(z / T), keep top-k, then top-p` | — | [50257] |
| 149 | Sampling | green | `r ~ U(0,1); pick first token whose cumulative p > r` | — | [50257] |

b is the block number (0 to 11), T the number of tokens. For example, block 4's Softmax is op 1 + 48 + 4 = 53.

#### SmolLM2-135M-Instruct (395 ops)

| No. | Op (UI label) | Colour | Formula (as on screen) | Weights used | Output shape |
| --- | --- | --- | --- | --- | --- |
| 1 | Embedding | blue | `x = embed_tokens[token]` | embed_tokens | [T, 576] |
| 1 + 13b + 1 | RMSNorm 1 | red | `h = x / √(mean(x²) + ε) · γ` | layers.b.input_layernorm | [T, 576] |
| 1 + 13b + 2 | Q, K, V projection | red | `Q = h·W_qᵀ (576 → 576),  K = h·W_kᵀ,  V = h·W_vᵀ (576 → 192 each)` | q_proj, k_proj, v_proj | [T, 960] |
| 1 + 13b + 3 | RoPE | red | `[a, b] → [a·cos θ − b·sin θ,  b·cos θ + a·sin θ]   θ = p / 100000^(2i/64)` | — | [T, 768] (rotated Q and K) |
| 1 + 13b + 4 | Attention scores | red | `S = Q_h · K_⌊h/3⌋ᵀ / √64   (future positions masked)` | — | [9, T, T] |
| 1 + 13b + 5 | Softmax | red | `A = softmax(S) per row` | — | [9, T, T] |
| 1 + 13b + 6 | Weighted sum of values | red | `O_h = A_h · V_⌊h/3⌋, heads concatenated` | — | [T, 576] |
| 1 + 13b + 7 | Output projection | red | `a = O · W_oᵀ   (576 → 576, no bias)` | o_proj | [T, 576] |
| 1 + 13b + 8 | Residual add (attention) | red | `x = x + a` | — | [T, 576] |
| 1 + 13b + 9 | RMSNorm 2 | yellow | `h = x / √(mean(x²) + ε) · γ` | post_attention_layernorm | [T, 576] |
| 1 + 13b + 10 | Gate and up projections | yellow | `g = h · W_gateᵀ,  u = h · W_upᵀ   (576 → 1536 each)` | gate_proj, up_proj | [T, 3072] |
| 1 + 13b + 11 | SwiGLU | yellow | `s = SiLU(g) × u,   SiLU(g) = g · sigmoid(g)` | — | [T, 1536] |
| 1 + 13b + 12 | MLP down projection | yellow | `m = s · W_downᵀ   (1536 → 576, no bias)` | down_proj | [T, 576] |
| 1 + 13b + 13 | Residual add (MLP) | yellow | `x = x + m` | — | [T, 576] |
| 392 | Final RMSNorm | green | `h = RMSNorm_f(x)` | norm | [T, 576] |
| 393 | Logits | green | `z = h_last · embed_tokensᵀ   (576 → 49,152)` | embed_tokens | [49152] |
| 394 | Probabilities | green | Same as GPT-2 | — | [49152] |
| 395 | Sampling | green | Same as GPT-2 | — | [49152] |

b is the block number (0 to 29). For example, block 4's Softmax is op 1 + 52 + 5 = 58. The shapes are written as they appear in the Debugger's title row. From the second token on, the tables include the rows of earlier tokens (the cache).

#### "What happens here" texts

The texts shown in the Debugger's "What happens here" (3-7). For SmolLM2, Softmax, the residual adds, Probabilities and Sampling show the same text as GPT-2.

#### GPT-2 small

| Op (UI label) | "What happens here" text |
| --- | --- |
| Embedding | Each token id selects one row of the token embedding matrix wte (50,257 × 768). A position vector from wpe is added so the model knows where the token sits. The result is the start of the residual stream: one 768-number vector per token. |
| LayerNorm 1 | Each token vector is shifted to mean 0 and scaled to standard deviation 1, then multiplied by the learned gain γ and shifted by the learned bias β. This keeps values in a stable range before attention. |
| Q, K, V projection | One matrix multiplication produces three vectors per token: a query Q (what am I looking for?), a key K (what do I contain?) and a value V (what do I pass on?). Each is 768 wide and is split into 12 heads of 64 numbers. |
| Attention scores | For each head, every token compares its query with the keys of itself and all earlier tokens. A large dot product means a good match. Later tokens are hidden (−∞) so the model cannot look ahead. |
| Softmax | Each row of scores becomes a probability distribution that sums to 1: how much this token attends to each earlier token. Many heads show clear patterns, such as looking at the previous token or at the first token. |
| Weighted sum of values | Each token collects a mix of the value vectors of the tokens it attends to, weighted by the attention probabilities. The 12 heads (64 numbers each) are placed side by side into one 768-number vector. |
| Attention output projection | A linear layer mixes the outputs of the 12 heads into the update that attention adds to the residual stream. |
| Residual add (attention) | The attention result is added to the residual stream rather than replacing it. Information from earlier layers flows through unchanged; each layer only writes an update. |
| LayerNorm 2 | The residual stream is normalised again, this time as input to the MLP. |
| MLP up-projection | Each token vector is expanded to 3,072 "neurons". Each neuron is a learned pattern detector; its value says how strongly the pattern is present. |
| GELU activation | A smooth non-linearity: negative values are pushed close to zero, positive values pass through. Only a few neurons stay strongly active for each token. |
| MLP down-projection | The active neurons write their learned output vectors back into 768 dimensions. MLP layers are thought to store much of the model's factual knowledge. |
| Residual add (MLP) | The MLP update is added to the residual stream. This is the output of the block and the input of the next one. |
| Final LayerNorm | After the last block the residual stream is normalised one last time. Only the last token's vector is used to predict the next token. |
| Logits | The last token's vector is compared (dot product) with every row of the token embedding matrix. GPT-2 reuses wte as its output matrix. Each of the 50,257 results is a raw score for one possible next token. |
| Probabilities | Scores are divided by the temperature T (lower = sharper), turned into probabilities, then cut to the k most likely tokens and to the smallest set whose probabilities add up to p. The rest are set to 0. |
| Sampling | A random number (from the fixed seed, so runs repeat) picks one token in proportion to its probability. With temperature 0 the most likely token is always chosen. The token is appended and the whole pass runs again for the next one. |

#### SmolLM2-135M-Instruct

| Op (UI label) | "What happens here" text |
| --- | --- |
| Embedding | Each token id selects one row of embed_tokens (49,152 × 576). Unlike GPT-2, no position vector is added here: SmolLM2 tells positions apart later, inside attention, by rotating the queries and keys (RoPE). |
| RMSNorm 1 | Each token vector is divided by its root mean square, then multiplied by the learned gain γ. Unlike GPT-2's LayerNorm, the mean is not subtracted and there is no bias β. It is cheaper and works just as well. |
| Q, K, V projection | Three separate matrices make the query, key and value of each token. There are 9 query heads but only 3 key/value heads of 64 numbers (grouped-query attention, GQA), so K and V are a third the size of Q. That makes the KV cache 3 times smaller. Columns: Q 0–575, K 576–767, V 768–959. |
| RoPE | Rotary position embedding. Every query and key head (64 numbers) is split into 32 pairs (dimension i with i + 32), and each pair is rotated by an angle θ that grows with the token's position p. The first pairs turn fast, the last ones barely move. After the rotation, the dot product of a query and a key depends on how far apart the two tokens are: this is how the model knows word order. V is not rotated. Columns: Q 0–575, K 576–767. |
| Attention scores | Each of the 9 query heads compares its (rotated) query with the keys of itself and all earlier tokens. Heads 0–2 share key head 0, heads 3–5 key head 1, heads 6–8 key head 2. Later tokens are hidden (−∞) so the model cannot look ahead. |
| Weighted sum of values | Each token collects a mix of value vectors, weighted by the attention probabilities. Three query heads read the same value vectors but each with its own weights. The 9 head outputs (64 numbers each) are placed side by side into one 576-number vector. |
| Output projection | A linear layer mixes the outputs of the 9 heads into the update that attention adds to the residual stream. SmolLM2 has no bias vectors anywhere. |
| RMSNorm 2 | The residual stream is normalised again (root mean square, gain γ only), this time as input to the MLP. |
| Gate and up projections | Two matrices expand each token vector to 1,536 neurons each. "up" carries the content, "gate" decides how much of it passes. Columns: gate 0–1535, up 1536–3071. |
| SwiGLU | The gate goes through SiLU (close to 0 for negative values, close to g for positive ones) and multiplies the up value neuron by neuron. A neuron is strong only when its gate opens and its up value is large. This gated MLP replaces GPT-2's GELU and learns better for the same size. |
| MLP down projection | The 1,536 neurons write their learned output vectors back into 576 dimensions. |
| Final RMSNorm | After the 30th block the residual stream is normalised one last time. Only the last token's vector is used to predict the next token. |
| Logits | The last token's vector is compared (dot product) with every row of the token embedding matrix. Like GPT-2, SmolLM2 reuses embed_tokens as its output matrix. Each of the 49,152 results is a raw score for one possible next token. |

### 12-3. Information saved in the browser

localStorage keys and their content. Deleting this site's data in the browser resets everything to the defaults.

| Key | Content | Changed on | Scope |
| --- | --- | --- | --- |
| `lsd.lang` | Display language (en / es / zh / ja) | Top bar, Settings | Whole app |
| `lsd.model` | The chosen model | Home | Whole app |
| `lsd.text` | The prompt text | Home, Experiment | Shared by all models |
| `lsd.chat.<model>` | Prompt format (chat / raw) and system message | Home, Experiment (format only) | Per model |
| `lsd.settings.<model>` | The 5 generation settings | Home | Per model |
| `lsd.ablation.<model>` | Factor per part (parts with factor 1 are not saved) | Experiment (switch off or scale), "Switch all back on" on Home | Per model |
| `lsd.experiment.<model>` | Experiment page settings: tab, max output tokens, temperature 0, K/V group switch, factor applied by a click, directions A and B, block, largest strength, 5 strengths / 1 strength, and the settings of the four study tabs (9-15) | Experiment | Per model |
| `lsd.weightsFollow` | "Follow debugger" on the Weights page (on / off) | Weights | Whole app |
| `lsd.attn2d.view` | The view last chosen in 2D | 2D | Page |
| `lsd.kv3d.view` | The view last chosen in 3D | 3D | Page |
| `lsd.kv3d.drag.terrace` / `.spiral` / `.filter` | The 3D "Drag" choice (move / rotate) | 3D | Per view |
| `lsd.kv3d.filter.lock` | The locked camera view of Filter's Tower (position and target), when "Lock view" is on | 3D | — |
| `lsd.kv3d.filter.follow` | The Follow mode of Filter's Tower (smooth / chase / wide / orbit / cinema) | 3D | — |
| `lsd.kv3d.filter.aim` | "Watch the drop" while the Filter view is locked (1 / 0) | 3D | — |
| `lsd.net3d.drag` / `.follow` / `.shared` / `.links` / `.spacing` / `.glow` | Neural net view settings: Drag choice, Camera moves to the current block, Same colour scale, connections drawn, floor spacing, Light them up in the tower (6-9) | 3D | — |
| `lsd.net3d.pins.<arch>` | Pinned neurons (block, number, colour, shown) | 3D | Per model type |
| `lsd.logLevel` | Log record level | Logs | Whole app |

The browser's Cache Storage holds copies of model files downloaded from Hugging Face, under the cache name `llm-step-debugger-v1` (checked and deleted on the Settings page).

Not saved (lost when the page reloads): the session (generated tokens, stop position, op records, KV cache), breakpoints, experiment results, 2D and 3D display options (checkboxes, head, block), the Analysis tab and block, the cell selected in a heatmap, and the log display level and filter.

### 12-4. Effects across pages

| Where | Action | Pages and displays affected |
| --- | --- | --- |
| Top bar / Settings | Switching the language | The text of every page |
| Home | Pressing a model card | Discards the session and breakpoints. The model of every page. Prompt format, system message, generation settings and experiment settings switch to the saved values of the new model |
| Home | Typing the prompt | The Experiment page prompt (same value). The context gauge (while Home is open) |
| Home | Switching the prompt format | The Experiment page prompt format (same value) |
| Home | Changing generation settings | The next session. Comparisons and steering on the Experiment page (temperature, Top-k, Top-p, seed) |
| Home | Start buttons | A new session. Opens the Debugger page. Applies the experiment factors |
| Home | Switch all back on | The part factors on the Experiment page |
| Context gauge | ⟲ Reset | Discards the session. The debug status bar, the bottom status bar and every page that uses the session |
| Debug status bar / Debugger / keys | Step commands | Network, 2D, 3D, Weights, Analysis, mini network diagram, debug status bar, bottom status bar, context gauge |
| Debugger | Setting breakpoints | Carried over to the next session too |
| Debugger / Network | Pressing a weight name or box | Opens the Weights page showing that tensor |
| Mini network diagram | Pressing a box or band | The session position (every page) |
| 2D / 3D | "Run to Block N › Softmax" | The session position |
| 2D / 3D | "Open Block N › Softmax in the Debugger ↗" | The session position. Opens the Debugger page |
| 3D (Filter) | "Open this step in the Debugger ↗" | Opens the Debugger page |
| Experiment (switch off or scale) | Grid clicks, presets, Switch all back on | Home's display of switched-off and changed parts. The next session started from Home |
| Experiment | Typing the prompt | Home's prompt (same value) |
| Experiment | Open in Debugger | A new session. Debugger, Network, 2D, 3D and the mini network diagram show the changes or steering |
| Top bar | Source link | Opens the Settings page |
| Home / Settings | Clearing the browser cache | Where the model is loaded from next time |

### 12-5. Status messages

#### Why generation ended (bottom status bar, current position in the Debugger)

| UI text | Condition |
| --- | --- |
| Reached the N-token limit (raise "Max output tokens" on Home for more) | A run started from Home reached its max output tokens |
| Reached the N-token limit | A run started from the Experiment page reached its max output tokens |
| End of turn: the model wrote <\|im_end\|> | With SmolLM2's chat template, the end-of-answer token was chosen |
| End-of-text token <\|endoftext\|> | The end-of-text token was chosen |
| Stop token … | Another stop token was chosen |
| Context limit reached | The context limit was used up |
| Error | An error occurred during computation (details in the log) |

#### Model loading

| UI text |
| --- |
| Reading local file |
| Reading browser cache |
| Downloading from Hugging Face |
| Loading GPT-2 small… |
| Model not loaded |
| Could not load the model: … |

#### Stages while an experiment runs

| UI text | Tab |
| --- | --- |
| Unmodified model | Switch off or scale, Open in Debugger |
| Model with parts switched off | Switch off or scale |
| Reading the unmodified text with parts switched off | Switch off or scale |
| Building the steering vector | Steering |
| Generating with strength s | Steering |
| Reading the unmodified text with steering | Steering |
| Error: Direction A is empty | Steering |
| Running the prompt · Splitting the logit | Logit attribution |
| Running the repeated sequence · Measuring the loss | Induction heads |
| Occluding tokens | Input importance |
| Running the prompt · Switching parts off one by one | Knock out each head |
| Running the prompt · Trying other first tokens | Attention sink |
| Running the prompts · Finding the main directions · Logit lens | Residual trajectory |
| Running the clean and noised prompts · Restoring (runs) · Splitting the logit | Factual recall |
| Running the word at each position · Running both prompts | Position |
| Running the prompt · Sampling with setting A (B, C) | Sampling |
| Running the lines · Running the usual tokens · Running the unusual tokens | Tokenization |
| Error: The prompt is empty | Study tabs |

#### Texts when there is no session

| Page | UI text |
| --- | --- |
| Debug status bar | No run yet. [Start one on Home] |
| Debugger | No session yet / Enter a prompt on the Home page and press “Step from the start”. [Go to Home] |
| 2D / 3D | No session yet / Start a run from Home first. The 2D (3D) views follow the Debugger step by step. |
| Analysis | No session yet / Start a run from Home first. |

#### Buttons that cannot be pressed, and why (shown in tooltips)

| Page | Button | Reason text |
| --- | --- | --- |
| Home | The 3 start buttons | Type a question in the User box below first / Type a prompt below first (shown to the right of the heading) |
| Experiment (switch off or scale) | Open in Debugger | Wait until the run has finished / Type a prompt first |
| Experiment (steering) | ▶ Generate at each strength | Type direction A first. |
| Experiment (steering) | Open in Debugger | Wait until the run has finished / Press ▶ Generate at each strength first / A, B, the block, the strengths, the prompt or the settings changed: press ▶ Generate at each strength again first |
| Context gauge | ⟲ Reset | (Cannot be pressed without a session. The tooltip is the normal description) |

### 12-6. Glossary

The meaning of the terms used on screen.

| Term | Definition |
| --- | --- |
| Token | The unit in which the model handles text: a word, part of a word, a symbol, a word with a leading space and so on. GPT-2 has 50,257 kinds, SmolLM2 49,152 |
| Token ID | The number of a token in the vocabulary |
| Prompt | The token sequence first given to the model. With SmolLM2's chat template it includes the special tokens and the system message |
| System message | In a chat template, the instructions placed before the user message |
| Session | One run. Holds the prompt, the generated tokens, the stop position, the KV cache and the breakpoints |
| Pass | The computation for one token (from Embedding to Sampling). The first pass computes every token of the prompt |
| Op | The unit of computation at which the Debugger stops for one step (12-2) |
| Block (layer) | The repeating unit of a Transformer: a pair of attention and MLP |
| Embedding | The op that turns token IDs into vectors of numbers |
| Residual stream | The main stream of each token's vector. Each block's attention and MLP outputs are added to it |
| LayerNorm / RMSNorm | Ops that normalise a vector. RMSNorm does not subtract the mean and has no β |
| Attention | The computation in which each token gathers information from itself and the tokens before it |
| Query (Q), key (K), value (V) | The three vectors used in attention |
| Head | A unit of attention computed in parallel; 64 dimensions each |
| GQA (grouped-query attention) | Several query heads share one key/value head (SmolLM2) |
| Attention score | The dot product of Q and K divided by √64. Future positions are −∞ (masked) |
| Softmax | A function that turns a row of values into probabilities summing to 1 |
| RoPE | Rotates Q and K according to position (SmolLM2) |
| MLP | The part that processes each token separately. GPT-2: up → GELU → down; SmolLM2: gate and up → SwiGLU → down |
| Neuron | One dimension of the MLP's hidden layer (3,072 in GPT-2, 1,536 in SmolLM2) |
| Logit | The raw score of each vocabulary token |
| Temperature | The value the logits are divided by. 0 means greedy |
| Top-k / Top-p | Keep only the likely candidates: the k most likely / the smallest set whose probabilities reach p |
| Seed | The seed of the sampling random numbers |
| KV cache | Keeps the keys and values of earlier tokens and reuses them when computing the next token |
| Context window | The largest number of tokens the model can read at once (1,024 for GPT-2, 8,192 for SmolLM2) |
| Breakpoint | A mark on an op where the run stops |
| Step into / Step over / Step out | Advance one op / until leaving the block / until Sampling |
| Logit lens | Sends an intermediate block's residual stream through the final norm and the output matrix to see the prediction at that point |
| Ablation (switching off) | Setting a part's output to 0 (factor 0) |
| Factor | The value a part's output is multiplied by on the Experiment page (−5 to 5). 1 leaves it unchanged |
| Steering | Adding a direction vector (A − B) to the residual stream to change the generation |
| Strength | The value the direction vector is multiplied by in steering |
| KL divergence | How different two probability distributions are. 0 means the same |
| Weight tying | Reusing the embedding matrix as the output matrix (both models) |

### 12-7. UI text in four languages (English ⇄ Japanese ⇄ Spanish ⇄ Chinese)

The fixed UI texts (buttons, headings, checkboxes, short notes and so on) in the four display languages. Texts that contain numbers or tokens, and long descriptions, are given in the chapters above.

#### Top bar

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Home | ホーム | Inicio | 首页 |
| Debugger | デバッガー | Depurador | 调试器 |
| Network | ネットワーク | Red | 网络 |
| 2D | 2D | 2D | 2D |
| 3D | 3D | 3D | 3D |
| Weights | 重み | Pesos | 权重 |
| Analysis | 分析 | Análisis | 分析 |
| Experiment | 実験 | Experimento | 实验 |
| Logs | ログ | Registros | 日志 |
| Settings | 設定 | Ajustes | 设置 |
| Show the full paths and URLs of the model files | モデルファイルのフルパスと URL を表示 | Mostrar las rutas completas y las URL de los archivos del modelo | 显示模型文件的完整路径和 URL |
| Model not loaded | モデル未読み込み | Modelo no cargado | 模型未加载 |
| Compute: CPU (JavaScript) | 計算: CPU (JavaScript) | Cálculo: CPU (JavaScript) | 计算：CPU (JavaScript) |
| Compute: GPU | 計算: GPU | Cálculo: GPU | 计算：GPU |
| Compute device | 計算に使う装置 | Dispositivo de cálculo | 计算设备 |
| Compare CPU and GPU | CPU と GPU を比べる | Comparar CPU y GPU | 比较 CPU 和 GPU |
| Loading the 3D view… | 3D ビューを読み込み中… | Cargando la vista 3D… | 正在加载 3D 视图… |
| Loading the 2D views… | 2D ビューを読み込み中… | Cargando las vistas 2D… | 正在加载 2D 视图… |

#### Token roles

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| special token | 特殊トークン | token especial | 特殊 token |
| role name / line break | ロール名 / 改行 | nombre de rol / salto de línea | 角色名 / 换行 |
| system message | システムメッセージ | mensaje de sistema | 系统消息 |
| user message | ユーザーメッセージ | mensaje del usuario | 用户消息 |
| answer | 回答 | respuesta | 回答 |

#### Sources

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| local file (public/models) | ローカルファイル (public/models) | archivo local (public/models) | 本地文件 (public/models) |
| browser cache | ブラウザキャッシュ | caché del navegador | 浏览器缓存 |
| Hugging Face | Hugging Face | Hugging Face | Hugging Face |
| file chosen on Home | ホームで選んだファイル | archivo elegido en Inicio | 在首页选择的文件 |

#### Home

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Prompt | プロンプト | Prompt | 提示词 |
| Prompt format | プロンプトの形式 | Formato del prompt | 提示词格式 |
| Chat template (ChatML) | チャットテンプレート (ChatML) | Plantilla de chat (ChatML) | 对话模板 (ChatML) |
| Raw text (no template) | 生のテキスト（テンプレートなし） | Texto sin plantilla | 纯文本（不用模板） |
| System | システム | Sistema | 系统 |
| (empty) | （空） | (vacío) | （空） |
| Restore default system message | システムメッセージを既定に戻す | Restaurar el mensaje de sistema por defecto | 恢复默认系统消息 |
| User | ユーザー | Usuario | 用户 |
| Tokenization preview | トークン化のプレビュー | Vista previa de la tokenización | 分词预览 |
| input total | 入力合計 | total de entrada | 输入合计 |
| ␣ = leading space · ↵ = line break | ␣ = 先頭の空白 · ↵ = 改行 | ␣ = espacio inicial · ↵ = salto de línea | ␣ = 前导空格 · ↵ = 换行 |
| Shown when the model (and its tokenizer) has loaded. | モデル（とトークナイザー）の読み込みが終わると表示されます。 | Se muestra cuando el modelo (y su tokenizador) se han cargado. | 模型（及其分词器）加载后显示。 |
| Show the text the model reads | モデルが読むテキストを表示 | Mostrar el texto que lee el modelo | 显示模型读取的文本 |
| Start | 開始 | Empezar | 开始 |
| Type a question in the User box below first | 先に下の「ユーザー」欄に質問を入力してください | Primero escribe una pregunta en el cuadro Usuario de abajo | 请先在下方“用户”框中输入问题 |
| Type a prompt below first | 先に下にプロンプトを入力してください | Primero escribe un prompt abajo | 请先在下方输入提示词 |
| Step from the start | 最初からステップ実行 | Paso a paso desde el inicio | 从头单步执行 |
| Stops at the first op (embedding). Step through one op at a time. | 最初の演算（埋め込み）で止まります。演算を 1 つずつ進めます。 | Se detiene en la primera operación (embedding). Avanza una operación cada vez. | 停在第一个运算（嵌入）。每次执行一个运算。 |
| Run to breakpoint | ブレークポイントまで実行 | Ejecutar hasta un punto de interrupción | 运行到断点 |
| Generate all | すべて生成 | Generar todo | 全部生成 |
| Runs started here use them. | ここから始める実行にも適用されます。 | Las ejecuciones iniciadas aquí las usan. | 从这里开始的运行会使用这些设置。 |
| Edit in Experiment | 実験ページで編集 | Editar en Experimento | 在“实验”中编辑 |
| Switch all back on | すべてオンに戻す | Volver a activar todo | 全部重新打开 |
| Model | モデル | Modelo | 模型 |
| click to switch · the current run is discarded | クリックで切り替え · 今の実行は破棄されます | haz clic para cambiar · se descarta la ejecución actual | 点击切换 · 当前运行会被丢弃 |
| params | パラメータ | parámetros | 参数 |
| blocks | ブロック | bloques | 块 |
| heads | ヘッド | cabezas | 头 |
| vocab | 語彙 | vocabulario | 词表 |
| download | ダウンロード | descarga | 下载 |
| Retry | 再試行 | Reintentar | 重试 |
| Load local .safetensors… | 手元の .safetensors を読み込む… | Cargar .safetensors local… | 加载本地 .safetensors… |
| Verified | 確認済み | Verificado | 已验证 |
| Unregistered | 未登録 | No registrado | 未登记 |
| Blocked | 中止 | Bloqueado | 已阻止 |
| Use it anyway | このまま使う | Usarlo de todos modos | 仍然使用 |
| Cancel | やめる | Cancelar | 取消 |
| The unregistered file was not used, so nothing is loaded. | 未登録のファイルを使わなかったため、モデルは読み込まれていません。 | No se usó el archivo no registrado, así que no hay ningún modelo cargado. | 没有使用未登记的文件，因此未加载任何模型。 |
| Loading stopped: the file did not pass the safety checks | 読み込みを中止しました：安全チェックを通りませんでした | Carga detenida: el archivo no pasó las comprobaciones de seguridad | 已停止加载：文件未通过安全检查 |
| Expected | 期待 | Esperado | 应为 |
| Found | 実際 | Encontrado | 实际 |
| Delete and load again | 消して取り直す | Borrar y cargar de nuevo | 删除并重新获取 |
| Use it only if you trust the place you got it from. | 入手元を信頼できるときだけ使ってください。 | Úsalo solo si confías en el sitio de donde lo obtuviste. | 仅在信任文件来源时使用。 |
| Structure | 構造 | Estructura | 结构 |
| Numbers | 数値 | Números | 数值 |
| Clear browser cache | ブラウザキャッシュを消去 | Borrar la caché del navegador | 清除浏览器缓存 |
| Max output tokens | 最大出力トークン数 | Máx. de tokens de salida | 最大输出 token 数 |
| Temperature | 温度 (Temperature) | Temperatura | 温度 (temperature) |
| Top-k (0 = off) | Top-k（0 = オフ） | Top-k (0 = desactivado) | Top-k（0 = 关闭） |
| Top-p | Top-p | Top-p | Top-p |
| Seed | シード | Semilla | 随机种子 |
| Stops early at | 次のトークンで早めに止まります: | Se detiene antes en | 提前停止于 |
| ↺ Defaults | ↺ 既定値 | ↺ Por defecto | ↺ 默认值 |
| Set it to the maximum (1,015) | 最大値（1,015）にする | Poner el máximo (1,015) | 设为最大值（1,015） |
| Back to the default (20) | 既定値（20）に戻す | Volver al valor por defecto (20) | 恢复默认值（20） |
| Use the maximum | 最大にする | Usar el máximo | 设为最大值 |
| or | または | o | 或 |
| Keyboard | キーボード | Teclado | 键盘 |
| GPT-2 vs SmolLM2-Instruct | GPT-2 と SmolLM2-Instruct の違い | GPT-2 frente a SmolLM2-Instruct | GPT-2 与 SmolLM2-Instruct 对比 |
| see each part on Network | 各部分はネットワークページで確認できます | mira cada parte en Red | 每个部分可在“网络”页查看 |
| Sample questions | 質問の例 | Preguntas de ejemplo | 示例问题 |
| Sample prompts | プロンプトの例 | Prompts de ejemplo | 示例提示词 |
| the model answers | モデルが回答します | el modelo responde | 模型会回答 |
| the model continues the text | モデルが続きを書きます | el modelo continúa el texto | 模型会续写文本 |
| How one token is produced | 1 トークンができるまで | Cómo se produce un token | 一个 token 是如何产生的 |
| Embedding | 埋め込み (Embedding) | Embedding | 嵌入 |
| Attention | アテンション (Attention) | Atención | 注意力 |
| MLP | MLP | MLP | MLP |
| Logits → sampling | ロジット → サンプリング | Logits → muestreo | Logits → 采样 |
| Shown when the model has loaded. | モデルの読み込みが終わると表示されます。 | Se muestra cuando el modelo se ha cargado. | 模型加载后显示。 |

#### Context gauge

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| CONTEXT | コンテキスト | CONTEXTO | 上下文 |
| Reset | リセット | Vaciar | 清空 |
| Empty the context window: discard the current run (text, KV cache and steps). The prompt on Home is kept. | コンテキストウィンドウを空にする：今の実行（文章・KV キャッシュ・ステップ）を捨てます。ホームのプロンプトは残ります。 | Vaciar la ventana de contexto: descarta la ejecución actual (texto, caché KV y pasos). El prompt de Inicio se conserva. | 清空上下文窗口：丢弃当前运行（文本、KV 缓存和步骤）。首页的提示会保留。 |
| next run | 次の実行 | próxima ejecución | 下次运行 |
| Nearly full | もうすぐ満杯 | Casi lleno | 快满了 |
| Full | 満杯 | Lleno | 已满 |

#### Debug status bar and bottom status bar

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| The code that is running: version · git branch · commit · commit date | 実行中のコード: バージョン · git ブランチ · コミット · コミット日時 | El código en ejecución: versión · rama de git · commit · fecha del commit | 正在运行的代码：版本 · git 分支 · 提交 · 提交日期 |
| version unknown | バージョン不明 | versión desconocida | 版本未知 |
| No run yet. | まだ実行していません。 | Todavía no hay ejecución. | 还没有运行。 |
| Start one on Home | ホームで開始 | Empieza una en Inicio | 在首页开始一次运行 |
| Click to open the Debugger | クリックでデバッガーを開く | Haz clic para abrir el Depurador | 点击打开调试器 |
| Show the system message tokens | システムメッセージのトークンを表示 | Mostrar los tokens del mensaje de sistema | 显示系统消息的 token |
| Hide the system message tokens | システムメッセージのトークンを隠す | Ocultar los tokens del mensaje de sistema | 隐藏系统消息的 token |
| system ▾ | system ▾ | sistema ▾ | 系统 ▾ |
| Auto step: press Step into every second (A) | 自動ステップ: 1 秒ごとにステップインを押します (A) | Paso automático: pulsa Entrar cada segundo (A) | 自动单步：每秒按一次“单步进入” (A) |
| ⟳ Auto | ⟳ 自動 | ⟳ Auto | ⟳ 自动 |
| Pause (Esc) | 一時停止 (Esc) | Pausa (Esc) | 暂停 (Esc) |
| Continue to breakpoint (F8) | ブレークポイントまで続行 (F8) | Continuar hasta un punto de interrupción (F8) | 继续运行到断点 (F8) |
| Step into (→) | ステップイン (→) | Entrar (→) | 单步进入 (→) |
| Step over (↓) | ステップオーバー (↓) | Pasar por encima (↓) | 单步跳过 (↓) |
| Step out (↑) | ステップアウト (↑) | Salir (↑) | 单步跳出 (↑) |
| Back (←) | 戻る (←) | Atrás (←) | 后退 (←) |
| Next token (N) | 次のトークン (N) | Siguiente token (N) | 下一个 token (N) |
| Auto step is on: Step into is pressed every second. Any other step command, Esc or A stops it. | 自動ステップ中: 1 秒ごとにステップインを押しています。ほかのステップ操作、Esc、A のどれかで止まります。 | El paso automático está activado: se pulsa Entrar cada segundo. Cualquier otro comando de paso, Esc o A lo detiene. | 自动单步已开启：每秒按一次“单步进入”。按其他单步命令、Esc 或 A 即停止。 |
| Stop auto step (A or Esc) | 自動ステップを停止 (A または Esc) | Detener el paso automático (A o Esc) | 停止自动单步（A 或 Esc） |
| ■ Stop | ■ 停止 | ■ Detener | ■ 停止 |
| Open the Debugger at this op | この演算でデバッガーを開く | Abrir el Depurador en esta operación | 在调试器中打开这个运算 |
| Finished | 完了 | Terminado | 已完成 |
| Token | トークン | Token | Token |
| Block | ブロック | Bloque | 块 |
| op | 演算 | op. | 运算 |
| Ready | 準備完了 | Listo | 就绪 |
| · running… | · 実行中… | · en ejecución… | · 运行中… |

#### Debugger

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| No session yet | まだセッションがありません | Todavía no hay sesión | 还没有会话 |
| Enter a prompt on the Home page and press “Step from the start”. | ホームでプロンプトを入力し、「最初からステップ実行」を押してください。 | Escribe un prompt en la página Inicio y pulsa «Paso a paso desde el inicio». | 请在首页输入提示词，然后点击“从头单步执行”。 |
| Go to Home | ホームへ | Ir a Inicio | 前往首页 |
| ❚❚ Pause | ❚❚ 一時停止 | ❚❚ Pausa | ❚❚ 暂停 |
| ▶ Continue | ▶ 続行 | ▶ Continuar | ▶ 继续 |
| ⤵ Step into | ⤵ ステップイン | ⤵ Entrar | ⤵ 单步进入 |
| ⤼ Step over | ⤼ ステップオーバー | ⤼ Pasar por encima | ⤼ 单步跳过 |
| ⤴ Step out | ⤴ ステップアウト | ⤴ Salir | ⤴ 单步跳出 |
| ◀ Back | ◀ 戻る | ◀ Atrás | ◀ 后退 |
| ⏭ Next token | ⏭ 次のトークン | ⏭ Siguiente token | ⏭ 下一个 token |
| ⏩ Run to end | ⏩ 最後まで実行 | ⏩ Ejecutar hasta el final | ⏩ 运行到结束 |
| ■ Stop auto | ■ 自動を停止 | ■ Detener auto | ■ 停止自动 |
| Press Step into every second until you stop it, a breakpoint is hit, or the run ends | 止めるか、ブレークポイントに当たるか、実行が終わるまで、1 秒ごとにステップインを押します | Pulsa Entrar cada segundo hasta que lo detengas, se llegue a un punto de interrupción o termine la ejecución | 每秒按一次“单步进入”，直到你停止、遇到断点或运行结束 |
| ⟳ Auto step (1s) | ⟳ 自動ステップ (1 秒) | ⟳ Paso automático (1 s) | ⟳ 自动单步 (1 秒) |
| ⟲ New run | ⟲ 新しく実行 | ⟲ Nueva ejecución | ⟲ 新的运行 |
| Parts switched off for this run (Experiment page) | この実行でオフにしている部分（実験ページ） | Partes desactivadas en esta ejecución (página Experimento) | 本次运行中关闭的组件（实验页） |
| A direction is added to the residual stream in this run (Experiment page, Steering tab) | この実行では残差ストリームに方向ベクトルを足しています（Experiment ページの「方向を足す」タブ） | En esta ejecución se suma una dirección al flujo residual (página Experimento, pestaña de dirección) | 本次运行在残差流中加入了一个方向（实验页的“加入方向”标签） |
| Finished | 完了 | Terminado | 已完成 |
| Running… | 実行中… | En ejecución… | 运行中… |
| Block | ブロック | Bloque | 块 |
| Op | 演算 | Op. | 运算 |
| Press Step into to start. | ステップインを押すと始まります。 | Pulsa Entrar para empezar. | 点击“单步进入”开始。 |
| Text | テキスト | Texto | 文本 |
| off | オフ | desactivado | 关闭 |
| Toggle breakpoint | ブレークポイントの切り替え | Poner o quitar punto de interrupción | 切换断点 |
| The attention output of this block is switched off (0) | このブロックのアテンション出力はオフ (0) です | La salida de atención de este bloque está desactivada (0) | 这个块的注意力输出已关闭 (0) |
| The MLP of this block is switched off (0) | このブロックの MLP はオフ (0) です | El MLP de este bloque está desactivado (0) | 这个块的 MLP 已关闭 (0) |
| attention | アテンション | atención | 注意力 |
| Network (call stack) | ネットワーク（コールスタック） | Red (pila de llamadas) | 网络（调用栈） |
| ● = breakpoint | ● = ブレークポイント | ● = punto de interrupción | ● = 断点 |
| Break on op in every block | 全ブロックのこの演算で止める | Detener en la operación en todos los bloques | 在每个块的此运算处中断 |
| What happens here | ここで起きていること | Qué ocurre aquí | 这里发生了什么 |
| shape | 形状 | forma | 形状 |
| Most active neurons | 最も活性の高いニューロン | Neuronas más activas | 最活跃的神经元 |
| Largest dimensions | 値の大きい次元 | Dimensiones más grandes | 数值最大的维度 |
| · switched off: its pattern is computed, its output is replaced by 0 | · オフ: パターンは計算されますが、出力は 0 に置き換わります | · desactivada: su patrón se calcula y su salida se sustituye por 0 | · 已关闭：模式照常计算，输出被替换为 0 |
| All heads | 全ヘッド | Todas las cabezas | 所有头 |
| Q (rotated) | Q（回転後） | Q (rotada) | Q（旋转后） |
| K (rotated) | K（回転後） | K (rotada) | K（旋转后） |
| Temperature 0: greedy, the top token is taken | 温度 0: 貪欲法。いちばん上のトークンを選びます | Temperatura 0: voraz (greedy), se toma el token con más probabilidad | 温度 0：贪心，直接取最高的 token |
| random draw r = | 乱数 r = | número aleatorio r = | 随机数 r = |
| token | トークン | token | token |
| probability after sampling settings | サンプリング設定を適用した後の確率 | probabilidad tras los ajustes de muestreo | 应用采样设置后的概率 |
| cum. | 累積 | acum. | 累计 |
| Chosen: | 選ばれたトークン: | Elegido: | 选中： |
| It is the first token whose cumulative probability passes r. | 累積確率が初めて r を超えたトークンです。 | Es el primer token cuya probabilidad acumulada supera r. | 它是累计概率第一个超过 r 的 token。 |
| Watch | ウォッチ | Inspección | 监视 |
| selected | 選択中 | seleccionado | 已选 |
| weights used | 使っている重み | pesos usados | 使用的权重 |
| ◀ prev | ◀ 前 | ◀ anterior | ◀ 上一页 |
| next ▶ | 次 ▶ | siguiente ▶ | 下一页 ▶ |
| Previous 64 values | 前の 64 個の値 | 64 valores anteriores | 前 64 个值 |
| Next 64 values | 次の 64 個の値 | 64 valores siguientes | 后 64 个值 |
| next | 次 | siguiente | 下一个 |
| Answer so far | ここまでの回答 | Respuesta hasta ahora | 目前的回答 |
| blue embedding · red attention · yellow MLP · green output · click to jump | 青 埋め込み · 赤 アテンション · 黄 MLP · 緑 出力 · クリックで移動 | azul embedding · rojo atención · amarillo MLP · verde salida · haz clic para saltar | 蓝 嵌入 · 红 注意力 · 黄 MLP · 绿 输出 · 点击跳转 |
| Next-token candidates | 次のトークンの候補 | Candidatos al siguiente token | 下一个 token 的候选 |
| T=1 · parts off / unmodified | T=1 · オフあり / 元のモデル | T=1 · partes desactivadas / sin modificar | T=1 · 关闭组件 / 原始 |
| T=1 · steered / strength 0 | T=1 · ステアリングあり / 強さ 0 | T=1 · con dirección / intensidad 0 | T=1 · 加引导 / 强度 0 |
| Probability without steering (strength 0), same text so far | ステアリングなし（強さ 0）での確率。ここまでのテキストは同じ | Probabilidad sin dirección (intensidad 0), con el mismo texto hasta aquí | 不加引导（强度 0）时的概率，到这里为止文本相同 |
| The text now differs from the strength 0 text, so the two are no longer compared here. | テキストが強さ 0 のテキストと分かれたので、ここからは比べていません。 | El texto ya difiere del texto de intensidad 0, así que aquí ya no se comparan. | 文本已与强度 0 的文本不同，因此这里不再比较。 |
| Probability in the unmodified model, same text so far | 元のモデルでの確率（ここまでのテキストは同じ） | Probabilidad en el modelo sin modificar, con el mismo texto previo | 原始模型在相同上文下的概率 |
| largest values | 大きい値 | valores más grandes | 最大的值 |
| token id: value | トークン ID: 値 | id del token: valor | token id：值 |

#### Where you are (mini network diagram)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Where you are | 現在地 | Dónde estás | 当前位置 |
| Block | ブロック | Bloque | 块 |
| Network ↗ | ネットワーク ↗ | Red ↗ | 网络 ↗ |
| (click to go there) | （クリックで移動） | (haz clic para ir) | （点击前往） |
| before block 0 · embedding | ブロック 0 の前 · 埋め込み | antes del bloque 0 · embedding | 第 0 块之前 · 嵌入 |
| Filled = current op · click a box to jump | 塗りつぶし = 今の演算 · クリックで移動 | Relleno = op. actual · clic en una caja para ir | 实心 = 当前运算 · 点击方框跳转 |

#### Network

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Show the block the debugger is in | デバッガーがいるブロックを表示 | Mostrar el bloque en el que está el depurador | 显示调试器所在的块 |
| Follow debugger | デバッガーに追従 | Seguir al depurador | 跟随调试器 |
| Whole model | モデル全体 | Modelo completo | 整个模型 |
| parameters | パラメータ数 | parámetros | 参数 |
| Token sequence | トークン列 | Secuencia de tokens | Token 序列 |
| token embedding | トークン埋め込み | embedding de tokens | token 嵌入 |
| position embedding | 位置埋め込み | embedding de posición | 位置嵌入 |
| no position embedding | 位置埋め込みなし | sin embedding de posición | 没有位置嵌入 |
| RoPE in attention | アテンション内の RoPE | RoPE en la atención | 在注意力中使用 RoPE |
| per block | ブロックあたり | por bloque | 每块 |
| Attention | アテンション | Atención | 注意力 |
| Block | ブロック | Bloque | 块 |
| attention switched off | アテンションはオフ | atención desactivada | 注意力已关闭 |
| MLP switched off | MLP はオフ | MLP desactivado | MLP 已关闭 |
| final RMSNorm | 最後の RMSNorm | RMSNorm final | 最终 RMSNorm |
| final LayerNorm | 最後の LayerNorm | LayerNorm final | 最终 LayerNorm |
| 0 (shared) | 0（共有） | 0 (compartido) | 0（共享） |
| Sampling | サンプリング | Muestreo | 采样 |
| the attention output | アテンション出力 | la salida de atención | 注意力输出 |
| the MLP | MLP | el MLP | MLP |
| residual stream x | 残差ストリーム x | flujo residual x | 残差流 x |
| γ, β  768 each | γ, β  各 768 | γ, β  768 cada uno | γ、β 各 768 |
| Q K V projection | Q K V 射影 | Proyección Q K V | Q K V 投影 |
| 12 heads × 64 | 12 ヘッド × 64 | 12 cabezas × 64 | 12 个头 × 64 |
| Scores | スコア | Puntajes | 分数 |
| → probs (sum 1) | → 確率 (合計 1) | → probab. (suma 1) | → 概率 (和为 1) |
| weighted V | V の重み付き和 | suma pond. de V | V 的加权和 |
| Attention × Value | Attention × Value | Atención × Valor | 注意力 × 值 (V) |
| Output projection | 出力射影 | Proyección de salida | 输出投影 |
| 3072 neurons | 3072 ニューロン | 3072 neuronas | 3072 个神经元 |
| rotate Q and K | Q と K を回転 | rotar Q y K | 旋转 Q 和 K |
| Attention mixes tokens; the MLP works on each token separately. | アテンションはトークンを混ぜ、MLP は各トークンを個別に処理します。 | La atención mezcla tokens; el MLP trabaja con cada token por separado. | 注意力在 token 之间混合信息；MLP 对每个 token 单独处理。 |

#### Weights

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Whole matrix | 行列全体 | Matriz completa | 整个矩阵 |
| Zoom 48 × 48 | 48 × 48 に拡大 | Zoom 48 × 48 | 放大 48 × 48 |
| Show the weight used by the op the debugger is stopped at | デバッガーが止まっている演算で使う重みを表示 | Mostrar el peso que usa la operación en la que está detenido el depurador | 显示调试器停住的运算所用的权重 |
| Follow debugger | デバッガーに追従 | Seguir al depurador | 跟随调试器 |
| Selected | 選択中 | Seleccionado | 已选 |
| Current op | 今の演算 | Operación actual | 当前运算 |
| uses: | が使う重み: | usa: | 使用： |
| no weights (this op only does arithmetic on the values) | 重みなし（この演算は値どうしの計算だけ） | sin pesos (esta operación solo hace aritmética con los valores) | 没有权重（这个运算只对值做算术） |
| ; showing the last weight used, | 。最後に使った重みを表示中: | ; se muestra el último peso usado, | ；显示上一次使用的权重 |
| Parameters | パラメータ | Parámetros | 参数 |
| Squeezed: each pixel shows the largest \|value\| it covers | 縮小表示: 各ピクセルはその範囲で最大の \|値\| を表示 | Comprimido: cada píxel muestra el mayor \|valor\| que cubre | 已压缩：每个像素显示其覆盖范围内最大的 \|值\| |
| Heatmap | ヒートマップ | Mapa de calor | 热力图 |
| Click to select a value. In the zoom view each cell is one parameter. | クリックで値を選択。拡大表示では 1 セルが 1 パラメータです。 | Haz clic para seleccionar un valor. En la vista de zoom cada celda es un parámetro. | 点击选择一个值。在放大视图中，每个格子是一个参数。 |
| Distribution | 分布 | Distribución | 分布 |
| Values around the selection | 選択位置のまわりの値 | Valores alrededor de la selección | 所选位置周围的值 |
| What this matrix does | この行列の役割 | Qué hace esta matriz | 这个矩阵的作用 |

#### Analysis

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| No session yet | まだセッションがありません | Todavía no hay sesión | 还没有会话 |
| Start a run from Home first. | 先にホームで実行を始めてください。 | Primero empieza una ejecución desde Inicio. | 请先在首页开始一次运行。 |
| Logit lens | ロジットレンズ | Logit lens | Logit lens |
| All attention heads | 全アテンションヘッド | Todas las cabezas de atención | 所有注意力头 |
| MLP neurons | MLP ニューロン | Neuronas del MLP | MLP 神经元 |
| Run at least one full pass (to the Final LayerNorm) first. | 先に 1 回以上、最後の LayerNorm まで通しで実行してください。 | Primero ejecuta al menos una pasada completa (hasta la LayerNorm final). | 请先至少完整运行一遍（到最终 LayerNorm）。 |
| Logit lens: the top next-token guess at every layer | ロジットレンズ: 各層での「次のトークン」の第 1 候補 | Logit lens: la mejor apuesta para el siguiente token en cada capa | Logit lens：每一层对下一个 token 的最佳猜测 |
| green = more confident | 緑 = 自信が高い | más verde = más seguro | 越绿 = 越有把握 |
| · computing the new column… | · 新しい列を計算中… | · calculando la nueva columna… | · 正在计算新的一列… |
| var(--G) | var(--G) | var(--G) | var(--G) |
| block \\ token | ブロック \\ トークン | bloque \\ token | 块 \\ token |
| new | 新規 | nuevo | 新 |
| cached | キャッシュ | en caché | 缓存 |
| embedding | 埋め込み | embedding | 嵌入 |
| Columns | 列数 | Columnas | 列数 |
| Top 5 for the hovered cell | マウスを置いたセルの上位 5 件 | Top 5 de la celda bajo el cursor | 鼠标所在单元格的前 5 名 |
| Hover a cell. | セルにマウスを置いてください。 | Pasa el cursor por una celda. | 把鼠标移到单元格上。 |
| Follow debugger | デバッガーに追従 | Seguir al depurador | 跟随调试器 |
| This block has not run yet. | このブロックはまだ実行されていません。 | Este bloque aún no se ha ejecutado. | 这个块还没有运行。 |
| Token position | トークンの位置 | Posición del token | Token 位置 |

#### Experiment (common, switch off or scale)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| off (×0) | オフ（×0） | desactivada (×0) | 关闭（×0） |
| Kind of experiment | 実験の種類 | Tipo de experimento | 实验类型 |
| S-inhibition heads 7.3, 7.9, 8.6, 8.10 | S 抑制ヘッド 7.3, 7.9, 8.6, 8.10 | cabezas S-inhibition 7.3, 7.9, 8.6, 8.10 | S 抑制头 (S-inhibition) 7.3、7.9、8.6、8.10 |
| ■ Cancel | ■ 中止 | ■ Cancelar | ■ 取消 |
| Run the unmodified model and the model with parts switched off on the same prompt, and compare | 同じプロンプトで元のモデルと一部をオフにしたモデルを実行して比べます | Ejecutar con el mismo prompt el modelo sin modificar y el modelo con partes desactivadas, y compararlos | 用同一个提示词分别运行原始模型和关闭部分组件的模型，并进行比较 |
| ▶ Compare | ▶ 比較 | ▶ Comparar | ▶ 比较 |
| Temperature 0: both models always take their most likely token | 温度 0: どちらのモデルも常にいちばん確率の高いトークンを選びます | Temperatura 0: ambos modelos toman siempre su token más probable | 温度 0：两个模型都总是选择最可能的 token |
| Temperature 0 | 温度 0 | Temperatura 0 | 温度 0 |
| Max output tokens | 最大出力トークン数 | Máx. de tokens de salida | 最大输出 token 数 |
| Step through the run with these parts switched off; the candidates show the unmodified model next to it | この部分をオフにした実行をステップ実行します。候補の横に元のモデルの確率も出ます | Avanza paso a paso con estas partes desactivadas; los candidatos muestran al lado el modelo sin modificar | 在关闭这些组件的情况下单步执行；候选列表会同时显示原始模型的结果 |
| Wait until the run has finished | 実行が終わるまでお待ちください | Espera a que termine la ejecución | 请等待运行结束 |
| Type a prompt first | 先にプロンプトを入力してください | Escribe primero un prompt | 请先输入提示词 |
| Progress | 進み具合 | Progreso | 进度 |
| Open in Debugger | デバッガーで開く | Abrir en el Depurador | 在调试器中打开 |
| Switch all back on | すべてオンに戻す | Volver a activar todo | 全部重新打开 |
| Nothing switched off or scaled | オフや倍率を変えている部分はありません | No hay nada desactivado ni escalado | 没有关闭或缩放任何组件 |
| A click applies | クリックで掛ける倍率 | Un clic aplica | 点击时乘以 |
| ×0 (off) | ×0（オフ） | ×0 (desactivar) | ×0（关闭） |
| Factor | 数値 | Factor | 数值 |
| Parts to switch off or scale | オフにする・倍率を変える部分 | Partes que desactivar o escalar | 要关闭或缩放的组件 |
| weaker (0 to 1) | 弱める（0〜1） | más débil (0 a 1) | 减弱（0 到 1） |
| stronger (over 1) | 強める（1 より大） | más fuerte (más de 1) | 增强（大于 1） |
| turned around (below 0) | 逆向き（0 未満） | invertida (menos de 0) | 反向（小于 0） |
| Prompt | プロンプト | Prompt | 提示词 |
| Prompt format | プロンプトの形式 | Formato del prompt | 提示词格式 |
| Chat template | チャットテンプレート | Plantilla de chat | 对话模板 |
| Raw text | 生のテキスト | Texto sin plantilla | 纯文本 |
| A question in English | 英語の質問 | Una pregunta en inglés | 用英文写的问题 |
| The start of a text in English | 英語の文の書き出し | El comienzo de un texto en inglés | 用英文写的文本开头 |
| Example | 例 | Ejemplo | 示例 |
| indirect object: who gets the drink? | 間接目的語: 飲み物をもらうのは誰？ | objeto indirecto: ¿quién recibe la bebida? | 间接宾语：饮料给了谁？ |
| temperature 0 (greedy) | 温度 0（貪欲法） | temperatura 0 (voraz) | 温度 0（贪心） |
| Results | 結果 | Resultados | 结果 |
| Heads and MLPs to switch off | オフにするヘッドと MLP | Cabezas y MLP que desactivar | 要关闭的头和 MLP |
| The parts, prompt or settings changed since this comparison. Press ▶ Compare to update it. | この比較の後で、オフにする部分・プロンプト・設定のどれかが変わりました。▶ 比較 を押すと更新します。 | Las partes, el prompt o los ajustes han cambiado desde esta comparación. Pulsa ▶ Comparar para actualizarla. | 自这次比较以来，组件、提示词或设置已更改。点击 ▶ 比较 进行更新。 |
| Generated text | 生成されたテキスト | Texto generado | 生成的文本 |
| the two texts are the same | 2 つのテキストは同じです | los dos textos son iguales | 两段文本相同 |
| Unmodified | 元のモデル | Sin modificar | 原始 |
| Parts off | 一部オフ | Partes desactivadas | 关闭组件 |
| Changed | 変更あり | Cambiado | 已修改 |
| unmodified | 元のモデル | sin modificar | 原始 |
| parts off · click a position | 一部オフ · 位置をクリック | partes desactivadas · haz clic en una posición | 关闭组件 · 点击某个位置 |
| changed · click a position | 変更あり · 位置をクリック | cambiado · haz clic en una posición | 已修改 · 点击某个位置 |
| temperature 1 | 温度 1 | temperatura 1 | 温度 1 |
| rank | 順位 | puesto | 排名 |
| parts off | 一部オフ | desactivadas | 关闭组件 |
| changed | 変更あり | cambiado | 已修改 |

#### Experiment (steering)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| ▶ Generate at each strength | ▶ 強さを変えて生成 | ▶ Generar con cada intensidad | ▶ 以各强度生成 |
| Build the direction A − B, then generate from the prompt once per strength, with the same settings and seed | 方向 A − B を作り、強さごとにプロンプトから 1 回ずつ生成します（設定とシードは同じ） | Construye la dirección A − B y genera a partir del prompt una vez por intensidad, con los mismos ajustes y semilla | 构建方向 A − B，然后以每个强度从提示词各生成一次（设置和种子相同） |
| Press ▶ Generate at each strength first | 先に ▶ 強さを変えて生成 を押してください | Pulsa primero ▶ Generar con cada intensidad | 请先按 ▶ 以各强度生成 |
| Direction A (added) | 方向 A（足す側） | Dirección A (se suma) | 方向 A（加上） |
| Direction B (subtracted) | 方向 B（引く側） | Dirección B (se resta) | 方向 B（减去） |
| empty = as many spaces as A has tokens | 空 = A と同じ数の空白 | vacío = tantos espacios como tokens tiene A | 留空 = 与 A 的 token 数相同的空格 |
| Block it enters | 足すブロック | Bloque en el que entra | 加入的块 |
| Strength | 強さ | Intensidad | 强度 |
| 5 strengths | 5 段階 | 5 intensidades | 5 个强度 |
| 1 strength | 1 つだけ | 1 intensidad | 1 个强度 |
| Generate at −max, −max/2, 0, +max/2 and +max | −最大、−最大/2、0、+最大/2、+最大 で生成します | Genera con −máx, −máx/2, 0, +máx/2 y +máx | 以 −最大、−最大/2、0、+最大/2 和 +最大 生成 |
| Generate at 0 and at the strength set here | 0 と、ここで決めた強さで生成します | Genera con 0 y con la intensidad elegida aquí | 以 0 和这里设定的强度生成 |
| Picture of the vector | ベクトルの図 | Dibujo del vector | 向量示意图 |
| 2D · click a point | 2D · 点をクリック | 2D · haz clic en un punto | 2D · 点击一个点 |
| prompt | プロンプト | prompt | 提示词 |
| The vector A − B | ベクトル A − B | El vector A − B | 向量 A − B |
| length of the vector | ベクトルの大きさ | longitud del vector | 向量的长度 |
| residual stream at this block (average) | このブロックの残差ストリーム（平均） | flujo residual en este bloque (media) | 此块的残差流（平均） |
| Raises | 押し上げる語 | Sube | 提高 |
| Lowers | 押し下げる語 | Baja | 降低 |
| The vector multiplied straight by the output matrix (no final norm): a hint of what the direction means. | ベクトルに出力行列をそのまま掛けたもの（最後の正規化なし）。どんな意味の方向かの手がかりです。 | El vector multiplicado directamente por la matriz de salida (sin la normalización final): una pista de lo que significa la dirección. | 把向量直接乘以输出矩阵（不经过最后的归一化）：可作为这个方向含义的线索。 |
| Shown after ▶ Generate at each strength. | ▶ 強さを変えて生成 の後に表示します。 | Se muestra después de ▶ Generar con cada intensidad. | 按 ▶ 以各强度生成 后显示。 |
| Input prompt | 入力プロンプト | Prompt de entrada | 输入提示词 |
| Examples | 例 | Ejemplos | 示例 |
| “ weddings” − spaces, block 4 | “ weddings” − 空白、ブロック 4 | “ weddings” − espacios, bloque 4 | “ weddings” − 空格，第 4 块 |
| The examples were chosen on GPT-2 small; on this model other blocks and strengths may work better. | 例は GPT-2 small で選んだものです。このモデルでは別のブロックや強さのほうが効くことがあります。 | Los ejemplos se eligieron con GPT-2 small; en este modelo pueden funcionar mejor otros bloques e intensidades. | 这些示例是在 GPT-2 small 上选出的；在这个模型上，其他块和强度可能效果更好。 |
| How it works | しくみ | Cómo funciona | 原理 |
| Text at each strength | 強さごとの生成テキスト | Texto con cada intensidad | 各强度下的文本 |
| same seed · the only difference is the steering · click a row | 同じシード · 違いはステアリングだけ · 行をクリック | misma semilla · la única diferencia es la dirección · haz clic en una fila | 相同种子 · 唯一的差别是引导 · 点击某一行 |
| unmodified | 元のモデル | sin modificar | 原始 |
| the steered model reads the strength 0 text | ステアリングありのモデルに強さ 0 のテキストを読ませています | el modelo con dirección lee el texto de intensidad 0 | 加引导的模型读取强度 0 的文本 |
| Pick a row other than 0 to compare it with the unmodified model. | 0 以外の行を選ぶと、元のモデルと比べられます。 | Elige una fila distinta de 0 para compararla con el modelo sin modificar. | 选择 0 以外的一行，与原始模型比较。 |
| strength 0 | 強さ 0 | intensidad 0 | 强度 0 |
| steered · click a position | ステアリングあり · 位置をクリック | con dirección · haz clic en una posición | 加引导 · 点击某个位置 |
| steered | ステアリングあり | con dirección | 加引导 |
| Type direction A first. | 先に方向 A を入れてください。 | Escribe primero la dirección A. | 请先输入方向 A。 |
| Direction A and B are short on purpose: a word or a few words. | 方向 A と B は短くするのがこつです。1 語か数語で十分です。 | Las direcciones A y B son cortas a propósito: una palabra o unas pocas. | 方向 A 和 B 故意要短：一个词或几个词即可。 |

#### Experiment (export)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Save CSV | CSVで保存 | Guardar CSV | 保存 CSV |
| Copy table | 表としてコピー | Copiar tabla | 复制表格 |
| Copied | コピーしました | Copiado | 已复制 |
| Save log (n) | 実験記録を保存（n 件） | Guardar registro (n) | 保存实验记录（n 条） |
| Clear log | 記録を消す | Borrar registro | 清空记录 |
| Click again to clear | もう一度押すと消します | Pulsa otra vez para borrar | 再点一次即清空 |
| [1] Input | [1] 入力 | [1] Entrada | [1] 输入 |
| [2] What was changed | [2] いじったところ | [2] Lo que se cambió | [2] 改动之处 |
| [3] Output | [3] 出力 | [3] Salida | [3] 输出 |
| [4] Inside the model | [4] モデルの中の動き | [4] Dentro del modelo | [4] 模型内部 |
| Nothing changed (measurement only) | いじっていない（測るだけ） | Sin cambios (solo medición) | 未改动（仅测量） |


#### Experiment (head knockout, attention sink)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Switch parts off | 部品を止める | Apagar partes | 关闭组件 |
| Directions | 方向 | Direcciones | 方向 |
| Read the inside | 中を読む | Leer el interior | 读取内部 |
| Input | 入力 | Entrada | 输入 |
| Output | 出力 | Salida | 输出 |
| Group | グループ | Grupo | 分组 |
| Knock out each head | ヘッドを切る | Apagar cada cabeza | 逐个关闭头 |
| ▶ Knock out every part | ▶ 全部を 1 つずつ止める | ▶ Apagar cada parte | ▶ 逐个关闭所有组件 |
| How a part is switched off | 止め方 | Cómo se apaga una parte | 关闭方式 |
| Set to 0 | 0 にする | Poner a 0 | 设为 0 |
| Set to its mean | 平均にする | Poner su media | 设为均值 |
| Parts that matter most | 効いている順 | Partes que más importan | 影响最大的组件 |
| Part | 部品 | Parte | 组件 |
| change | 変化 | cambio | 变化 |
| direct | 直接 | directa | 直接 |
| total | 全体 | total | 总体 |
| Compare with logit attribution | 寄与の分解と並べる | Comparar con la atribución de logits | 与贡献分解对比 |
| Switch this part off and compare texts → | この部品を止めて生成文を比べる → | Apagar esta parte y comparar textos → | 关闭此组件并比较文本 → |
| Attention sink | 注意の吸い込み | Sumidero de atención | 注意力汇聚 |
| ▶ Measure the sink | ▶ 吸い込みを測る | ▶ Medir el sumidero | ▶ 测量汇聚 |
| Attention on the first token | 最初のトークンへの注意 | Atención al primer token | 对第一个 token 的注意力 |
| As it is | そのまま | Tal cual | 原样 |
| <\|endoftext\|> in front | 先頭に <\|endoftext\|> | <\|endoftext\|> delante | 前面加 <\|endoftext\|> |
| First token hidden | 先頭を見えなくする | Primer token oculto | 隐藏第一个 token |
| Length of the first token’s vector | 最初のトークンの内部ベクトルの長さ | Longitud del vector del primer token | 第一个 token 的向量长度 |

#### Settings

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Copy | コピー | Copiar | 复制 |
| Copied | コピーしました | Copiado | 已复制 |
| Where model files come from | モデルファイルの読み込み元 | De dónde vienen los archivos del modelo | 模型文件从哪里来 |
| checked in this order each time a model loads | モデルを読み込むたびにこの順で確認します | se comprueban en este orden cada vez que se carga un modelo | 每次加载模型时按此顺序检查 |
| Checking for the dev server… | 開発サーバーを確認中… | Comprobando el servidor de desarrollo… | 正在检查开发服务器… |
| Browser storage used by this site: | このサイトが使っているブラウザのストレージ: | Almacenamiento del navegador usado por este sitio: | 本网站使用的浏览器存储： |
| Clear whole browser cache | ブラウザキャッシュをすべて消去 | Borrar toda la caché del navegador | 清除整个浏览器缓存 |
| Re-check | 再確認 | Volver a comprobar | 重新检查 |
| version | 版 | versión | 版本 |
| Same fingerprint as the published file | 公式ファイルと指紋が一致 | Misma huella que el archivo publicado | 指纹与官方文件一致 |
| no extra or missing data | 余分なデータや不足なし | sin datos de más ni de menos | 没有多余或缺失的数据 |
| no NaN or infinity | NaN や無限大なし | sin NaN ni infinitos | 没有 NaN 或无穷大 |
| numbers not checked again (published file) | 数値の再検査は省略（公式ファイルのため） | números no comprobados de nuevo (archivo publicado) | 未重复检查数值（官方文件） |
| in use | 使用中 | en uso | 使用中 |
| Remove from browser cache | ブラウザキャッシュから削除 | Quitar de la caché del navegador | 从浏览器缓存中删除 |
| used | 使用 | usado | 已使用 |
| checking… | 確認中… | comprobando… | 检查中… |
| not read in this tab | このタブではまだ読み込んでいません | no leído en esta pestaña | 本标签页中未读取 |
| File chosen on Home | ホームで選んだファイル | Archivo elegido en Inicio | 在首页选择的文件 |
| name | 名前 | nombre | 名称 |
| Browsers give a page only the name of a chosen file, never its folder. | ブラウザがページに渡すのは選んだファイルの名前だけで、フォルダは分かりません。 | Los navegadores solo dan a la página el nombre del archivo elegido, nunca su carpeta. | 浏览器只会把所选文件的名称告诉网页，不会告诉它所在的文件夹。 |
| Local file | ローカルファイル | Archivo local | 本地文件 |
| found | あり | encontrado | 找到 |
| not found | なし | no encontrado | 未找到 |
| Browser cache | ブラウザキャッシュ | Caché del navegador | 浏览器缓存 |
| cached | キャッシュ済み | en caché | 已缓存 |
| not cached | 未キャッシュ | no está en caché | 未缓存 |
| Hugging Face | Hugging Face | Hugging Face | Hugging Face |
| downloaded only when 1 and 2 are missing | 1 と 2 がないときだけダウンロード | solo se descarga si faltan 1 y 2 | 只有 1 和 2 都没有时才下载 |
| path | パス | ruta | 路径 |
| key | キー | clave | 键 |

#### Logs

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Copied | コピーしました | Copiado | 已复制 |
| Copy failed | コピーできませんでした | No se pudo copiar | 复制失败 |
| Record level | 記録レベル | Nivel de registro | 记录级别 |
| Show | 表示 | Mostrar | 显示 |
| Filter text | テキストで絞り込み | Filtrar texto | 筛选文本 |
| Copy all | すべてコピー | Copiar todo | 全部复制 |
| Download all (.log) | すべて保存（.log） | Descargar todo (.log) | 全部下载（.log） |
| Copy the N shown | 表示中の N 件をコピー | Copiar las N mostradas | 复制显示的 N 条 |
| Download the N shown (.log) | 表示中の N 件を保存（.log） | Descargar las N mostradas (.log) | 下载显示的 N 条（.log） |
| Clear view | 表示をクリア | Limpiar la vista | 清空视图 |
| No entries. | エントリがありません。 | No hay entradas. | 没有条目。 |

#### 2D and 3D

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| No session yet | まだセッションがありません | Todavía no hay sesión | 还没有会话 |
| FOLLOW THE DEBUGGER | デバッガーに追従 | SEGUIR AL DEPURADOR | 跟随调试器 |
| Sync with current step | 今のステップに合わせる | Sincronizar con el paso actual | 同步到当前步骤 |
| BLOCK (LAYER) | ブロック（層） | BLOQUE (CAPA) | 块（层） |
| HEAD | ヘッド | CABEZA | 头 |
| Mean of the heads that are switched on | オンになっているヘッドの平均 | Media de las cabezas activadas | 已打开的头的平均值 |
| Avg | 平均 | Media | 平均 |
| Switched off on the Experiment page | 実験ページでオフにしています | Desactivada en la página Experimento | 已在实验页关闭 |
| ROWS | 行 | FILAS | 行 |
| Heads (this block) | ヘッド（このブロック） | Cabezas (este bloque) | 头（本块） |
| Blocks (this head) | ブロック（このヘッド） | Bloques (esta cabeza) | 块（本头） |
| COLOR SCALE | 色のスケール | ESCALA DE COLOR | 颜色刻度 |
| Per row | 行ごと | Por fila | 按行 |
| Shared | 共通 | Común | 共用 |
| Log | 対数 | Log | 对数 |
| SHOW | 表示 | MOSTRAR | 显示 |
| Average lane | 平均のレーン | Carril de la media | 平均通道 |
| KV rail (K and V tiles) | KV レール（K と V のタイル） | Raíl KV (piezas K y V) | KV 轨道（K 和 V 方块） |
| Values flowing into the output | 出力に流れ込むバリュー | Valores que fluyen a la salida | 流入输出的值 |
| Hide links below 1% | 1% 未満のリンクを隠す | Ocultar enlaces por debajo del 1 % | 隐藏低于 1% 的连线 |
| Arcs to every key | すべてのキーへの弧 | Arcos a todas las claves | 到每个键的弧线 |
| Value share (green) | バリューの寄与（緑） | Parte del valor (verde) | 值的占比（绿色） |
| Label top 8 | 上位 8 件にラベル | Etiquetar los 8 primeros | 标注前 8 名 |
| Hide position 0 (sink) | 位置 0（シンク）を隠す | Ocultar la posición 0 (sumidero) | 隐藏位置 0（汇聚点） |
| Top-3 markers | 上位 3 件の印 | Marcas de los 3 primeros | 前 3 名标记 |
| Rank numbers (top 5) | 順位の番号（上位 5 件） | Números de puesto (top 5) | 排名数字（前 5） |
| Show ␣ spaces | ␣ で空白を表示 | Mostrar ␣ espacios | 显示 ␣ 空格 |
| Weight as % | 重みを % で表示 | Peso en % | 权重显示为 % |
| Animate on each step | ステップごとにアニメーション | Animar en cada paso | 每一步都播放动画 |
| Each column is one cached token, oldest on the left. Hover a column for its weight · click to inspect | 各列が 1 つのキャッシュ済みトークンで、左ほど古いトークンです。列にマウスを置くと重み · クリックで詳細 | Cada columna es un token en caché, el más antiguo a la izquierda. Pasa el cursor por una columna para ver su peso · haz clic para inspeccionar | 每一列是一个缓存的 token，最旧的在左边。鼠标悬停可查看权重 · 点击查看详情 |
| Brighter = more attention. Hover a word for its weight · click to inspect | 明るいほど強く注目しています。単語にマウスを置くと重み · クリックで詳細 | Más brillante = más atención. Pasa el cursor por una palabra para ver su peso · haz clic para inspeccionar | 越亮 = 注意力越多。悬停在词上查看权重 · 点击查看详情 |
| Mean of the heads | ヘッドの平均 | Media de las cabezas | 各头的平均 |
| mean of the heads | ヘッドの平均 | media de las cabezas | 各头的平均 |
| Thicker, yellower arcs = higher weight. | 太く黄色い弧ほど重みが大きい。 | Arcos más gruesos y amarillos = más peso. | 弧线越粗、越黄 = 权重越高。 |
| Click a cell to inspect it and select that row. | セルをクリックすると詳細を表示し、その行を選びます。 | Haz clic en una celda para inspeccionarla y seleccionar esa fila. | 点击单元格查看详情并选中那一行。 |
| The brighter the word, the more of its value flows into the output. | 明るい単語ほど、そのバリューが出力に多く流れ込みます。 | Cuanto más brillante la palabra, más de su valor fluye a la salida. | 词越亮，它的值流入输出的就越多。 |
| Nothing is cached before the prompt’s first pass. | プロンプトの最初のパスより前は、まだ何もキャッシュされていません。 | No hay nada en caché antes de la primera pasada del prompt. | 提示词第一遍运行之前，缓存中什么都没有。 |
| AVG | 平均 | MEDIA | 平均 |
| Pick a head to see the value share (the mean of the heads has none). | ヘッドを選ぶとバリューの寄与を表示します（ヘッドの平均にはありません）。 | Elige una cabeza para ver la parte del valor (la media de las cabezas no la tiene). | 选择一个头以查看值的占比（各头的平均没有这个）。 |
| weight | 重み | peso | 权重 |
| low | 低 | bajo | 低 |
| high | 高 | alto | 高 |
| · ● top 3 of each row | · ● 各行の上位 3 件 | · ● 3 primeros de cada fila | · ● 每行前 3 名 |
| Close | 閉じる | Cerrar | 关闭 |
| Pick a head to see its output vector (the mean of the heads has none). | ヘッドを選ぶと出力ベクトルを表示します（ヘッドの平均にはありません）。 | Elige una cabeza para ver su vector de salida (la media de las cabezas no lo tiene). | 选择一个头以查看它的输出向量（各头的平均没有这个）。 |
| Drag | ドラッグ | Arrastrar | 拖动 |
| Left-drag slides the whole view (to reach the lower turns) | 左ドラッグで表示全体をずらします（下の段を見るとき） | Arrastrar con el botón izquierdo desplaza toda la vista (para llegar a las vueltas inferiores) | 左键拖动平移整个视图（以便看到下面的几圈） |
| Left-drag turns the view around its centre | 左ドラッグで中心のまわりに回します | Arrastrar con el botón izquierdo gira la vista alrededor de su centro | 左键拖动绕中心旋转视图 |
| Move | 移動 | Mover | 平移 |
| Rotate | 回転 | Girar | 旋转 |
| Front | 正面 | Frente | 正面 |
| Side | 横 | Lado | 侧面 |
| Top | 上 | Arriba | 顶部 |
| compare Q with every K | Q をすべての K と比べる | comparar Q con cada K | 把 Q 与每个 K 比较 |
| softmax → weights | softmax → 重み | softmax → pesos | softmax → 权重 |
| mix the V into the output | V を混ぜて出力に | mezclar las V en la salida | 把 V 混合到输出中 |
| Context | コンテキスト | Contexto | 上下文 |
| KV cache | KV キャッシュ | Caché KV | KV 缓存 |
| Keys compared | 比べたキー | Claves comparadas | 比较过的键 |
| Compute | 計算 | Cálculo | 计算 |
| Query | クエリ | Consulta | 查询 |
| pos | 位置 | pos. | 位置 |
| CONTEXT WINDOW | コンテキストウィンドウ | VENTANA DE CONTEXTO | 上下文窗口 |
| turns amber at 80%, red at 95% | 80% で黄色、95% で赤になります | se vuelve ámbar al 80 % y rojo al 95 % | 到 80% 变为琥珀色，95% 变为红色 |
| KV CACHE SIZE | KV キャッシュのサイズ | TAMAÑO DE LA CACHÉ KV | KV 缓存大小 |
| THIS TOKEN | このトークン | ESTE TOKEN | 这个 TOKEN |
| compute time | 計算時間 | tiempo de cálculo | 计算时间 |
| keys compared (q·k) | 比べたキー (q·k) | claves comparadas (q·k) | 比较过的键 (q·k) |
| values mixed | 混ぜたバリュー | valores mezclados | 混合的值 |
| SELECTED | 選択中 | SELECCIÓN | 已选 |
| Click a pillar or a tile to see its key, value and weights. | 柱かタイルをクリックすると、そのキー・バリュー・重みを表示します。 | Haz clic en un pilar o una pieza para ver su clave, su valor y sus pesos. | 点击柱子或方块，查看它的键、值和权重。 |
| attention weight | アテンションの重み | peso de atención | 注意力权重 |
| score before softmax | softmax 前のスコア | puntuación antes del softmax | softmax 前的分数 |
| Show calculation ▾ | 計算を見る ▾ | Ver el cálculo ▾ | 查看计算过程 ▾ |
| Hide calculation ▴ | 計算を閉じる ▴ | Ocultar el cálculo ▴ | 收起计算过程 ▴ |
| model’s score | モデルのスコア | puntuación del modelo | 模型的分数 |
| model’s weight | モデルの重み | peso del modelo | 模型的权重 |
| cached since | キャッシュした時点 | en caché desde | 缓存于 |
| prompt pass | プロンプトのパス | pasada del prompt | 提示词那一遍 |
| Previous token’s weights (see the note in the scene). | 前のトークンの重みです（シーン内の注記を参照）。 | Pesos del token anterior (ver la nota en la escena). | 上一个 token 的权重（见场景中的说明）。 |
| · after RoPE | · RoPE 適用後 | · tras RoPE | · RoPE 之后 |
| Head 0’s key and value: pick a head to see its own. | ヘッド 0 のキーとバリューです。ヘッドを選ぶとそのヘッドのものを表示します。 | Clave y valor de la cabeza 0: elige una cabeza para ver los suyos. | 头 0 的键和值：选择一个头以查看它自己的。 |
| all heads | 全ヘッド | todas las cabezas | 所有头 |
| avg | 平均 | media | 平均 |
| · query | · クエリ | · consulta | · 查询 |
| · generated | · 生成 | · generado | · 生成的 |
| · prompt | · プロンプト | · prompt | · 提示词 |

#### 3D (Filter)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| VIEW | 表示 | VISTA | 视图 |
| ① Tower | ① タワー | ① Torre | ① 塔 |
| ② Focus | ② フォーカス | ② Enfoque | ② 聚焦 |
| ③ Breakdown | ③ 内訳 | ③ Desglose | ③ 明细 |
| ④ One cloth | ④ 1 枚 | ④ Una tela | ④ 单块 |
| Click the yellow cloth (the block being computed) to focus on it. | 黄色い布（計算中のブロック）をクリックすると、そこにフォーカスします。 | Haz clic en la tela amarilla (el bloque que se está calculando) para enfocarla. | 点击黄色的布（正在计算的块）以聚焦它。 |
| Stepping keeps this view: the cloth follows the Debugger into the next block. | ステップを進めてもこの表示のままです。布はデバッガーに合わせて次のブロックへ移ります。 | Al avanzar se mantiene esta vista: la tela sigue al Depurador al siguiente bloque. | 单步执行时保持这个视图：布会跟随调试器进入下一个块。 |
| HEAD (ATTENTION OPS) | ヘッド（アテンションの演算） | CABEZA (OPERACIONES DE ATENCIÓN) | 头（注意力运算） |
| Avg | 平均 | Media | 平均 |
| Scores and Softmax have one T × T matrix per head. | スコアと Softmax は、ヘッドごとに T × T の行列を 1 つ持ちます。 | Puntuaciones y Softmax tienen una matriz T × T por cabeza. | “分数”和 Softmax 每个头有一个 T × T 矩阵。 |
| Used when the current op is Attention scores or Softmax. | 今の演算がアテンションスコアか Softmax のときに使います。 | Se usa cuando la operación actual es Puntuaciones de atención o Softmax. | 当前运算是“注意力分数”或 Softmax 时使用。 |
| SHOW | 表示 | MOSTRAR | 显示 |
| Same height scale for all blocks | 全ブロックで高さのスケールをそろえる | Misma escala de altura para todos los bloques | 所有块使用相同的高度刻度 |
| Trails of the last 3 tokens | 直前 3 トークンの軌跡 | Rastros de los últimos 3 tokens | 前 3 个 token 的轨迹 |
| Animate on each step | ステップごとにアニメーション | Animar en cada paso | 每一步都播放动画 |
| ← Tower | ← タワー | ← Torre | ← 塔 |
| Drag | ドラッグ | Arrastrar | 拖动 |
| Left-drag slides the whole view (to reach the lower blocks) | 左ドラッグで表示全体をずらします（下のブロックを見るとき） | Arrastrar con el botón izquierdo desplaza toda la vista (para llegar a los bloques inferiores) | 左键拖动平移整个视图（以便看到下面的块） |
| Left-drag turns the view around its centre | 左ドラッグで中心のまわりに回します | Arrastrar con el botón izquierdo gira la vista alrededor de su centro | 左键拖动绕中心旋转视图 |
| Move | 移動 | Mover | 平移 |
| Rotate | 回転 | Girar | 旋转 |
| On (lit): the camera follows the drop. Dragging or zooming moves it only until the next step. Only this button turns following on or off | オン（点灯）の間、カメラがしずくを追います。ドラッグやズームで動かしても次のステップでまた追います。追従のオン・オフはこのボタンだけで切り替わります | Encendido: la cámara sigue la gota. Arrastrar o hacer zoom la mueve solo hasta el siguiente paso. Solo este botón activa o desactiva el seguimiento | 开启（点亮）时镜头跟随液滴。拖动或缩放只在下一步之前有效。只有这个按钮能开启或关闭跟随 |
| Follow | 追従 | Seguir | 跟随 |
| 🔓 Lock view | 🔓 視点を固定 | 🔓 Fijar vista | 🔓 锁定视角 |
| 🔒 View locked | 🔒 視点を固定中 | 🔒 Vista fijada | 🔒 视角已锁定 |
| Keep the camera where you put it: stepping and new tokens no longer move it (remembered next time) | 今のカメラ位置で固定します。ステップや次のトークンでも動きません（次に開いたときも同じ視点） | Deja la cámara donde la pusiste: los pasos y los nuevos tokens ya no la mueven (se recuerda para la próxima vez) | 把相机固定在当前位置：单步和新 token 都不再移动它（下次打开时也保持） |
| Unlock: the camera follows the drop again | 固定を解除して、カメラがまたしずくを追うようにします | Desbloquear: la cámara vuelve a seguir la gota | 解除锁定：相机重新跟随液滴 |
| 🎯 Watch the drop | 🎯 しずくを見る | 🎯 Mirar la gota | 🎯 看向液滴 |
| How the camera follows the drop | カメラがしずくを追う方法 | Cómo sigue la cámara a la gota | 镜头跟随液滴的方式 |
| Smooth | なめらか | Suave | 平滑 |
| Chase | 後ろから | Detrás | 尾随 |
| Wide | 広く | Amplia | 远景 |
| Orbit | 回り込み | Órbita | 环绕 |
| Cinematic | シネマ | Cine | 电影 |
| From the front, gliding with a slight lag: the drop, the blocks above it and the next one | 正面から、少し遅れてなめらかに追います。しずくと上のブロック、次のブロックを映します | De frente, deslizándose con un ligero retraso: la gota, los bloques de arriba y el siguiente | 从正面略带延迟地平滑跟随：显示液滴、上方的块和下一个块 |
| Close behind and above the drop, trailing it across and down the cloths | しずくのすぐ後ろ上から、布の上を動くしずくについていきます | Justo detrás y encima de la gota, siguiéndola por las telas | 紧跟在液滴的后上方，随它在布上移动 |
| Farther away; moves only when the drop nears the top or bottom of the picture | 遠めから映し、しずくが画面の上下の端に近づいたときだけ動きます | Más lejos; solo se mueve cuando la gota se acerca al borde superior o inferior | 从较远处拍摄，只有液滴接近画面上下边缘时才移动 |
| From the front, slowly turning around the tower as the drop goes down | 正面から、しずくが下るにつれてタワーのまわりをゆっくり回ります | De frente, girando despacio alrededor de la torre mientras la gota baja | 从正面拍摄，随着液滴下降慢慢绕塔旋转 |
| Like a film: letterbox bars, a long lens, and at every block a fade through black to a new moving shot (low angle, crane, side dolly or push-in) with a caption; at the end a slow reveal of the cup | 映画のように映します。上下に黒帯、望遠レンズ、ブロックごとに暗転して新しいカット（下からのあおり、上からのクレーン、横移動、しずくへの寄り）に切り替わり、字幕が出ます。カメラは常にゆっくり動き、最後はカップを見せながら引いていきます | Como una película: bandas negras, teleobjetivo y, en cada bloque, un fundido a negro hacia un nuevo plano en movimiento (contrapicado, grúa, travelling lateral o acercamiento) con un rótulo; al final se aleja mostrando la taza | 像电影一样：上下黑边、长焦镜头，每到一个块就黑场转场到新的运动镜头（仰拍、俯拍摇臂、横向移动或推近液滴）并显示字幕；最后缓缓拉远露出杯子 |
| SCENE 4 (cinematic caption) | シーン 4 | ESCENA 4 | 第 4 幕 |
| While the view is locked, the camera stays where it is but turns to look at the drop | 視点を固定したまま、カメラの位置は動かさずに向きだけしずくへ向けます | Con la vista fijada, la cámara no se mueve pero gira para mirar la gota | 视角锁定时，镜头位置不动，只转向液滴 |
| Front | 正面 | Frente | 正面 |
| Side | 横 | Lado | 侧面 |
| Top | 上 | Arriba | 顶部 |
| NEXT-TOKEN CANDIDATES | 次のトークンの候補 | CANDIDATOS AL SIGUIENTE TOKEN | 下一个 TOKEN 的候选 |
| Shown when this token reaches the probabilities (after Final norm). | このトークンが確率（最後の正規化の後）まで進むと表示されます。 | Se muestra cuando este token llega a las probabilidades (tras la normalización final). | 这个 token 到达概率（最终归一化之后）时显示。 |
| ROUTE OF THE DROP | しずくの経路 | RECORRIDO DE LA GOTA | 液滴的路径 |
| Fills in as the drop passes each block. | しずくがブロックを通るたびに増えていきます。 | Se completa a medida que la gota pasa por cada bloque. | 液滴每经过一个块就会增加一行。 |
| itself | 自分自身 | él mismo | 自身 |
| Per block: the token the new token read most (attention weight, mean of the heads) and the dimension the block changed most. The yellow line on the tower joins these spots. | ブロックごとに、新しいトークンが一番注目したトークン（アテンションの重み、ヘッドの平均）と、そのブロックが一番大きく変えた次元。タワーの黄色い線はこの点をつないだものです。 | Por bloque: el token que el nuevo token más leyó (peso de atención, media de las cabezas) y la dimensión que el bloque más cambió. La línea amarilla de la torre une esos puntos. | 每个块中：新 token 最关注的 token（注意力权重，各头平均）以及该块改变最大的维度。塔上的黄线把这些点连起来。 |
| WHERE YOU ARE | 現在地 | DÓNDE ESTÁS | 当前位置 |
| token | トークン | token | token |
| op | 演算 | op. | 运算 |
| Open the Debugger at this op | この演算でデバッガーを開く | Abrir el Depurador en esta operación | 在调试器中打开这个运算 |
| Open this step in the Debugger ↗ | このステップをデバッガーで開く ↗ | Abrir este paso en el Depurador ↗ | 在调试器中打开这一步 ↗ |
| Back to the Tower | タワーに戻る | Volver a la Torre | 回到塔 |
| SELECTED | 選択中 | SELECCIÓN | 已选 |
| Click a cloth to read a value (the yellow one opens Focus). | 布をクリックすると値を読めます（黄色い布はフォーカスを開きます）。 | Haz clic en una tela para leer un valor (la amarilla abre Enfoque). | 点击一块布读取数值（黄色的那块会打开“聚焦”）。 |
| Click a peak of the big cloth to read its value. | 大きな布の山をクリックすると値を読めます。 | Haz clic en un pico de la tela grande para leer su valor. | 点击大布上的峰值读取它的数值。 |
| cloth | 布 | tela | 布 |
| key | キー | clave | 键 |
| dimension | 次元 | dimensión | 维度 |
| value | 値 | valor | 值 |
| avg of heads | ヘッドの平均 | media de las cabezas | 各头的平均 |
| (the answer collects here) | （ここに回答がたまります） | (aquí se reúne la respuesta) | （答案会收集在这里） |
| (sampled) | （選択） | (muestreado) | （已采样） |
| click to focus on this cloth | クリックでこの布にフォーカス | haz clic para enfocar esta tela | 点击以聚焦这块布 |
| keys → | キー → | claves → | 键 → |
| dims → | 次元 → | dims. → | 维度 → |

#### 2D (diagram text)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| red = weight | 赤 = 重み | rojo = peso | 红 = 权重 |
| · green = share of the output (weight × \|V\|) | · 緑 = 出力への寄与（重み × \|V\|） | · verde = parte de la salida (peso × \|V\|) | · 绿 = 在输出中的占比（权重 × \|V\|） |
| not computed yet for this token | このトークンではまだ計算されていません | aún no calculado para este token | 这个 token 尚未计算 |
| weight | 重み | peso | 权重 |
