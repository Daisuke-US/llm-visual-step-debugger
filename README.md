<p align="center"><img src="docs/images/logo.png" alt="LLM Visual Step Debugger" width="180"></p>

# LLM Visual Step Debugger

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25567082.svg)](https://doi.org/10.5281/zenodo.25567082)

**English** · [Español](README.es.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

See how a language model turns a prompt into text, one operation at a time.
Despite the name, it does not find or fix bugs: it borrows a debugger's controls (breakpoints, step into / over / out, watch) to walk through the model's computation and look inside.

Two real models can be picked on the Home page:

| Model | Parameters | Architecture | Ops per token |
| --- | --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | 124M | LayerNorm, learned position embedding, GELU MLP, 12 blocks | 149 |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | 135M | Llama: RMSNorm, RoPE, grouped-query attention (9 query / 3 key-value heads), SwiGLU MLP, no biases, 30 blocks. Tuned for chat: it answers questions | 395 |

The model runs entirely in your browser, using the real weights and a forward pass written in
TypeScript, so every intermediate value and every weight can be inspected.

With SmolLM2-135M-Instruct the question is wrapped in the model's chat template (ChatML) before it is tokenized.
The token view shows the special tokens `<|im_start|>` and `<|im_end|>` that mark who is speaking, and
generation stops when the model writes `<|im_end|>` at the end of its answer.

**Recommended: run it on your own PC** (see [Two ways to run it](#two-ways-to-run-it)). An online version exists at https://daisuke-us.github.io/llm-visual-step-debugger/, but it downloads about 817 MB into the browser and is not recommended. **Never open it on a phone or tablet.**

**Setup guide and user manual (Windows 11): [English](docs/MANUAL.md) · [Español](docs/MANUAL.es.md) · [简体中文](docs/MANUAL.zh-CN.md) · [日本語](docs/MANUAL.ja.md)**

**Screen specification (every button, display and behaviour of each page): [English](docs/WindowDetail.md) · [Español](docs/WindowDetail.es.md) · [简体中文](docs/WindowDetail.zh-CN.md) · [日本語](docs/WindowDetail.ja.md)**

**Official accounts** (only these are run by the maker): X [@LLMStepDebugger](https://x.com/LLMStepDebugger) · YouTube [@LLMStepDebugger](https://www.youtube.com/@LLMStepDebugger)

![The split view with 3D pages: GPT-2 has just picked “Latin” as the word after “The word computer comes from the”. Top left: 3D KV spiral, the query compared with every cached key. Top right: 3D Attention terrace, every head of block 3. Bottom left: 2D Arcs, where head 0 of block 11 looks. Bottom right: the Debugger at Sampling, with “Greek” and “Latin” almost tied at 44% each](docs/images/19-split-view-3d.png)

<sub>The split view with 3D pages: GPT-2 has just picked “Latin” as the word after “The word computer comes from the”. Top left: 3D KV spiral, the query compared with every cached key. Top right: 3D Attention terrace, every head of block 3. Bottom left: 2D Arcs, where head 0 of block 11 looks. Bottom right: the Debugger at Sampling, with “Greek” and “Latin” almost tied at 44% each</sub>

![The Debugger: GPT-2 stopped at the Softmax of block 9, with the op tree, the attention probabilities, the watch panel and the next-token candidates](docs/images/01-debugger.png)

<sub>The Debugger: GPT-2 stopped at the Softmax of block 9, with the op tree, the attention probabilities, the watch panel and the next-token candidates</sub>

## Screenshots

![The app's split view: four pages of one GPT-2 run in one window, paused while the word after “is” is being computed. Top left: the Debugger at block 2, MLP up-projection. Top right: 3D Neural net, with the floors computed so far lit up. Bottom left: 2D Heatmap, which tokens every head reads. Bottom right: Analysis, Logit lens, the top guess for the next token after every block](docs/images/00-split-view.png)

<sub>The app's split view: four pages of one GPT-2 run in one window, paused while the word after “is” is being computed. Top left: the Debugger at block 2, MLP up-projection. Top right: 3D Neural net, with the floors computed so far lit up. Bottom left: 2D Heatmap, which tokens every head reads. Bottom right: Analysis, Logit lens, the top guess for the next token after every block</sub>

<table>
<tr><td width="50%"><a href="docs/images/05-3d-attention-terrace.png"><img src="docs/images/05-3d-attention-terrace.png" alt="3D · Attention terrace: every head of a block at once; pillar height = how much each head reads each cached token"></a><br><sub>3D · Attention terrace: every head of a block at once; pillar height = how much each head reads each cached token</sub></td><td width="50%"><a href="docs/images/06-3d-kv-spiral.png"><img src="docs/images/06-3d-kv-spiral.png" alt="3D · KV spiral: one head's query compares itself with every cached key and mixes their values"></a><br><sub>3D · KV spiral: one head's query compares itself with every cached key and mixes their values</sub></td></tr>
<tr><td width="50%"><a href="docs/images/07-3d-filter.png"><img src="docs/images/07-3d-filter.png" alt="3D · Filter: one token's whole forward pass, a cloth per block, the next token a drop falling into the cup"></a><br><sub>3D · Filter: one token's whole forward pass, a cloth per block, the next token a drop falling into the cup</sub></td><td width="50%"><a href="docs/images/03-2d-arcs.png"><img src="docs/images/03-2d-arcs.png" alt="2D · Arcs: where the query's attention goes, with each token's weight (red) and share of the output (green)"></a><br><sub>2D · Arcs: where the query's attention goes, with each token's weight (red) and share of the output (green)</sub></td></tr>
<tr><td width="50%"><a href="docs/images/04-2d-heatmap.png"><img src="docs/images/04-2d-heatmap.png" alt="2D · Heatmap: heads × cached tokens of one block"></a><br><sub>2D · Heatmap: heads × cached tokens of one block</sub></td><td width="50%"><a href="docs/images/14-2d-text.png"><img src="docs/images/14-2d-text.png" alt="2D · Text: a long context tinted by attention, with the top keys ranked"></a><br><sub>2D · Text: a long context tinted by attention, with the top keys ranked</sub></td></tr>
<tr><td width="50%"><a href="docs/images/08-experiment-scale.png"><img src="docs/images/08-experiment-scale.png" alt="Experiment · Switch off or scale parts: some heads weakened, strengthened or turned around, compared with the unmodified model"></a><br><sub>Experiment · Switch off or scale parts: some heads weakened, strengthened or turned around, compared with the unmodified model</sub></td><td width="50%"><a href="docs/images/09-experiment-steering.png"><img src="docs/images/09-experiment-steering.png" alt="Experiment · Steering: Love − Hate added at block 2, the same prompt generated at five strengths"></a><br><sub>Experiment · Steering: Love − Hate added at block 2, the same prompt generated at five strengths</sub></td></tr>
<tr><td width="50%"><a href="docs/images/02-network.png"><img src="docs/images/02-network.png" alt="Network: the whole architecture; inside attention, Scores → Softmax → Attention × Value"></a><br><sub>Network: the whole architecture; inside attention, Scores → Softmax → Attention × Value</sub></td><td width="50%"><a href="docs/images/15-debugger-smollm2-rope.png"><img src="docs/images/15-debugger-smollm2-rope.png" alt="Debugger with SmolLM2-135M-Instruct: RoPE rotation angles on the chat template's tokens"></a><br><sub>Debugger with SmolLM2-135M-Instruct: RoPE rotation angles on the chat template's tokens</sub></td></tr>
<tr><td width="50%"><a href="docs/images/11-weights.png"><img src="docs/images/11-weights.png" alt="Weights: the token embedding wte (50,257 × 768) as a heatmap, with its distribution and exact values"></a><br><sub>Weights: the token embedding wte (50,257 × 768) as a heatmap, with its distribution and exact values</sub></td><td width="50%"><a href="docs/images/12-analysis-logit-lens.png"><img src="docs/images/12-analysis-logit-lens.png" alt="Analysis · Logit lens: the top guess for the next token after every block"></a><br><sub>Analysis · Logit lens: the top guess for the next token after every block</sub></td></tr>
<tr><td width="50%"><a href="docs/images/13-analysis-mlp-neurons.png"><img src="docs/images/13-analysis-mlp-neurons.png" alt="Analysis · MLP neurons: the most active neurons of a block"></a><br><sub>Analysis · MLP neurons: the most active neurons of a block</sub></td><td width="50%"><a href="docs/images/10-home.png"><img src="docs/images/10-home.png" alt="Home: SmolLM2-135M-Instruct in chat template mode, with the system and user messages, the colour-coded ChatML tokens and the GPT-2 vs SmolLM2 table"></a><br><sub>Home: SmolLM2-135M-Instruct in chat template mode, with the system and user messages, the colour-coded ChatML tokens and the GPT-2 vs SmolLM2 table</sub></td></tr>
</table>

## Two ways to run it

| | **On your own PC** (recommended) | **Online**: just open the link (not recommended) |
| --- | --- | --- |
| How | Get the code from GitHub, then `npm install`, `npm run download-model -- all`, `npm start` | Open https://daisuke-us.github.io/llm-visual-step-debugger/ in Chrome or Edge |
| You need | Git, Node.js 20 or newer, **about 2 GB of free disk space (5 GB or more recommended)**, **8 GB of RAM or more (16 GB or more recommended)**; a graphics card (GPU) is optional | Only Chrome or Edge on a PC (desktop or laptop) with **8 GB of RAM or more (16 GB or more recommended)** and **about 1 GB of free disk space for the browser's storage (3 GB or more recommended)** |
| Model weights | Downloaded once by `npm run download-model` and saved as ordinary files | Downloaded from Hugging Face the first time each model is used (GPT-2 about 548 MB, SmolLM2 about 269 MB) |
| Where they are kept | In `public/models/` inside the project folder; the Settings page shows the full path | In the browser's own storage (Cache Storage). This is not a file you can see in Explorer; the Settings page shows the Hugging Face URL they came from |
| How long they stay | Until you delete the files | Across days, but they are lost when you clear the site's data, when the browser frees space because the disk is nearly full, or when you open the app in another browser. Then they are downloaded again |
| Log files on disk | Yes, in `logs/` | No (the Logs page only) |
| Phones and tablets | Not supported | **Never open it on a phone or tablet** |

> [!WARNING]
> **The online version downloads about 817 MB in total** (GPT-2 about 548 MB + SmolLM2 about 269 MB) into the browser's storage on your disk.
> If your disk has little free space, it can become full. Check your free space first. We do not recommend using the app online.
>
> **Never open it on a phone or tablet.** It would download about 817 MB, using a lot of mobile data and storage, and phones and tablets are not supported.

**We recommend getting the code from GitHub and running it on your own PC**: the large files are downloaded only once, you can see where they are, and problems are recorded in log files. We do not recommend the online version.

Both ways need Chrome or Edge on a desktop or laptop PC: the tab uses about 1–3 GB of memory. Phones and tablets are not supported.

**Memory (RAM) and speed**: 8 GB of RAM works, but close other apps first. On an 8 GB laptop (Intel Celeron N5100, Windows 11) the memory use of the whole PC peaked at about 7.7 GB. 16 GB or more is comfortable. On a low-end CPU, one generation can take from tens of seconds to about 2 minutes (GPT-2, 20 tokens: 129 s on the CPU, 31 s on the GPU on that laptop). Turning on the GPU (**Settings → Compute device → GPU (WebGPU)**) makes it about 4 times faster.

Any OS works (Windows, macOS or Linux) as long as Node.js and Chrome or Edge run on it. It is used day to day on Windows 11, and the automatic checks run on Linux. The step-by-step manual is written for Windows 11.

**Graphics card (GPU), optional**: the app can compute on the graphics card, but it does not need one. The default is the CPU, whose results are checked against PyTorch. GPU mode uses WebGPU in the browser (Chrome or Edge recommended), works in both ways of running the app, and runs both GPT-2 small and SmolLM2. Long prompts and `Generate all` get much faster, and stepping works the same.

- **Turning it on**: open **Settings → Compute device** and pick **GPU (WebGPU)**. The app looks for a graphics card and shows its name (**GPU found: …**). The change applies to the next run started from Home, and while GPU is picked the top bar shows it on every page.
- **When no GPU can be used**: the page says **GPU not available** and runs use the CPU. If a GPU run fails, the app goes on with the CPU and shows the error. On the Experiment page, **Switch off or scale parts** and **Add a direction (steering)** use the GPU too; the other studies and runs with an edited formula always use the CPU.
- **Checking it**: **Compare CPU and GPU** on the same page runs the model once on each. Differences around 0.000001 are normal (the GPU adds numbers in another order); differences above 0.001 mean this GPU does not compute correctly, so switch back to the CPU.

GPU mode has been tested only on the three graphics chips below. On every one, the tokens generated on the GPU were the same as on the CPU. Other cards (NVIDIA, AMD, Intel or Apple) should work if the browser supports WebGPU, but they have not been tested and may hit bugs: they may fail, be slow or give wrong values.

| Graphics chip | PC it was tested on | Speed compared with the CPU of the same PC |
| --- | --- | --- |
| AMD Radeon 680M (built into the CPU) | Ryzen 7 6800H PC | GPT-2 about 3.8×, SmolLM2 about 4.7× faster |
| AMD Radeon 8060S (built into the CPU) | AMD Strix Halo PC | SmolLM2 about 3.6× faster |
| NVIDIA GeForce GTX 1050 Ti (4 GB) | PC | GPT-2 about 3.4× faster |

The speeds are from one or a few runs each, so expect different numbers on your PC.

## Screen language

The screens can be shown in **English, Spanish, Simplified Chinese or Japanese**. Pick one with the
**EN | ES | 中文 | 日本語** switch at the right end of the top bar, or in the Language panel of the Settings page.
English is the default whatever the browser's language; the choice is saved in the browser. Switching only redraws the
screens: the loaded model, the current run and the step position stay.

Weight names (`q_proj`, `wte`, …), formulas, symbols such as Q/K/V, the model's input and output and the Logs page stay
in English. Prompts should be in English in every case: both models were trained mostly on English text, and other
characters are split into byte tokens, so the output is usually meaningless (Home warns about this).

## Start

For a step-by-step setup guide (installing Git and Node.js, downloading the models, starting and stopping the app, troubleshooting), see the manual: **[docs/MANUAL.md](docs/MANUAL.md)** (Windows 11; also in [Español](docs/MANUAL.es.md), [简体中文](docs/MANUAL.zh-CN.md) and [日本語](docs/MANUAL.ja.md)). The short version:

```bash
npm install
npm run download-model                  # optional: saves GPT-2 (≈548 MB) into public/models/gpt2/
npm run download-model -- smollm2       # optional: saves SmolLM2-135M-Instruct (≈269 MB) into public/models/smollm2-135m-instruct/
npm start                               # builds the app and opens http://localhost:5173
```

> **Windows 11: "npm.ps1 cannot be loaded because running scripts is disabled on this system"?** This is very common on a fresh Windows 11 PC. npm is installed; PowerShell's default setting blocks it. Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer `Y`, and reopen PowerShell (or type `npm.cmd` instead of `npm`). Details and a screenshot: [manual, section 2-3](docs/MANUAL.md).

`npm start` builds the app each time it starts (a few seconds), so it always runs the code you have; stop it with `Ctrl + C`. To change the code, `npm run dev` starts the development server instead, which reloads the page whenever a file changes.

`npm run download-model -- all` saves both. If you skip `download-model`, the app downloads the files from Hugging Face
the first time a model is picked and keeps them in the browser cache. You can also load a GPT-2 or SmolLM2
`model.safetensors` file from the Home page (the architecture is detected from the weight names).

Model files are checked before they are used: downloads come from a fixed version on Hugging Face, the SHA-256 of every file is compared with the published one each time it is read, and a `.safetensors` file with hidden or missing data or NaN values is refused. If you open a file of your own, the app says that its origin is unknown and asks before using it.

Switching models discards the current run and releases the old weights; only one model is in memory at a time (about 0.5 GB).

### Updating to the latest version

The app on GitHub gets fixes (including security fixes in the libraries it uses) and new features. The copy on your PC does not change by itself, so update it **before each time you use the app**, or at least whenever a new version is announced. Stop the app (`Ctrl + C`), then run this in the app's folder:

```bash
git pull        # gets the latest code from GitHub ("Already up to date." = nothing new)
npm install     # adds or updates the libraries the new version needs (quick when nothing changed)
npm start
```

Downloaded models in `public/models/` are kept, so there is no need to download them again. To see what changed, read [CHANGELOG.md](CHANGELOG.md) or the [Releases page](https://github.com/Daisuke-US/llm-visual-step-debugger/releases). If `git pull` stops with "Your local changes … would be overwritten", nothing is lost: see [manual, section 6-3](docs/MANUAL.md#6-3-update-to-the-latest-version).

## Pages

| Page | What it shows |
| --- | --- |
| Home | Model picker (GPT-2 / SmolLM2-Instruct) with a part-by-part comparison, prompt (for SmolLM2-Instruct: system and user message wrapped in the chat template, or raw text), live tokenization coloured by role, with the number of tokens of each role and the input total, sampling settings with per-model defaults (each kept inside the range the model can use, see below), three start modes at the top of the page: **Step from the start**, **Run to breakpoint**, **Generate all**; a read-only **Output** box under the prompt shows the generated text as it is written |
| Debugger | Step through the ops of each token (149 for GPT-2, 395 for SmolLM2), including RoPE with its rotation angles and grouped-query attention heads coloured by the key/value head they share: tree of ops with breakpoints (a **BP** tag marks blocks that hold one; click the block being run to fold it), the tensor of the current op, attention maps, watch panel with exact values, timeline, next-token candidates with a **draw bar** (the 0–100% band split by candidate probability, and where the random draw r lands), **auto step**, and **Where you are**, a small copy of the Network diagram with the current block and op filled in |
| Network | Whole architecture with parameter counts, block diagram with the current op highlighted. Inside attention, **Scores** (QKᵀ/√d) → **Softmax** (probabilities that add up to 1) → **Attention × Value** are separate boxes, with Softmax drawn to stand out |
| 2D | Three flat views of the same attention, every cached token on one screen, synced with the debugger step. **Arcs**: arcs from the query to every key. **Heatmap**: head × token (or block × token). **Text**: the context as text tinted by attention |
| 3D | Two 3D views of the KV cache, synced with the debugger step. **Attention terrace**: every head at once, one lane per head and one pillar per cached token, pillar height = attention weight, with the K and V tiles of the cache in front. **KV spiral**: one head step by step, the cache winds upward one step per token, the query compares itself with every key (tubes sized by weight) and the values mix into the head's output vector. Meters for the context window (used / maximum, amber from 80 %, red from 95 %), KV memory, time per token and key reads per token. Click a pillar or tile and **Show calculation** walks through how its weight came about with the run's own numbers: q·k, ÷ √d_k (the score), exp, the sum over the row, and the weight, each checked against the model's own value. **Filter**: the whole forward pass of one token as a dripper, one cloth per block (residual stream, token × dimension), the next token a drop falling into a cup of the answer so far, its route a yellow line through the spot of each finished block where the new token reacted most (the token it read most × the dimension the block changed most), with faint trails of the last 3 tokens; click the yellow cloth to see that block's ops, or open any one cloth alone and large (**④ One cloth**). Tower Block n and the Attention terrace's Block n are the same block: one click jumps between them. **Neural net**: the whole network as a tower, one floor per block with the newest token's attention heads, residual stream and every MLP neuron lighting up as you step; click a neuron to draw its strongest connections (weight × value); pin neurons to switch them off (set to 0 or to their mean) and see how the next-token probabilities change, or to compare their values on two prompts. Pin right in the tower: double-click a neuron, or use the 📌 button on its label, to pin it or remove its pin, and right-click for a menu. A Most active neurons card lists a block's top 5 neurons with Pin buttons and Pin the top 3, and lights them up in the tower (up to 20 pins) |
| Weights | All parameter tensors (148 for GPT-2, 272 for SmolLM2): heatmap, zoom to single values, distribution, value table |
| Analysis | Logit lens, all attention heads of a block, most active MLP neurons |
| Experiment | Sixteen tabs in seven groups (Switch parts off, Change formulas, Directions, Read the inside, Input, Output, Train a student; on a phone, a group menu). **Switch off or scale parts**: multiply attention heads, a block's whole attention or its MLP by a factor (×0 = off, ×0.5, ×2, ×−1, …), then compare with the unmodified model: both texts, the probability of every token, the top candidates. **Add a direction (steering)**: add the difference of two prompts (for example Love − Hate) to the residual stream at one block and compare the texts at several strengths. **Find a direction**: build such a direction from two groups of sentences (for example positive and negative) and see at which block it separates them best. Both runs can be stepped through in the Debugger. **Swap in values (patching)**, **Knock out each head** (every head, attention layer and MLP switched off in turn and ranked, with a 3D head tower), six studies with a 3D view: **Logit attribution**, **Induction heads**, **Input importance**, **Residual trajectory**, **Factual recall**, **Position**, **Attention sink**, and two tabs on the text that goes in and out: **Tokenization** and **Sampling**, and **Distillation**, where two tiny students learn the model's next-token distribution (see below). **What if (formulas)**: change formulas of the model as in the Debugger and compare with the original model on the same text (KL, entropy, rank, first difference, the inside of the model), sweep one number of a formula, and export the result for analysis (JSON + CSV, English keys, unrounded). Every result can be saved as CSV for Excel |
| Logs | The app's log: filter, copy, download, record level |
| Settings | Screen language; where each model file was read from (local file, browser cache or Hugging Face) with its full path or URL; the result of the safety check and the SHA-256 of each file; browser storage used, and buttons to remove a model from the browser cache or clear it |

## Generation settings

Every number on Home stays inside the range the loaded model can use. A value typed above the maximum becomes the
maximum at once; a box can be cleared while typing and gets its minimum when you leave it. The range is shown under
each box.

| Setting | Range |
| --- | --- |
| Max output tokens | 1 to (context length − prompt tokens): context 1,024 for GPT-2, 8,192 for SmolLM2. Shown as e.g. `up to 1,015` (hover for `context 1,024 − prompt 9`). Below the model's default (20 / 128) the box turns red with a warning and **Back to the default** / **Set it to the maximum** buttons |
| Temperature | 0 – 3 (0 = always take the top token) |
| Top-k | 0 – vocabulary size (50,257 / 49,152); 0 = off |
| Top-p | 0 – 1 |
| Seed | 0 – 4,294,967,295 |

The Experiment page's output token box is kept within 1 – 200.

## Experiment: switch off, scale and steer

The Experiment page shows a table of blocks × attention heads, plus each block's whole attention output (Attn) and
MLP. Click a cell to switch that part off: its output is replaced by 0 before it is added to the residual stream
(zero ablation). The residual connections stay, so the model runs as if only that part were missing.
Click a block number to switch all its heads, a head number to switch that head in every block. For SmolLM2 you can
also switch a whole key/value group (3 query heads) with one click.

Instead of switching a part off, you can multiply its output by a **factor**: pick ×0 (off), ×0.5, ×2, ×−1 or any
value from −5 to 5 in the toolbar, then click cells. Each cell shows its factor and colour (red = off, orange = weaker,
blue = stronger, purple = turned around). Click again with the same factor to put the part back.

**▶ Compare** runs the unmodified model and the model with parts off on the same prompt, settings and seed
(temperature 0 by default), then shows:

- both generated texts, with the first token where they differ in red;
- for every token of the unmodified text, its probability in both models and the KL divergence of the two
  distributions. The model with parts off reads the unmodified text in one pass for this, so each position is
  compared even after the free texts differ;
- the top 5 candidates of both models at the selected position.

**Open in Debugger** steps through the run with the parts off. Switched-off ops are marked **OFF** in the tree, the
heads are crossed out, and the candidates show the unmodified model's probability next to each one (while the two
texts are still the same). Network greys out the parts. While parts are switched off, runs started from Home use
them too; Home shows this next to the Start buttons. The parts are saved per model in the browser.

The **Example** buttons load a classic task from interpretability research,
`When Mary and John went to the store, John gave a drink to` (Wang et al., 2022, “Interpretability in the Wild”).
GPT-2 small answers ` Mary` (44.6%). With GPT-2, two more buttons switch off head groups found in that paper
(probabilities measured with PyTorch in CI, `scripts/reference.py`):

| Switched off | p(` Mary`) | p(` John`) |
| --- | --- | --- |
| nothing | 44.6% | 6.0% |
| name mover heads 9.6, 9.9, 10.0 (copy the name to the output) | 25.2% (` them` becomes the top token) | 6.3% |
| S-inhibition heads 7.3, 7.9, 8.6, 8.10 (suppress the repeated name) | 34.2% | 15.5% |
| only heads 9.6 and 9.9 | 47.5% (other heads take over) | 4.7% |

A comparison of 10 new tokens takes about three times as long as generating them once (unmodified run, run with
parts off, and one pass to read the text).

### Steering

The **Add a direction (steering)** tab adds a direction to the residual stream (activation addition, Turner et al.,
2023). Type **Direction A** and **Direction B** (short prompts; B may be empty, then it is padded with spaces). At the
chosen block the residual stream of each is averaged over its tokens, and the vector is A − B. The prompt is then
generated at five strengths (−max, −max/2, 0, +max/2, +max), or at 0 and one strength, with the same settings and
seed, adding strength × vector to the residual stream entering that block at every position but the first.

- The vector card shows its length next to the average length of the residual stream at that block, and the tokens it
  raises and lowers most. A 2D picture shows A, B and where each strength moves the prompt.
- Click a row to compare that strength with strength 0 token by token, or open it in the Debugger, where the op that
  receives the vector is tagged **STEER**.
- The examples were chosen on GPT-2: Love − Hate at block 6 from `I think that you are` (+0.5 writes “a good person”),
  Happy − Sad at block 4 from `Today I feel`, and ` weddings` at block 4 from `I went up to my friend and said`
  (+0.5 writes “the best wedding ever”).
- The vector is about as long as the residual stream itself, so strengths of 2 and more turn the text into repeated
  words; the default largest strength is 1. Steering applies only to runs started from this tab.

### Finding a direction

The **Find a direction** tab builds a direction from two groups of sentences instead of two words (the difference of
means). Type one sentence per line in groups A and B (or pick an example: positive / negative, past / present,
question / statement, English / French) and press **▶ Find the direction**. Every sentence runs once; at every block
boundary its row of the residual stream (its last token, or the average of its tokens) is taken, and the direction is
mean(A) − mean(B).

- **How well each boundary separates the groups**: the separation score (gap between the groups' average
  projections ÷ their spread, like Cohen's d) and the held-out accuracy (each sentence left out in turn and judged by
  the direction of the others). ★ marks the best boundary the Steering tab can use.
- A 2D strip and a 3D view show the sentences along the direction (left to right; the other two axes are the main
  directions of the rest), with an arrow from B's centre to A's. ◀ ▶ steps through the boundaries.
- **Try a new sentence** shows on which side a sentence that is in neither group falls: the direction works as a
  simple classifier.
- **Steer with this direction →** opens the Steering tab with it (at its block) in place of A − B; **Draw it over the
  trajectory →** draws it as an arrow on the Residual trajectory tab and colours the points by their side.

### Studies with a 3D view

Six more tabs run well-known interpretability studies on the loaded model. Each shows exact numbers (heat maps,
tables) and a 3D view of the same numbers; picking something in one picks it in the other.

- **Logit attribution** (direct logit attribution, Elhage et al., 2021): one run of the prompt; the answer's logit
  (or answer − other answer) is split into the share each head and each MLP wrote directly. The 3D view stands one
  bar per head on a blocks × heads floor, with the running total as a line. **Switch this head off and compare →**
  opens the first tab with that head off.
- **Induction heads** (Olsson et al., 2022): a random token sequence is fed twice. Heads that look from each token of
  the second copy to the token after its first occurrence get a high induction score, and the loss drops in the
  second copy. The 3D view draws the strongest attention as arcs over the two copies. **Run again with this head off**
  shows how much the loss rises.
- **Input importance** (occlusion): each prompt token is replaced by a space or removed, one at a time, and the change
  in the answer's probability is measured, plus how much the residual stream changes at every block (a 3D surface).
- **Residual trajectory**: the residual stream of the last token (or every token) is projected onto its three main
  directions (PCA) and drawn as a path through the blocks; the logit lens (nostalgebraist, 2020) shows the top token
  at each block. A second prompt B draws a second path to compare.
- **Factual recall** (causal tracing, Meng et al., 2022): noise on the subject of a fact ("Bill Gates was the founder
  of" → " Microsoft") makes the model forget it; then one place at a time (a block's output, MLP or attention, at one
  token) is put back from the clean run. A tokens × blocks map and a 3D terrain show where the answer comes back.
- **Position**: the same word at several positions (how its vector changes from block to block), the same words in
  two orders ("Mary gave John a book" / "John gave Mary a book"), and in 3D how the model stores positions: GPT-2's
  learned position embeddings wind into a helix; SmolLM2 turns pairs of dimensions by the position (RoPE).
- **Tokenization**: several ways of writing the same thing (2 + 3 = / 2+3= / two plus three is, a space at the end,
  upper case, other languages), one per line: their tokens, the top next tokens and an answer's probability, and a
  characters / UTF-8 bytes / tokens view. A text can also be fed cut the unusual way (one token per character or
  byte, or at | marks) to see whether the model still predicts the same next token.
- **Sampling**: the same prompt generated many times (one seed per run) with up to three sampling settings: how
  often each first token is drawn compared with its probability, the different texts and distinct-2, a temperature
  slider, and a 3D tree of where the runs branch apart.
- **Distillation** (knowledge distillation, level 1): the loaded model is the teacher, read once on a prompt; its K
  most likely next tokens become the candidates. Student A learns only the teacher's top-1, student B the teacher's
  whole distribution inside the candidates (distillation temperature T, separate from the generation temperature).
  Update them 1, 10 or 100 times or automatically and watch the bars and the KL curves: A is closer at first, then
  bets everything on one token, while B keeps the runners-up. Then add A's top word
  or a word drawn by B's probabilities to the text and go on, word by word, to the end of the sentence.
  The students copy one input at a time, not other sentences.

Nothing in these tabs changes the model; the results are kept while the model stays loaded.

### Knock out each head, and the attention sink

- **Knock out each head**: instead of picking parts by hand, every head, every block's whole attention and every MLP
  is switched off in turn (GPT-2 small: 144 + 24 = 168 runs of the prompt, SmolLM2: 270 + 60 = 330), and the change
  of the answer's probability (or of the logit difference with a second answer) is drawn as a blocks × heads map, a
  ranked list and a 3D head tower. **Set to 0** removes the part; **Set to its mean** replaces it by its average over
  the prompt, which breaks the model less. **Compare with logit attribution** puts each part's direct share next to
  its total effect: a big gap means the part works through later blocks. Click a part, then **Switch this part off
  and compare texts →** to see the generated text without it.
- **Attention sink** (Xiao et al., 2023): many heads park their attention on the first token when they have nothing
  to look at. A blocks × heads map shows each head's mean attention on the first token (click a head to see its
  attention); the prompt then runs again with `<|endoftext|>` in front and with the first token hidden from every
  head, and the answer's probability is compared. A table shows how long the first token's vector grows at each
  block compared with the other tokens. 2D only.

### Tracking one token, and holding a result to compare

- **Track one token**: in the comparisons of **Switch off or scale parts** and **Steering**, press ⌖ next to a token
  in the top-5 table, or type one (`␣Tokyo` with its leading space, or `#11790` by id). A table then shows, at every
  position, its probability and its rank over the whole vocabulary in both runs, even far outside the top 5
  (“<0.01%” is not zero; the rank tells how far down it is). The **Analysis → Logit lens** has the same box: it shows
  the token's probability and rank at every depth for the column picked, and its rank in every cell.
- **Hold this result** keeps one comparison in memory (not saved). The next result then shows, for the position
  picked, the same token's probability in the held result and now, and the change in points; a yellow mark on the bars
  shows the held value. It says so when the input text differs, and it is released when another model is loaded.

### Saving results for Excel (CSV)

At the right end of the tab row, **Save CSV** saves the last result of the tab shown, and **Copy table** copies it
as a table to paste into Excel or Google Sheets. The file has four blocks: **[1] Input** (prompt, tokens, settings),
**[2] What was changed** (parts and factors, the steering direction, the patching direction, …), **[3] Output**
(the unmodified and changed outputs, or the top next tokens) and **[4] Inside the model** (long tables, one value
per row: per token, per head, per block × position, …), ready for filters and pivot tables.
**Save log** saves the experiment log: one row per finished run (date, model, experiment, prompt, change, both
outputs, main result), to compare many runs in one sheet. Files are UTF-8 with a byte order mark, so Excel opens
non-English text correctly; probabilities are written as 0 – 1, and the button next to **Copy table**,
**Copy conditions**, copies the conditions of the result shown as text (`key: value` per line, English keys: version
and commit, model, prompt format, compute device, experiment, settings and what was changed; untick
**with input text** to leave the prompt out). On the Steering tab, the row also shows how much of the result the CSV
holds (**Generated 5/5 · detailed 2/4**) with **Compute the rest**.

## Definitions next to values, and recording mode

A small **ⓘ** next to several values (answer restored, KL, logits, cosine, vector length, attention weight, value
share, temperature) shows a one-line definition; a click opens the full definition in the help
(screen specification 0-6). **Recording** in the top bar (or **Alt+R**) hides the machine meters, the version line
and the small grey helper text for lessons and screen recordings; its ▾ menu can also turn off hover tooltips and show
the main numbers larger. Results and settings do not change.

## Run conditions: what differs from the defaults

The top bar always says **Defaults** or **Changed (N)** for the loaded model. A click lists every condition that differs
(default, value now, and whether it affects every run or only the Experiment page), and one button puts them all back.
When the app starts with settings restored from the last visit, a short notice says so. The prompt, the experiment log,
other models, display settings and the CPU / GPU choice are not counted and not reset.

## Context window gauge

A bar right under the top bar on every page shows how full the model's context window is (GPT-2 reads at most 1,024 tokens, SmolLM2 8,192): the system message in purple, the prompt in blue, the generated tokens in green, and a hatched part for the tokens the run may still write (up to Max output tokens). It turns amber at 80 % and red at 95 %. On Home it previews the next run, and warns if the prompt alone does not fit. **Reset** empties the context: it discards the current run (text, KV cache and steps) and keeps the prompt on Home.

## Debug status bar

Every page shows a bar under the menu with the text so far (one chip per token, the token being processed outlined; the chat model's system message is folded into one chip) and step buttons. Where the debugger is stopped (`Token #3/20 · Block 5 · Softmax · op 53/149`) is shown in a status bar at the bottom right of the window, and the running version (`v1.0.0 · branch · @ commit · date`) at the bottom left. Next to the version, the last three actions are shown, newest first, with the time and page (`🖱 15:42:07 Experiment › “▶ Compare” ← 15:41:55 Experiment › Max output tokens → 12 ← …`), so a screenshot also tells what was just done. Hover it for the last 10; every action is also written to the log. While a run exists, a second line shows the settings it was started with (`⚙ Max output tokens 40 · Temperature 0 · Top-k 40 · Top-p 0.95 · Seed 42`). Click a token or the position to open the Debugger.

## Auto step

**⟳ Auto** (top bar), **⟳ Auto step (1s)** (Debugger toolbar) or the **A** key presses Step into once a second, so you
can watch the model work without holding a key. While it runs, the window has an orange frame and the top bar shows an
**AUTO** badge with a tick bar and **■ Stop**. It stops at a breakpoint, at the end of the run, or when you press any
other step command, Esc or A.

## Editing a formula

![Editing a formula: GPT-2 at Block 5 › GELU activation, with ✎ Edit formula open and `max(u, 0)` typed in place of `gelu(u)` for all blocks](docs/images/17-debugger-formula-edit.png)

In the Debugger, **✎ Edit formula** (right of the formula) lets you rewrite an op and see how the model changes: pick a
variant (GELU → ReLU, no residual, softmax temperature 2, no ÷√d, no position embedding and so on) or write the right-hand
side yourself, such as `max(u, 0)` or `x + 0.5*m`. Formulas work on one value at a time, so the shape never changes; they
may use the op's inputs by name, numbers, `+ - * / ^`, brackets and a fixed list of functions. Other characters cannot be
typed, and mistakes are shown with their position before anything runs (the app reads the formula itself, no JavaScript is
run). **Apply** runs the same prompt again from the first token with the edit, in one block or all blocks. The unedited
model runs next to it on the same tokens, so every op can be shown as Edited, Original or their Difference, the call stack
marks how far the change spreads, and a banner shows both generated texts. **↺ Back to the original formula** undoes it. Some variants have sliders (position × α, ÷ c instead of ÷√d, α·x + β·F on the residual adds). It changes only this run’s calculation, not the weights: it is not a model retrained with the new formula. An edited run shows **✎ Modified** in the bottom status bar, is always computed on the CPU (also when GPU is picked), and the Experiment page keeps the original formulas. Up to six edits can be on at the same time (an edit of all blocks counts as one): the **Modified formulas** list above the Debugger shows each one (op, where, original → edited formula) with ON/OFF, ✎ (change the formula) and ✕ (delete). A switched-off edit keeps its formula, so it comes back without typing it again; changes are marked *not applied yet* until **▶ Apply and run from the start**, and **↺ Switch all off and run** goes back to the original formulas. A seventh edit, or a second edit of the same op in an overlapping place (for example all blocks and block 5), is refused with the reason.

**Two ways to apply:** **▶ Apply and run from the start** runs the same prompt again from the first token with the edits. **▶ Apply from here** keeps the run you are stepping through: every op computed from then on uses the new formulas (an op already passed in this token uses them from the next token). The steps already computed, and the keys and values cached for earlier tokens, keep the formulas they were computed with, so the result can differ from a run from the start; the list says from which token and op each change applies. On the GPU, the token being computed keeps the GPU's results and the change starts at the next token, on the CPU.

![Six edits on at the same time: the Modified formulas list shows 6 / 6 ON in two columns, with the edited and original generated texts below it](docs/images/18-debugger-formula-six.png)

## Breakpoints

![GPT-2 stopped at a breakpoint: the red dot on Block 9 › Softmax, the BP 1 tag on Block 9, ▶ on the op, and its attention map and exact values](docs/images/16-debugger-breakpoint.png)

<sub>GPT-2 stopped at a breakpoint: the red dot on Block 9 › Softmax, the BP 1 tag on Block 9, ▶ on the op, and its attention map and exact values</sub>

Breakpoints work as in a program debugger. Start a run first (for example **Step from the start** on Home), then:

1. **Set a breakpoint** in the Debugger's tree on the left: click the dot (●) to the left of an op. A red dot is a breakpoint; click it again to remove it. The dot on a block's own row stops at that block's first op. Under the tree, **Break on op in every block** sets a breakpoint on one op (for example Softmax) in every block at once. A block that holds breakpoints shows a **BP N** tag (N = how many), so you can find it even when the block is folded.
2. **Run to it**: press **▶ Continue** or **F8** (or, for a new run, **Run to breakpoint** on Home). The model computes op after op without stopping until it reaches a breakpoint.
3. **It stops there**: the tree marks the op with ▶; the middle panel shows that op's tensor (attention maps for attention ops), the watch panel its exact values, and the status bar the position, for example `Token #3/20 · Block 5 · Softmax · op 53/149`. Every other page (Network, 2D, 3D, Weights, Analysis) shows the same moment. From there, step with → ↓ ↑, or press **F8** again to run to the next breakpoint (the same op is hit again for the next token). Auto step also stops at breakpoints.

Breakpoints stay when you start a new run from Home.

## Debugger keys

| Key | Action |
| --- | --- |
| → or F11 | Step into (one op) |
| ↓ or F10 | Step over (finish the current block) |
| ↑ or Shift+F11 | Step out (run until the token is sampled) |
| ← | Back one op (within the current token) |
| N | Next token |
| F8 | Continue to the next breakpoint |
| Esc | Pause |
| A | Auto step on / off (Step into every second) |

The keys work on the Debugger, Network, 2D, 3D, Weights and Analysis pages, so those views update as you step.
On the Weights page, **Follow debugger** (on by default) shows the weight matrix used by the current op; it switches only after stepping pauses for 0.2 s, so holding a key does not redraw large matrices.

## Logs

- In the app: **Logs** page (filter, copy, download). Record level `info` by default, `debug` adds every op and command.
- On disk while `npm start` runs: `logs/app-YYYY-MM-DD.log` (browser log lines are sent to the app's local server).
- Model download: `logs/download-model.log`.

## How it works

- `src/engine/models.ts` lists the models; `src/engine/weights.ts` reads their files (local file → browser cache → Hugging Face). `src/engine/integrity.ts` checks them against `src/engine/modelManifest.json`.
- `src/engine/tokenizer.ts` switches the tokenizer with the model: GPT-2's byte-level BPE (via `js-tiktoken`), or
  `src/engine/bpe.ts`, which reads SmolLM2's `tokenizer.json` (digits split one by one, then byte-level BPE).
- `src/engine/model.ts` has the shared math and GPT-2's forward pass, `src/engine/llama.ts` SmolLM2's. Both are generators that yield after every op.
  Rows of earlier tokens are kept, so each new token computes only its own row while every step still
  shows the full `[tokens, dims]` tensor.
  The UI shows this cache: in the Debugger, rows reused from earlier tokens are grey and a green line marks
  the rows computed in this pass; the Analysis logit lens marks columns NEW or CACHED and only scores new columns.
- `src/engine/session.ts` is the debugger: history for stepping back, breakpoints, step over/out.
- `src/engine/attn2d.ts`, `kv3d.ts` and `filter3d.ts` prepare the data of the 2D, 3D and Filter views; the 3D scenes are in `src/ui/three/` (three.js).
- `src/ui/i18n/` holds the screen text: one dictionary per language (`en.tsx`, `es.tsx`, `zh.tsx`, `ja.tsx`). The other
  languages are typed against English, so a missing or extra key fails the type check, and `tests/i18n.ts` checks them too.
- `src/engine/ablation.ts` holds the parts switched off for a run; the forward passes read it. `src/engine/compare.ts` runs
  the Experiment page's comparison (both generations, then the text read in one pass), in slices so the page stays responsive.
- `src/engine/direction.ts` builds a direction from two groups of sentences (difference of means) at every block boundary, with its separation scores and the test of a new sentence.
- `src/engine/steering.ts` builds the steering vector, runs the strength sweep and scores each position against strength 0.
- `src/engine/gpu/` runs the forward pass of both models on the GPU (WebGPU): WGSL shaders for each op (`kernels.ts`), a pass that computes a whole token and copies every intermediate result back (`run.ts`, with the GPT-2 and Llama passes in `gpt2.ts` and `llama.ts`), so the generators above yield the same ops from them, and the CPU/GPU comparison of the Settings page (`check.ts`).

## Checking the numbers against PyTorch

```bash
pip install torch transformers safetensors tokenizers
python scripts/reference.py                    # real GPT-2 (needs public/models/gpt2/model.safetensors)
python scripts/reference.py --model smollm2    # real SmolLM2-135M-Instruct, its tokenizer and chat template (needs public/models/smollm2-135m-instruct/)
npm test
```

Add `--random` to either command to use random weights of the same architecture (no download needed).
`npm test` also checks the tokenizer.json reader against the Hugging Face `tokenizers` library with a small tokenizer
that has SmolLM2's settings (`tests/data/tiny-tokenizer.json`, made by `scripts/tokenizer_fixture.py`).
CI runs all of it with the real weights of both models.
The logits with parts switched off (some heads, a whole attention output and an MLP) are checked against
PyTorch hooks that do the same; with the real GPT-2, also the probability of ` Mary` in the Experiment page's example.
Every block's output, the attention probabilities and the logits must match Hugging Face
`transformers` to within 1e-4 of the largest value (they typically agree to about 1e-6).
GitHub Actions runs this check with the real GPT-2 weights on every push that changes the code (`.github/workflows/ci.yml`; changes to documentation only skip it).

## About this project

This is a personal project, made to help understand the basics of how an LLM works inside.
Because it is a personal project, I don't accept pull requests. Questions, ideas and stories about how you use it are welcome in [Discussions](https://github.com/Daisuke-US/llm-visual-step-debugger/discussions). Please report bugs and feature requests as Issues. Replies may take a while. See [CONTRIBUTING.md](CONTRIBUTING.md). If you want to change it, you may fork and modify it for noncommercial purposes under the [PolyForm Noncommercial License 1.0.0](LICENSE).

This is an entirely personal project. It is not affiliated with, endorsed by, or made on behalf of any company or other organization, including the author's employer.

### Using it at a school, university or lab?

If you use this tool in a class, a course, a school, a university or a research lab, I would be very happy to hear the name of the institution (and the country). Please tell me in an Issue. Only the name and the country are needed. With your permission, I may mention it in general terms, for example "used at universities in the US, Europe and Australia".

## How to cite

If you use this tool in teaching or research, or write about how it was built, please cite the paper
[Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents](paper/building-an-llm-visual-step-debugger-with-claude-and-codex.md) (Version 1.0, 2026-12-23, [PDF](paper/building-an-llm-visual-step-debugger-with-claude-and-codex.pdf), DOI [10.5281/zenodo.25491369](https://doi.org/10.5281/zenodo.25491369)).
The **Cite this repository** button on the right of the repository page gives the same reference in APA and BibTeX.
To name the software itself as well, use its own DOI [10.5281/zenodo.25567082](https://doi.org/10.5281/zenodo.25567082) (all versions; Zenodo also gives each release its own DOI).

```bibtex
@techreport{daisuke2026stepdebugger,
  author      = {Daisuke U.},
  title       = {{Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents}},
  institution = {Zenodo},
  type        = {Case report},
  number      = {Version 1.0},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.25491369},
  url         = {https://doi.org/10.5281/zenodo.25491369}
}
```

## License and credits

The code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE). In short: you may use, study, modify and share it for any noncommercial purpose (personal use, learning, teaching, research, hobby projects, charities and educational institutions), but you may not sell it or use it for commercial purposes. Anyone who passes it on must include the license text (or its URL) and the `Required Notice:` line in the LICENSE file. This is a source-available license, not an OSI-approved open-source license. Commercial licensing and the transfer of rights are planned to be announced from April 2027. Please check back then.

The paper in [paper/](paper/) (text and figures) is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the photographs credited in its Appendix C keep their own terms.

**Content creators welcome.** You may use this tool to make videos, courses, articles and talks, including monetized ones (YouTube, Udemy, etc.), as long as you credit the project and link to this repository. This does not permit selling, redistributing or hosting the software itself.

**Research at companies (additional permission).** You may use this tool, and change it, for research inside a company or other for-profit organization, and you may publish and present that research (papers, conference talks, posters, technical reports and similar), including describing the tool and showing screenshots and figures made with it, as long as you credit the project and link to this repository (or cite the paper). This does not permit selling, redistributing or hosting the software, building it into a product or service, or using it to serve customers. The same permission is written at the top of the [LICENSE](LICENSE) file.

Third-party libraries (React, three.js, js-tiktoken and others, all MIT) keep their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (English only) for the full list of libraries, models and fonts with their licenses.

The model weights are not part of this repository or of the online version. The browser downloads them from Hugging Face,
and they keep their own licenses:

| Model | Source | License |
| --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | [MIT](https://github.com/openai/gpt-2/blob/master/LICENSE) |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | [Apache 2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |

This is an independent learning tool. It is not affiliated with or endorsed by OpenAI or Hugging Face.
The models are small and can produce text that is wrong, odd or offensive; the output does not reflect the views of the author.
