# Changelog

All notable changes to LLM Visual Step Debugger are listed here, newest first.
Each version is also published as a [GitHub Release](https://github.com/Daisuke-US/llm-visual-step-debugger/releases).

## v1.1.0 — 2026-12-31

New experiments on formulas and on how a small model learns from a big one, formula edits in the middle of a run, a safety check of the model files, and the Experiment page's main comparisons on the GPU.

### Debugger

- **Apply from here**: formula edits can now take effect in the middle of a run. Everything computed from then on uses the new formulas; the steps already computed keep the old ones. Before, an edit always needed a run from the start.
- An edit can cover one block, all blocks or a list such as `0-3, 7`; edits of the attention scores and Softmax can be limited to some query heads.
- When a preset's label and its formula do not match (**Temperature 0.5** puts `s * 2`), the page now says why.
- Formulas in the edit list are typeset (fractions, roots, superscripts), and the status bar says whether the edits are used on the page you are on.
- More height for the current operation: three rows of tokens, and **Answer so far** and an unused **Modified formulas** list are folded to one line.

### Experiment

Two new tabs, so there are now sixteen in seven groups:

- **What if (formulas)**: compare the model with changed formulas to the original on the same text: the generated texts, KL divergence, entropy, the rank of each token, and how far the values inside the model move. Sweep one number of a formula over up to 20 values. Export the result as JSON and CSV for analysis.
- **Distillation**: the loaded model is the teacher and two tiny students (one score per candidate token) learn its next-token prediction, one from the top answer only and one from the whole distribution. Then add a student's word to the text and go on, word by word, to the end of the sentence.

On the existing tabs:

- **Track one token** (Switch off or scale parts, Steering, and Analysis → Logit lens): the probability and rank of any token at every position or depth, even far outside the top 5.
- **Hold this result**: keep one comparison and see the next one against it.
- **Copy conditions**: copy the version, model, settings and changes behind a result as text.
- Steering shows how much of the result the CSV holds, and **Compute the rest** fills in what is missing.
- **Switch off or scale parts** and **Add a direction (steering)** now run on the GPU when it is picked on Settings, and so does the unmodified run that the Debugger compares with.

### Model files

- **Safety check**: downloads come from a fixed version on Hugging Face, and the size and SHA-256 of every file are compared with the published ones each time it is read. Files with hidden, extra or missing data, or with NaN or infinite values, are refused.
- Home marks each model as **Verified**, **Unregistered** or **Blocked**, and Settings shows the result for each file. If you open a file of your own that is not one of the published ones, the app asks before using it.
- `npm run download-model` also checks the files that are already there, and replaces a file that does not match only with `--replace`.
- Models already downloaded with v1.0.0 are checked and kept; nothing needs to be downloaded again.

### Across the app

- **Defaults** or **Changed (N)** in the top bar: one list of every setting that differs from its default, and one button to put them all back. A short notice at start-up says when settings from the last visit are in use.
- **ⓘ** next to measures such as KL, logits, cosine and temperature: a one-line definition, with the full one in the help.
- **Recording** (Alt+R): hides the meters, the version line and small helper texts for lessons and screen recordings.

### Fixes

- **Weights**: the colours and the ± range now follow the matrix you pick. Before, they kept the scale of the first matrix shown. In narrow windows and split view, the heatmap no longer covers the distribution and the value table.
- **Network**: the Sampling row no longer prints its label over its description.

### Documentation

- The README opens with a split-view screenshot, and the README, manual and screen specification cover the new features in all four languages.
- [Discussions](https://github.com/Daisuke-US/llm-visual-step-debugger/discussions) are open for questions and ideas; bugs and feature requests still go to Issues.
- The software has its own DOI, [10.5281/zenodo.25567082](https://doi.org/10.5281/zenodo.25567082) (all versions).

## v1.0.0 — 2026-12-23

The first public release. Everything below is new.

### Models

- **GPT-2 small** (124M, 12 blocks, 149 ops per token) and **SmolLM2-135M-Instruct** (135M, Llama architecture with RMSNorm, RoPE, grouped-query attention and SwiGLU, 30 blocks, 395 ops per token).
- The forward pass of both models is written in TypeScript and runs entirely in the browser with the real weights, so every intermediate value and every weight can be inspected. Results are checked against PyTorch / Hugging Face `transformers` (to within 1e-4 of the largest value).
- SmolLM2-135M-Instruct: system and user messages are wrapped in its chat template (ChatML); `<|im_start|>` / `<|im_end|>` are shown as special tokens and generation stops at `<|im_end|>`.
- Weights are loaded from local files (`npm run download-model`), from the browser cache, or from Hugging Face (with a confirmation that says how much will be downloaded). A `model.safetensors` file can also be opened from Home.

### Pages

- **Home**: model picker with a part-by-part comparison of the two models, prompt with live tokenization coloured by role and token counts, generation settings (max output tokens, temperature, top-k, top-p, repetition penalty, seed) kept inside the range each model can use, three ways to start (**Step from the start**, **Run to breakpoint**, **Generate all**) and a read-only **Output** box.
- **Debugger**: step through every op of every token. Op tree with breakpoints (and **Break on op in every block**), the current op's tensor, attention maps, watch panel with exact values, timeline, next-token candidates with a draw bar showing where the random draw lands, **Where you are** mini network, and the KV cache shown as reused (grey) and new rows. Step into / over / out, back one op, next token, continue (F8), auto step.
- **Editing a formula** (Debugger): rewrite an op with a preset (for example GELU → ReLU, no residual, softmax temperature) or your own formula, checked strictly before it runs; up to six edits at a time, with the unedited model running alongside for Edited / Original / Difference views. Edits apply from the first token and always run on the CPU.
- **Network**: the whole architecture with parameter counts and the current op highlighted; inside attention, Scores → Softmax → Attention × Value.
- **2D**: attention as **Arcs**, **Heatmap** and **Text**, synced with the debugger step.
- **3D**: **Attention terrace** (every head of a block, with **Show calculation** for one weight), **KV spiral** (one head, step by step), **Filter** (one token's whole forward pass as a dripper, the next token a drop falling into the cup, with its route through the blocks and several follow-camera modes) and **Neural net** (the network as a tower with every MLP neuron; pin neurons, switch them off, compare prompts, Most active neurons card). Every 3D view uses left-drag to move and right-drag to turn.
- **Weights**: all parameter tensors (148 for GPT-2, 272 for SmolLM2) as heatmaps with zoom to single values, distributions and value tables; follows the debugger.
- **Analysis**: logit lens, all attention heads of a block, most active MLP neurons.
- **Experiment**: fourteen tabs in five groups, each a classic interpretability method run on the loaded model:
  - Switch off or scale parts (heads, attention, MLP) and compare with the unmodified model; **Knock out each head**; **Swap in values (patching)**.
  - **Add a direction (steering)** and **Find a direction** (difference of means between two groups of sentences).
  - Studies with a 3D view: **Logit attribution**, **Induction heads**, **Input importance**, **Residual trajectory**, **Factual recall**, **Position**; plus **Attention sink** (2D).
  - **Tokenization** and **Sampling**.
  - Every result can be saved as CSV for Excel (UTF-8 with BOM) or copied as a table, and an experiment log collects one row per run.
- **Logs**: the app's log with filter, copy, download and record level; written to `logs/` when running locally.
- **Settings**: screen language, compute device (CPU or GPU), where each model was read from, browser storage used and cache removal.

### Across the app

- **Screen languages**: English, Spanish, Simplified Chinese and Japanese, switchable at any time without losing the run.
- **GPU (WebGPU)**, optional: both models can run on the graphics card (tested on AMD Radeon 680M, AMD Radeon 8060S and NVIDIA GeForce GTX 1050 Ti), with a CPU/GPU comparison check and automatic fallback to the CPU.
- **Several pages at once**: open a page in a new window (for example on a second monitor) or use the split view inside one window.
- **In-app help** (? or F1): what each screen shows, search, installing, and About with the license.
- **Context window gauge** on every page, **debug status bar** with the tokens so far and step buttons, and a **bottom status bar** with the version, the last actions and the run's settings.

### Documentation

- README in English, Spanish, Simplified Chinese and Japanese.
- Setup guide and user manual for Windows 11 (`docs/MANUAL*.md`) and the full screen specification (`docs/WindowDetail*.md`) in the same four languages.
- Study guide (`docs/StudyGuide.md`).
- A paper on how the app was built with Claude and Codex agents (`paper/`).

### License

- [PolyForm Noncommercial License 1.0.0](LICENSE). Model weights are downloaded from Hugging Face and keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Additional permissions: content creators may use the tool for monetized videos, courses, articles and talks; companies may use and change it for internal research and publish and present that research (see the top of [LICENSE](LICENSE)).
