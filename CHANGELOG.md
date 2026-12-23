# Changelog

All notable changes to LLM Visual Step Debugger are listed here, newest first.
Each version is also published as a [GitHub Release](https://github.com/Daisuke-US/llm-visual-step-debugger/releases).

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
