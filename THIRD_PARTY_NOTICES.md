# Third-party notices

LLM Step Debugger itself is released under the [PolyForm Noncommercial License 1.0.0](LICENSE).
It uses the third-party software, models and fonts below, which keep their own licenses.
This file lists them with their licenses and sources. Versions are the ones pinned in `package-lock.json`.

## Libraries that ship in the built app

| Package | Version | License | Source |
| --- | --- | --- | --- |
| react | 19.2.0 | MIT | https://github.com/facebook/react |
| react-dom | 19.2.0 | MIT | https://github.com/facebook/react |
| scheduler (used by react-dom) | 0.27.0 | MIT | https://github.com/facebook/react |
| three | 0.187.0 | MIT | https://github.com/mrdoob/three.js |
| js-tiktoken | 1.0.21 | MIT | https://github.com/dqbd/tiktoken |
| base64-js (used by js-tiktoken) | 1.5.1 | MIT | https://github.com/beatgammit/base64-js |

The MIT License requires that the copyright notice and permission notice of each package stay with copies of it.
Each package's own `LICENSE` file is included in its `node_modules/<package>/` folder after `npm install`.

## Model weights (not redistributed)

The weights are **not** part of this repository or of the online version. The app downloads them from Hugging Face
(huggingface.co) when a model is first used, or reads files that you saved yourself with `npm run download-model`.
They keep their own licenses.

| Model | License | Source |
| --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | MIT | https://huggingface.co/openai-community/gpt2 · https://github.com/openai/gpt-2/blob/master/LICENSE |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | Apache License 2.0 | https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct |

The GPT-2 tokenizer ranks come from the `js-tiktoken` package listed above.

## Fonts (not bundled)

The page loads these fonts from Google Fonts at run time. They are not included in this repository.
Both are licensed under the SIL Open Font License 1.1.

| Font | License | Source |
| --- | --- | --- |
| Figtree | SIL OFL 1.1 | https://fonts.google.com/specimen/Figtree |
| JetBrains Mono | SIL OFL 1.1 | https://fonts.google.com/specimen/JetBrains+Mono |

## Development tools (not shipped)

The build and test tools in `devDependencies` (Vite, TypeScript, tsx, the React plugin, type definitions and their
dependencies) are used only to build and test the app and are not part of the built app. They are licensed under
MIT, ISC, Apache-2.0 and BSD-3-Clause, plus CC-BY-4.0 for the `caniuse-lite` data. The verification script
`scripts/reference.py` uses PyTorch and Hugging Face Transformers when you run it yourself; they are not included here.

## Trademarks

This is an independent learning tool. It is not affiliated with or endorsed by OpenAI, Hugging Face, Meta or Google.
