# LLM Visual Step Debugger user manual (Windows 11)

**English** · [Español](MANUAL.es.md) · [简体中文](MANUAL.zh-CN.md) · [日本語](MANUAL.ja.md)

This app shows how GPT-2 small or SmolLM2-135M-Instruct writes text one token at a time, and lets you pause the browser at every single operation. You switch between the two models on the Home page.
This manual explains how to get the app running on a Windows 11 PC that has nothing installed yet.

- Time needed: about 30 minutes (depends on your download speed)
- Free disk space needed: about 2 GB (GPT-2 548 MB + SmolLM2 269 MB + libraries about 300 MB + headroom); 5 GB or more recommended
- Memory (RAM): 8 GB works if you close other apps; 16 GB or more is comfortable (see below)
- Screen language: English by default; Spanish, Simplified Chinese and Japanese can be picked in the app (section 6-4). This manual gives the English names of buttons and pages.

---

## Two ways to run it

| | **On your own PC** (recommended) | **Online**: just open the link (not recommended) |
| --- | --- | --- |
| How | Get the code from GitHub, then `npm install`, `npm run download-model -- all`, `npm start` | Open https://daisuke-us.github.io/llm-visual-step-debugger/ in Chrome or Edge |
| You need | Git, Node.js 20 or newer, about 2 GB of free disk space (5 GB or more recommended), 8 GB of RAM or more (16 GB or more recommended) | Only Chrome or Edge on a PC (desktop or laptop) with 8 GB of RAM or more (16 GB or more recommended) and about 1 GB of free disk space for the browser's storage (3 GB or more recommended) |
| Model weights | Downloaded once by `npm run download-model` and saved as ordinary files | Downloaded from Hugging Face the first time each model is used (GPT-2 about 548 MB, SmolLM2 about 269 MB) |
| Where they are kept | In `public\models\` inside the project folder; the Settings page shows the full path | In the browser's own storage (Cache Storage). This is not a file you can see in Explorer; the Settings page shows the Hugging Face URL they came from |
| How long they stay | Until you delete the files | Across days, but they are lost when you clear the site's data, when the browser frees space because the disk is nearly full, or when you open the app in another browser. Then they are downloaded again |
| Log files on disk | Yes, in `logs\` | No (the Logs page only) |
| Phones and tablets | Not supported | **Never open it on a phone or tablet** |

> [!WARNING]
> **The online version downloads about 817 MB in total** (GPT-2 about 548 MB + SmolLM2 about 269 MB) into the browser's storage on your disk.
> If your disk has little free space, it can become full. Check your free space first. We do not recommend using the app online.
>
> **Never open it on a phone or tablet.** It would download about 817 MB, using a lot of mobile data and storage, and phones and tablets are not supported.

**We recommend getting the code from GitHub and running it on your own PC**: the large files are downloaded only once, you can see where they are, and problems are recorded in log files. We do not recommend the online version.

Both ways need Chrome or Edge on a desktop or laptop PC: the tab uses about 1–3 GB of memory. Phones and tablets are not supported.

**Memory (RAM) and speed**: 8 GB of RAM works, but close other apps first. On an 8 GB laptop (Intel Celeron N5100, Windows 11) the memory use of the whole PC peaked at about 7.7 GB. 16 GB or more is comfortable. On a low-end CPU, one generation can take from tens of seconds to about 2 minutes (GPT-2, 20 tokens: 129 s on the CPU, 31 s on the GPU on that laptop). Turning on the GPU (**Settings → Compute device → GPU (WebGPU)**) makes it about 4 times faster.

The rest of this manual is about running the app on your own PC.

---

## 1. Overview

| Step | What you do | Once / every time |
| --- | --- | --- |
| 2 | Install the required software (Git, Node.js) | Once |
| 3 | Get the code from GitHub | Once |
| 4 | Install the libraries | Once (and after updates) |
| 5 | Download the models (GPT-2, SmolLM2) | Once |
| 6 | Start the app | Every time |

Type the commands into **PowerShell**. Search for "PowerShell" in the Start menu and open it.
Paste the commands one line at a time and press Enter.

---

## 2. Install the required software

### 2-1. Git (the tool that gets code from GitHub)

Run this in PowerShell:

```powershell
winget install --id Git.Git -e
```

### 2-2. Node.js and npm (the tools that run the app)

**npm comes with Node.js.** Installing Node.js also installs npm, so you don't need to install npm separately.
npm is the command that downloads the libraries the app needs and starts the app.

```powershell
winget install --id OpenJS.NodeJS.LTS -e
```

### 2-3. Check

**Close PowerShell and open it again**, then run:

```powershell
git --version
node --version
npm --version
```

If all three print a version number (for example `git version 2.x.x`, `v22.x.x`, `10.x.x`), you're done. Node.js must be version 20 or newer.

#### A common error on Windows 11: "running scripts is disabled"

Many people who install Node.js on Windows 11 for the first time see a red error like the one below when they run `npm --version`. **Nothing is broken, and npm is installed correctly.**

![Running npm --version prints a red error saying npm.ps1 cannot be loaded because running scripts is disabled on this system](images/install-npm-scripts-disabled.png)

*(The screenshot is from Japanese Windows. In English the first line reads: `npm : File C:\Program Files\nodejs\npm.ps1 cannot be loaded because running scripts is disabled on this system.`)*

By default, Windows PowerShell does not run scripts (`.ps1` files). Typing `npm` in PowerShell runs a script called `npm.ps1`, so this setting blocks it.

**Fix (once)**

1. Run this in PowerShell (you don't need to open it as administrator):
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
2. If it asks you to confirm the "Execution Policy Change", type `Y` and press Enter (if it asks nothing, just go on).
3. Close PowerShell, open it again and run `npm --version` once more. If it prints a version number (for example `10.x.x`), it's fixed.

This is a standard Windows setting that applies only to the user who is signed in. Scripts created on your own PC can run, and scripts downloaded from the internet run only if their author has signed them. To undo it, run `Set-ExecutionPolicy -Scope CurrentUser Undefined`.

> If you'd rather not change the setting, type `npm.cmd` instead of `npm` (for example `npm.cmd --version`, `npm.cmd install`, `npm.cmd start`). Or open "Command Prompt" instead of PowerShell and run the same commands there.

**If only `npm --version` (or `node --version` too) fails**

| Message | Cause and fix |
| --- | --- |
| "The term 'npm' is not recognized as the name of a cmdlet…" | PowerShell hasn't picked up the new settings since the install. **Close every PowerShell window and open a new one.** If that doesn't help, **restart the PC** |
| Still not recognized after a restart | The Node.js install failed partway. Uninstall Node.js in Settings → Apps → Installed apps and repeat 2-2 |
| "npm.ps1 cannot be loaded because running scripts is disabled on this system" | npm is installed; a Windows safety setting is blocking it. Follow "A common error on Windows 11" above |

> To check, run `where.exe npm`. It shows where npm is (usually `C:\Program Files\nodejs\npm.cmd`). If it shows nothing, try rows 1 and 2 of the table above.

> If `winget` isn't available, open https://git-scm.com and https://nodejs.org in your browser,
> download the installers (for Node.js, the one marked "LTS") and follow the prompts. All the default settings are fine.

---

## 3. Get the code from GitHub

Create a work folder `C:\myprojects` and copy the code into it (this is called "cloning").

```powershell
mkdir C:\myprojects   # if the folder already exists you get an error; just carry on
cd C:\myprojects
git clone https://github.com/Daisuke-US/llm-visual-step-debugger.git
cd llm-visual-step-debugger
```

- When it finishes, you have a folder `C:\myprojects\llm-visual-step-debugger`. Everything from here on happens in this folder.
- If the repository is private, a **GitHub sign-in page** opens in your browser the first time. Sign in and allow access, and the clone continues.

---

## 4. Install the libraries

```powershell
cd C:\myprojects\llm-visual-step-debugger
npm install
```

It worked if a `node_modules` folder appears (this takes a few minutes).

> **If you see "…running scripts is disabled on this system"**
> Run this once, then run `npm install` again.
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

---

## 5. Download the models

The app can use two real models. You switch between them with the cards on the Home page.

| Model | Size | Files | Notes |
| --- | --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | 124M parameters | `model.safetensors` (about 548 MB) | Classic design, 12 blocks |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | 135M parameters | `model.safetensors` (about 269 MB), `config.json`, `tokenizer.json` | Modern Llama-style design (RoPE, RMSNorm, SwiGLU, GQA), 30 blocks. Fine-tuned for chat, so it answers questions |

### Option A: download with a command (recommended)

```powershell
npm run download-model                # GPT-2
npm run download-model -- smollm2     # SmolLM2-135M-Instruct
npm run download-model -- all         # both
```

The files are saved here:

```
C:\myprojects\llm-visual-step-debugger\public\models\gpt2\model.safetensors
C:\myprojects\llm-visual-step-debugger\public\models\smollm2-135m-instruct\ (model.safetensors, config.json, tokenizer.json)
```

Option A checks the SHA-256 of every file, including files that are already there. If a file is not the published one, it stops and leaves the file as it is; add `--replace` to download it again (for example `npm run download-model -- gpt2 --replace`). The app makes the same check when it loads a model.

### Option B: download by hand in the browser

If option A doesn't work, open this URL in your browser, save the file, and put it in the same place as above
(the `public\models\gpt2\` folder; create it if it doesn't exist), named `model.safetensors`.

```
https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors?download=true
```

For SmolLM2, put these three files, with the same names, in `public\models\smollm2-135m-instruct\`:

```
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors?download=true
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json?download=true
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json?download=true
```

### Option C: don't download anything

Even without the files, the app downloads the model from Hugging Face the first time it starts and keeps it in the browser.
If you clear the browser's data, though, it has to download again, so option A is recommended.

### The folder after the download

```
C:\myprojects\llm-visual-step-debugger\
├─ public\
│  └─ models\
│     ├─ gpt2\
│     │  └─ model.safetensors   ← GPT-2 (548 MB)
│     └─ smollm2-135m-instruct\
│        ├─ model.safetensors   ← SmolLM2 (269 MB)
│        ├─ config.json
│        └─ tokenizer.json
├─ logs\                         ← logs (created automatically)
├─ src\                          ← the app's code
├─ scripts\                      ← download and verification scripts
├─ docs\                         ← this manual
└─ package.json
```

`public\models` and `logs` are never uploaded to GitHub (they hold large files and your own records).

---

## 6. Start the app

```powershell
cd C:\myprojects\llm-visual-step-debugger
npm start
```

First the app is built (a few seconds; the window shows `✓ built in …`). Then your browser (Chrome or Edge) opens automatically at `http://localhost:5173`.
If it doesn't, type `http://localhost:5173` into the browser's address bar.

- The model loaded correctly if the top right of the window shows `GPT-2 small · 124.4M params · local file (public/models)`.
- To use SmolLM2, click the **SmolLM2-135M-Instruct** card under "Model" on the Home page. The switch is done when the top right shows `SmolLM2-135M-Instruct · 134.5M params · …`.
  - Switching discards the current run (the text generated so far and the breakpoints).
  - The app remembers the model you picked and loads it again next time.
  - The previous model is released from memory (it stays in the browser cache, so switching back is quick).
  - SmolLM2 has 30 blocks, so each token takes 395 ops (GPT-2 takes 149). Stepping one block at a time with `↓` (step over) makes it easier to follow.
  - The "GPT-2 vs SmolLM2-Instruct" table on the right of the Home page summarizes how the two models differ. In the block diagram on the Network page, the purple boxes are the parts GPT-2 doesn't have (RMSNorm, RoPE, SwiGLU).
  - SmolLM2-Instruct is a chat model. Type a question in English into **User** in the Prompt box (for example `What is the capital of France?`).
    - The box is empty at first (the grey text is only an example). The Start buttons can't be pressed until you type something.
    - What you typed stays when you switch models.
    - The question is wrapped in a "chat template" before it reaches the model. In the Tokenization preview you can see the special tokens (`<|im_start|>`, `<|im_end|>`) in purple boxes, and the system and user parts in different colours. The legend above the chips counts the tokens of each role and the input total: your question is only a small part of what the model reads.
    - Click **System** to see or change the instructions given to the model before your question (the system message).
    - Generation stops by itself when the model finishes its answer and writes `<|im_end|>`. The limit (Max output tokens) is 128 by default.
    - Switch to **Raw text (no template)** to have it simply continue your text, as GPT-2 does. Try comparing the two.
    - It is a small model, so it often gets facts and arithmetic wrong.
- **Keep the PowerShell window where you ran `npm start` open** while you use the app (closing it stops the app).

### 6-1. Stop the app

How to stop the app is also printed in the PowerShell window where you ran `npm start` (`To stop the app:`).

1. Click the PowerShell window where you ran `npm start` to select it.
2. Press `Ctrl + C`.
3. If it asks `Terminate batch job (Y/N)?`, press `Y` and then `Enter`. (It may not ask.)
4. The app has stopped when you are back at `PS C:\myprojects\llm-visual-step-debugger>`.

- Closing the PowerShell window with the × at the top right also stops it.
- **Closing the browser tab alone does not stop the app** (it keeps running in the background).
- **About memory**: the model and the intermediate results are kept **inside the browser tab** (a few hundred MB to about 1 GB; more tokens use more). The PowerShell side (`npm start`) uses little memory, and `Ctrl + C` frees it.
  To free all the memory, **stop the app with `Ctrl + C` and also close the app's browser tab**. Closing the tab gives the memory back; you don't need to restart the PC.
  (You can check memory use in the `memory` lines on the Logs page or in `logs\app-YYYY-MM-DD.log`.)
- If you start the app again without stopping it first, you get `Port 5173 is in use`. Stop the old one in its PowerShell window as above (see section 9).

### 6-2. Start it again (restart)

After stopping, run this in the same PowerShell window:

```powershell
cd C:\myprojects\llm-visual-step-debugger
npm start
```

After updating to the latest version (section 6-3), or if the app behaves oddly, stop it and start it again.

### 6-3. Update to the latest version

The app on GitHub gets fixes (including security fixes in the libraries it uses) and new features from time to time. The copy on your PC does **not** change by itself: you bring in the new version with `git pull`.
Make it a habit to update **before each time you use the app**, and at least whenever a new version is announced. When nothing changed it takes only a few seconds.

1. If the app is running, stop it (6-1).
2. Run this in PowerShell:

```powershell
cd C:\myprojects\llm-visual-step-debugger
git pull
npm install
npm start
```

- `git pull` downloads the latest code from GitHub and updates the files in your folder. `Already up to date.` means there was nothing new.
- `npm install` installs the libraries the new version needs. When nothing changed it finishes quickly, so it is fine to run it every time. If you skip it after the libraries changed, `npm start` can fail with an error such as `Cannot find module`.
- `npm start` builds the new version and starts it (6-2). If the app's browser tab was still open, reload it (`F5`).

**What stays as it is:** the models in `public\models\`, the logs in `logs\`, and the settings kept in the browser (screen language, the model you picked). Git does not touch them, so there is no need to download the models again.

#### 6-3-1. See what changed

- `CHANGELOG.md` in the app's folder lists the changes of every version, newest first. The same notes are on the [Releases page](https://github.com/Daisuke-US/llm-visual-step-debugger/releases).
- The version you are running is shown in the app: **?** (help) → **About this app**.

#### 6-3-2. If `git pull` stops with an error

**`Your local changes to the following files would be overwritten by merge`** (or `Please commit your changes or stash them before you merge`)

A file in your folder was changed on your PC. Often it is `package-lock.json`, which `npm install` sometimes rewrites, or a file you edited yourself. Git stops so that nothing of yours is lost; **nothing has been changed yet**. Run:

```powershell
git status     # lists the changed files (in red)
git stash      # puts your changes aside; they are kept, not deleted
git pull
npm install
npm start
```

- `git stash` saves your changes in a safe place and returns the files to the GitHub version, so `git pull` can go ahead.
- If the only file listed was `package-lock.json`, you don't need your copy back.
- If you edited files on purpose and want your changes back, run `git stash pop` after `git pull`. If git then reports a `CONFLICT`, the same lines changed on GitHub too; see 6-3-3 instead.

**`Need to specify how to reconcile divergent branches`** or **`Not possible to fast-forward`**

You made your own commits in this folder. See 6-3-3.

#### 6-3-3. When in doubt: a fresh copy

This never loses anything: it leaves your current folder as it is.

```powershell
cd C:\myprojects
git clone https://github.com/Daisuke-US/llm-visual-step-debugger.git llm-visual-step-debugger-new
```

Copy the folders inside `C:\myprojects\llm-visual-step-debugger\public\models\` to the same place in `llm-visual-step-debugger-new` (so you don't have to download the models again), then run `npm install` and `npm start` in the new folder (sections 4 and 6). Delete the old folder once you no longer need anything from it.

> **Be careful with commands you find on the internet.** `git reset --hard` deletes your changes for good, and `git clean -fdx` also deletes ignored files, which includes the downloaded models and `node_modules`. You don't need either of them for updating.

### 6-4. Change the screen language

Click **EN**, **ES**, **中文** or **日本語** at the right end of the top bar (the same switch is at the top of the **Settings** page).
The screens change at once; the model, the text generated so far and the step position stay as they are. The choice is saved in the browser, so the app opens in that language next time. English is the default.

- Weight names (`q_proj` …), formulas, the model's input and output, and the Logs page stay in English.
- **Type the prompt in English whatever the screen language.** Both models learned almost only English. Other characters are split into byte tokens (shown as �), and Home shows a warning.

---

## 7. How to use it (quick guide)

1. **Home**: type a prompt (in English) and pick one of the three start buttons:
   - **Step from the start**: stops at the first op (embedding), so you can step one op at a time.
   - **Run to breakpoint**: runs until a breakpoint you set in the Debugger, or to the end.
   - **Generate all**: writes every token without stopping. You can look at the ops of the last token afterwards.

   The start buttons are at the top of the page; they show only their names, and hovering over one shows what it does. The **Output** box under the prompt shows the text the run has generated so far (read only; in a chat run only the answer). While it grows it keeps the newest text in view; scroll up to read earlier text, and **↓ Latest** brings you back. Line breaks show as ↵ (left out when you copy); tick **Remove line breaks** to read the answer as one paragraph.

   The settings to the right of the **Prompt** heading (**Max output tokens**, **Temperature**, **Top-k**, **Top-p**, **Repetition penalty**, **Seed**, and a small **↺ Defaults** button) only accept values the model can use; the range is shown under each box. A number that is too big becomes the maximum at once. Max output tokens can be at most the model's context (GPT-2 1,024 tokens, SmolLM2 8,192) minus the prompt, shown as `up to 1,015` (hover for `context 1,024 − prompt 9`) with a small **Use the maximum** link. When it is below the model's default (GPT-2 20, SmolLM2 128), for example after a long prompt lowered it to 1, the box turns red and a warning offers **Back to the default** or **Set it to the maximum**. The top bar says **Defaults** or **Changed (N)**: click it to see every setting that differs from the model's defaults and to put them all back with **Reset this model’s conditions**.
2. **Debugger**: step through one op at a time with the keyboard.

| Key | Action |
| --- | --- |
| → | Go forward one op (step into) |
| ↓ | Finish the current block (step over) |
| ↑ | Run until this token is chosen (step out) |
| ← | Go back one op |
| N | Next token |
| F8 | Run to the next breakpoint |
| Esc | Pause |
| A | Auto step on / off |

**Breakpoints**

![GPT-2 stopped at a breakpoint: the red dot on Block 9 › Softmax, the BP 1 tag on Block 9, ▶ on the op, and its attention map and exact values](images/16-debugger-breakpoint.png)

<sub>GPT-2 stopped at a breakpoint: the red dot on Block 9 › Softmax, the BP 1 tag on Block 9, ▶ on the op, and its attention map and exact values</sub>

Breakpoints work as in a program debugger. Start a run first (for example **Step from the start** on Home), then:

1. **Set a breakpoint** in the Debugger's tree on the left: click the dot (●) to the left of an op. A red dot is a breakpoint; click it again to remove it. The dot on a block's own row stops at that block's first op. Under the tree, **Break on op in every block** sets a breakpoint on one op (for example Softmax) in every block at once. A block that holds breakpoints shows a **BP N** tag (N = how many), so you can find it even when the block is folded.
2. **Run to it**: press **▶ Continue** or **F8** (or, for a new run, **Run to breakpoint** on Home). The model computes op after op without stopping until it reaches a breakpoint.
3. **It stops there**: the tree marks the op with ▶; the middle panel shows that op's tensor (attention maps for attention ops), the watch panel its exact values, and the status bar the position, for example `Token #3/20 · Block 5 · Softmax · op 53/149`. Every other page (Network, 2D, 3D, Weights, Analysis) shows the same moment. From there, step with → ↓ ↑, or press **F8** again to run to the next breakpoint (the same op is hit again for the next token). Auto step also stops at breakpoints.

Breakpoints stay when you start a new run from Home.

**Draw bar (Probabilities and Sampling)**

On the last two ops of a token, a **Draw bar** under the heading splits the 0–100% band into one share per kept candidate, in rank order, each as wide as its probability after temperature, Top-k and Top-p. On **Probabilities** you see only the band, before anything is drawn. On **Sampling** a yellow line marks the random draw r, the share it falls in turns green, and a line under the bar names the chosen token, its rank and its interval (for example `r = 0.6011 (60.11%) falls in the share of ␣a (rank 4): 58.93%–66.84%`). So the draw and the probabilities are two different things: a token with a small share can still be chosen when r lands in it. With more than 20 candidates the rest are merged into a striped "other" share, but the chosen one keeps its place. At temperature 0 there is no draw and no line: the top candidate is taken. Hover a share to read its rank, probability and interval. The values are the run's own; nothing is drawn again.

**Editing a formula**

In the Debugger, press **✎ Edit formula** right of an op's formula, pick a variant (for example GELU → **ReLU**) or write the right-hand side yourself (for example `max(u, 0)`), choose **This block** or **All blocks**, and press **▶ Apply and run from the start**. The run starts again with the edit, next to the unedited model: switch **Show: Edited / Original / Difference** above each op, and compare the two texts in the orange banner. **↺ Back to the original formula** undoes it. Only digits, small letters, `+ - * / ^ ( ) ,` and the decimal point can be typed; a mistake is shown in red before anything runs. Variants with sliders (α, β, c) put the slider’s value into the formula. The weights are not changed (this is not a retrained model); the run shows **✎ Modified** in the bottom status bar and is computed on the CPU even when GPU is picked. Up to six edits can be on at once: each one you apply is added to the **Modified formulas** list above the Debugger, where you switch it ON/OFF, change it (✎) or delete it (✕), then press **▶ Apply and run from the start**; **↺ Switch all off and run** goes back to the original formulas. To set several edits with one run, press **＋ Apply only** in each formula box (it only puts the edit in the list), then press **▶ Apply and run from the start** in the list once. To change the formulas without starting again, press **▶ Apply from here** (in the formula box or the list): the ops computed from then on use them, while the steps already computed and the keys and values of earlier tokens stay as they were, so the result can differ from a run from the start. The list shows from which token and op each change applies; on the GPU, the change starts at the next token, on the CPU.

**Auto step**: press **A**, **⟳ Auto** in the top bar, or **⟳ Auto step (1s)** in the Debugger toolbar, and Step into is pressed for you once a second. The window gets an orange frame and the top bar shows **AUTO** with **■ Stop**. It stops at a breakpoint or at the end, or when you press **A**, **Esc** or any other step key or button. It is handy for watching the 3D or Filter view move by itself.

These keys work on **every page: Debugger, Network, 2D, 3D, Weights and Analysis**. As you step, the page you have open updates too.

**Debug status bar**: every page shows, just under the menu:
- the text so far, one token at a time (the token being computed has a blue outline)
- step buttons (⟳ Auto, ▶ continue, ⤵ step into, ⤼ step over, ⤴ step out, ◀ back, ⏭ next token)

With SmolLM2-Instruct the system message is folded into one chip (`system ▸ N tokens`); click it to show its tokens.

Where the debugger is stopped (for example `Token #3/20 · Block 5 · Softmax · op 53/149`) is shown at the **bottom right of the window**. The **bottom left** shows which code is running (`v1.0.0 · branch · @ commit · commit date`), so any screenshot tells the version; after `git checkout` or `git pull` the page reloads to update it. Next to it, the **last three actions** (clicks, changed values, step keys) are shown with their time and page, newest first, so a screenshot also tells what was just done; hover for the last 10. Below them, the **settings the run was started with** (max output tokens, temperature, top-k, top-p, seed) are shown.

Click a token or the position to go to the Debugger page.

**Context window gauge**: a bar right under the top bar on every page shows how full the model's context window is (GPT-2 reads at most 1,024 tokens, SmolLM2 8,192): the system message in purple, the prompt in blue, the generated tokens in green, and a hatched part for the tokens the run may still write (up to Max output tokens). It turns amber at 80 % and red at 95 %. On Home it previews the next run, and warns if the prompt alone does not fit. **Reset** empties the context: it discards the current run (text, KV cache and steps) and keeps the prompt on Home.

**Where you are** (Debugger page, above "What happens here"; also at the top of the right column on the 3D page, and at the bottom of the left panel on the 2D page): a small version of the Network page's block diagram. The top strip is the whole model (Emb, every block, Out) with the current block in white; below it is the current block, with the box of the current op filled. Click a box or a block to jump there, or **Network ↗** to open the full diagram.

**Weights page follows the debugger**: while `Follow debugger` is checked (the default), the page shows the weights the current op uses. For ops that use no weights (such as Softmax), it keeps showing the last weights used. It doesn't switch while you hold a key down; it switches 0.2 seconds after you stop. Uncheck it to pick weights yourself.

3. **Network**: the structure of the whole model, and which part is being computed now. Inside each block's attention, three boxes show the steps in order: **Scores** (QKᵀ/√d, how well the query matches each key) → **Softmax** (turns the scores into probabilities that add up to 1; drawn with a thick red frame so it stands out) → **Attention × Value** (the weighted sum of the values). The box of the current op is filled.
4. **Weights**: every weight tensor (148 for GPT-2, 272 for SmolLM2), down to the actual numbers.
5. **Analysis**: what each layer predicts (logit lens), all attention heads, and MLP neurons.

**How the KV cache is shown**: from the second token on, the results computed for earlier words are saved and reused, and only the new word is computed.
- Debugger: reused rows are **grey**, rows computed in this pass are coloured, with a green line between them.
- Analysis logit lens: columns computed in this pass are marked **NEW** (green outline), reused ones **CACHED** (grey). The table only computes the new columns.
- **3D** page: two 3D views of the KV cache, the Filter view of the whole forward pass and the Neural net view of every neuron; **2D** page: three flat views of the same data. Switch views with the buttons at the top of each page (the choice is remembered).
  - **Attention terrace** shows every head at once. Each lane is a head (the front lane, **avg**, is the mean of the heads that are switched on) and each pillar is a cached token: the taller the pillar, the more that head reads the token. In front, the KV cache itself: a blue K tile and a green V tile per token, with the newest token (the query) in yellow. Switched-off heads are grey.
  - **KV spiral** follows one head. The cache winds upward, one step per token, with K above and V below each step. The yellow query sphere on the axis is linked to every key by a tube whose thickness and colour show the attention weight; dashed green lines carry the strongest values down to the plate in the middle, which shows the head's output (Σ weight × V, one bar per value). The small charts on the left show every head's weights; click one to switch head.
  - On the **2D** page, **Arcs**, **Heatmap** and **Text** show the same step flat, with every cached token on one screen (no rotating or zooming). **Arcs** puts the tokens on a line, oldest on the left, and draws an arc from the query to every key (thicker and yellower = more weight); the red bars are the weights and the green bars each token's share of the head's output (weight × length of its value). **Heatmap** has one row per head of the block (plus **Avg**) and one column per token, so you can compare the heads; **Rows: Blocks** shows instead how one head (or the mean) attends in every block. **Text** shows the context as ordinary text with each token tinted by its weight, the top five numbered, and the top ten keys ranked on the right. In all three, hover for the weight and click a token or cell to open a card with its score, K and V values and the weight of every head (close it with ×). The meters appear as one line above the view.
  - All the KV cache views (not Filter): with **Sync with current step** on, the block follows the Debugger; until the current token reaches that block's Softmax, the previous token's weights are shown with a yellow note. In the prompt's first pass, where nothing is cached yet, the last block already computed is shown instead. In the 3D views, drag to move the view, right-drag to orbit (**Drag: Rotate** swaps them), wheel to zoom, use **Front / Side / Top** for set views, hover for the token and its weight, and click a pillar, tile or cube to see its weight, score, how long it has been cached, its K and V values (and in the spiral the head's output) and the weight of every head. The cards on the right show the context window (used / maximum: 1,024 tokens for GPT-2, 8,192 for SmolLM2; amber from 80 %, red from 95 %), the size of the KV cache (one cell per block), the compute time of the token and how many keys it reads. In the card of a clicked token, **Show calculation ▾** lists how its weight was computed with this run's values: ① q·k, ② ÷ √d_k = the score (with the model's own score and ✓), ③ exp(score), ④ the sum of exp over every position the token can read, ⑤ the weight = ③ ÷ ④ (with the model's own weight and ✓). On SmolLM2, Q and K are the values after RoPE, and the note names the shared key head. When the scores are large, the row's largest score m is subtracted first (exp(score − m)), which leaves the weight unchanged. The calculation is not shown for Avg, for the previous token's weights, or when the block's Scores or Softmax formula is edited; a one-line reason is shown instead.
  - **Filter** shows one token's whole forward pass like a coffee dripper. **① Tower** stacks a cloth per block, from Embedding at the top to Final norm at the bottom: each cloth is that block's output (a row per token, a column per dimension; height and colour are the value, red positive, blue negative, clipped at the 99th percentile with white tips). The block being computed has a yellow frame and shows the Debugger's current op; blocks not reached yet are empty frames. A drop (the next token) lands on that cloth, on the peak of the newest token's row (the dimension with the largest |value|, or in attention the cached token with the highest score or weight), labelled with that dimension or token and its value, and moves down as you step. Its route stays as a yellow line: on every finished block it passes an orange dot where the new token reacted most, across the cloth the token it read most in that block (attention weights, mean of the heads) and in depth the dimension that block changed most (output minus input); the **ROUTE OF THE DROP** card in the right column lists these spots. **Trails of the last 3 tokens** keeps the earlier tokens' routes as faint blue lines. Under the tower the top-5 candidates hang as drops sized by probability, and the sampled one falls into the cup, which holds the answer so far. While **Follow** is lit the camera follows the drop; dragging or zooming moves it only until the next step, and only the Follow button turns following off or on. The follow mode next to it picks how the camera follows the drop, like a game camera: **Smooth** (default), **Chase** (behind the drop), **Wide** (moves only when the drop nears the edge), **Orbit** (turns around the tower) or **Cinematic** (a different moving shot for each block); it glides smoothly down the tower on each step, keeps the blocks above in view, and at the end follows the drop down into the cup until it lands in the coffee. **🔓 Lock view** keeps the camera where you put it, even across steps, tokens and reloads; with **🎯 Watch the drop** it stays there but turns to keep the drop in sight. A left-drag moves the view (**Drag: Rotate** makes it turn instead; the right button or Shift+drag does the other one); **Same height scale for all blocks** compares the blocks on one scale. Click the yellow cloth to open **② Focus**: the ops of that block so far, the current one as a big cloth and the earlier ones faint above it, with the token's op bar at the top. Click a peak to read its token, dimension and value; for Attention scores and Softmax pick a head (or Avg); the final ops (logits, probabilities, sampling) are drawn as bars of the top 20 tokens. Stepping never switches between Tower and Focus: in Focus the cloth follows the Debugger into the next block. Long texts show the newest 48 tokens, and the dimensions are merged (Tower 96, Focus 192 columns), keeping the value with the largest size. **④ One cloth** shows a single cloth alone and large, so it is not hidden by the cloths above and below: open it from "Open this cloth alone ↗" under SELECTED after clicking a cloth on the tower, or with the ④ button (the selected cloth, else the current one); ▲ / ▼ and the slider switch cloths, it follows the Debugger as you step, and "← Tower" goes back. The attention inside tower Block n is Block n of the **Attention terrace**: "See Block n's attention in the Attention terrace ↗" (under SELECTED, under WHERE YOU ARE, in Focus and in One cloth) opens the terrace on that block, and the terrace's "See Block n in the Filter tower ↗" opens the tower with that block's cloth selected. The terrace changes only when a block's Softmax runs (stepping through LayerNorm or the MLP leaves the attention weights as they are), so under its "Sync with current step" a line says where the Debugger is and which Softmax will change it next.
  - **Neural net** shows the whole network as a tower, one floor per block, built from the newest token's real values: the attention heads on the left (a cylinder per head, height = the size of its output), the residual stream in the middle (a cell per dimension, the block's output, or the value after the attention half while the block is being computed) and every MLP neuron on the right (3,072 per block in GPT-2, 1,536 in SmolLM2; height and colour are the value after GELU / SwiGLU, red positive, blue negative, scaled to the 99th percentile of each floor). The embedding is the ground floor and the top-5 next-token candidates stand on the roof. Floors light up from the bottom as you step; the block being computed is framed in yellow with the current op's name, and floors not reached yet are grey (click one to run to it). Click a neuron to draw its strongest connections (8, 16, 32 or 64, picked by |weight × value|): inputs come from the residual stream below, outputs go into the block's residual stream. The card on the right lists the strongest ones with their weight, value and contribution, the value before the non-linearity, and links to the neuron's row or column on the **Weights** page. The selection stays when you go to Weights and come back. The last 10 neurons you picked are listed under Recent selections, newest first; click one to select it again. A reset clears the list. **Pin** keeps up to 20 neurons until you remove them, across steps, tokens and resets. You can pin right in the tower: the selected neuron's label has a **📌 Pin** button (**✕ Unpin** once it is pinned), a double-click on a neuron pins it or takes its pin off, and a right-click opens a menu at the cursor (pin or unpin, show only up to this block, 2D Select). Neurons are small, so pin one near the target and walk it there: **Shift+arrow keys** move the selected neuron to the next neuron on the grid; a pin you have just placed there travels with it (jumping over other pins), while pins the selection only passes over stay where they are, and **Shift+PageUp / PageDown** to the same neuron one block up or down. Alt+arrows work too on this view, but Alt+← is the browser's Back elsewhere, which would leave the app, so Shift is the safer habit. The Selected card, the recent list and Select by number have Pin buttons too. The **Most active neurons** card on the right lists the 5 MLP neurons with the largest |value| (red or blue) for the token being computed, in the block being computed or a block you choose; click one to select it, pin it from its row, or press **📌 Pin the top 3**. With **Light them up in the tower** (on by default) every computed block lights up its own top 5 bars in the tower (the 1st brightest, the 5th barely), so the light builds up floor by floor as you step (lit floors stay lit, and the next token starts again from the bottom with its own top 5); the card's block also shows the ranks on top, and the row under the mouse makes its bar glow brighter; the other bars stay as they are. When the list is full (20 pins), any way of pinning (that button, the label button, a double-click, the menu, Select by number) pins what fits and shows a notice next to the mouse (over the tower when it came from a key) with how many did not fit, a button that removes the oldest pins to make room, and one that keeps the pins as they are. Each pin has its own colour; tick its box to draw its connections in that colour (two or three at once stay readable). The pin list shows each neuron's value for the token being computed, so you can follow it while stepping. The left column holds the view settings, **Where you are** (the small network map) and **Select by number**, with the list of mouse and key controls folded under **How to use the tower**; the right column holds the cards about neurons. **Select by number** takes a block and a neuron number in one box: `17 1353`, `17,1353` or the list format `block 17 · #1353`, so an entry can be copied and pasted. A hint above the box shows an example and the model's ranges, and a number out of range is answered with the valid range. The ✎ next to a pin or a recent selection edits its block and number in place (Enter applies, Esc cancels). Neurons on lower floors are hidden by the floors above: choose **Floors shown** in the left panel, or click a block name in the tower, to hide the floors above that block (click it again to show them all). **2D Select**: the focused or selected block shows a 2D Select button at the far corner of its MLP neurons (also in the Selected card). It turns that floor to face you as a flat grid with the first neuron of every 4th row numbered on the left; click a cell to select it; pinning works the same as in 3D (label button, double-click, right-click). **Back to 3D** or Esc returns the camera to where it was. When the tower is far away, the column names above it get shorter or are hidden so they do not overlap. The next-token candidates are listed above the roof, in the order of the bars. **Camera moves to the current block** keeps your angle and slides to the block being computed; **Whole** shows the whole tower; **Same colour scale for every block** compares blocks on one scale; **Floor spacing** spreads the floors (SmolLM2's 30 floors start closer).
  - **Pinned neurons · experiments** (Neural net view, right column) works on every pinned neuron (ticked or not). **Switch off** holds them at a fixed value at every token of the text read so far: **Set to 0** (zero ablation) or **Set to its mean** (each neuron outputs its average over the text, so it no longer reacts to the tokens). Press **Run with N neurons held** to see each neuron's value at the last token and the value it is held at, then the next-token candidates of either model with the probability before and after and the change in percentage points (① = top token before, ★ = new top token), plus the KL divergence of the two distributions. **Compare prompts** reads a second prompt B (in a chat run it gets the same chat template and system text) and lists each neuron's value at the last token of A (this run's text) and of B, with B − A, and one bar strip per prompt (one bar per token, newest 40, same scale for both rows, the largest |value| outlined, hover for the token). Both run on the CPU in a separate copy of the model with the run's own Experiment-page changes, so the debugger's run is not changed; a result is marked out of date when the text, the pins or the setting change. GPT-2 small reads a long text in a few seconds per pass; each experiment takes two passes.
  - **Effect on the output** (Filter view): turn on **Colour by effect** to see which parts made the output word, once the token reaches its logits. Each cloth turns green if its block pushed the word up, violet if it pushed it down, and pale grey if it hardly mattered (under 10 % of the largest), and is labelled with the scores of its attention (A) and MLP (M). A score is what the part added to the word’s logit, minus the mean of all tokens, at the last position (direct logit attribution: the final norm’s scale is taken from the run, so the scores add up exactly to the logit difference, which the card on the right checks). **vs runner-up** measures the word against the second candidate instead, and clicking a candidate measures that one. **③ Breakdown** shows a blocks × heads table of scores (click a cell to see the tokens a head read most), and **Switch off to check** replaces each part in turn by **0** or by **its mean** over the tokens of the run and runs the network again from that block, so you see the probability (temperature 1) the word keeps. Falling to 2/3 or less = helped, rising 1.5× or more = was pushing the word down, and a small score with a big drop = helped indirectly (it prepares something for later parts).

6. **Experiment**: change parts of the model and see how the output changes. The page has sixteen tabs in seven groups: **Switch parts off** (Switch off or scale parts, Knock out each head, Swap in values), **Change formulas** (What if: change formulas, compare with the original model, sweep a number, export for analysis), **Directions** (steering, Find a direction), **Read the inside** (Logit attribution, Factual recall, Induction heads, Attention sink, Residual trajectory), **Input** (Input importance, Position, Tokenization), **Output** (Sampling) and **Train a student** (Distillation). Each group has a frame and a small heading. On a phone (narrow window) the groups become a **Group** menu, and only the tabs of the chosen group are shown.

   **Switch off or scale parts**
   - Pick the factor a click applies in the toolbar: **×0 (off)**, **×0.5**, **×2**, **×−1** or any number from −5 to 5 under **Factor**. 0 switches a part off, 1 leaves it as it is, 0.5 weakens it, 2 strengthens it, −1 turns its direction around.
   - Click cells in the table (rows = blocks, columns = heads; **Attn** and **MLP** = the block's whole attention output or MLP). The part's output is multiplied by the factor. A red × is switched off; orange = weaker, blue = stronger, purple = turned around, with the factor in the cell. Click again with the same factor to put the part back.
   - Press **▶ Compare**. The unmodified model and the model with parts off both generate from the same prompt (temperature 0 by default). You see both texts (the first different token in red), a bar chart of the probability of each token of the unmodified text in both models, and the top 5 candidates at the position you click.
   - **Example** loads `When Mary and John went to the store, John gave a drink to` (GPT-2 answers “ Mary”, 44.6%). With GPT-2, two more buttons also switch off a group of heads from the research paper: the *name mover* heads 9.6, 9.9, 10.0 (p(“ Mary”) falls to 25.2%) or the *S-inhibition* heads 7.3, 7.9, 8.6, 8.10 (p(“ John”) rises from 6.0% to 15.5%).
   - **Open in Debugger** steps through the run with the parts changed. Switched-off parts are marked **OFF** in red (scaled parts show their factor), and the candidates show the unmodified model's probability next to each one.
   - While parts are switched off or scaled, **runs started from Home use them too** (Home shows a red label). Press **Switch all back on** to return to the normal model.

   **Swap in values (patching)**
   - Type a **clean prompt** and a **corrupted prompt** with the same number of tokens that differ in a word or two, for example `When Mary and John went to the store, John gave a drink to` and the same with `Mary gave`. **Token by token** shows both prompts, with the differing tokens in yellow.
   - **The two answers compared**: the clean and corrupted answers (empty = the most likely token of each run).
   - Pick the **places to try**: the **residual stream** (entering each block, at each position), **each head**, and the **whole Attn / MLP** output of each block. For heads, Attn and MLP choose **every position** or the **last position only**.
   - Press **▶ Try every place**. Both prompts run once; then the corrupted prompt runs again once per place, each time with only that place replaced by its value from the clean run. The answers are measured with the logit difference (LD) at the last position, logit(clean answer) − logit(corrupted answer), and each cell shows how much of it comes back: (patched LD − corrupted LD) ÷ (clean LD − corrupted LD). Blue = restored (100% = all of it), red = pushed the other way. The heat maps fill in while it runs (a full run of GPT-2 takes from tens of seconds to a few minutes).
   - **Corrupted into clean** swaps the roles: the clean run gets one place from the corrupted run, and a cell shows how much that place breaks the clean answer.
   - Click a cell to see the LD, the probabilities of both answers and the top 3 tokens of that run. **Open in Debugger** steps through the run of the picked cell; the op whose values are replaced is marked **PATCH**.
   - The two examples (names swapped, and Eiffel Tower / Colosseum) were chosen on GPT-2 small.

   **Add a direction (steering)**
   - Type two short prompts: **Direction A** (added) and **Direction B** (subtracted), for example `Love` and `Hate`. Leave B empty to compare A with spaces.
   - Pick the **block** where the direction is added, and the largest **strength**. With **5 strengths** the model generates at −max, −max/2, 0, +max/2 and +max; with **1 strength** at 0 and the strength set.
   - Press **▶ Generate at each strength**. A and B run through the model; at the chosen block the residual stream of each is averaged over its tokens, and the vector is A − B. Then the prompt (shared with Home) is generated once per strength with **strength × vector** added to the residual stream entering that block, at every position but the first. All runs use the same settings and seed, so the only difference is the steering. The strength 0 row is the unmodified model.
   - The **vector card** shows the length of the vector next to the average length of the residual stream at that block, and the words the vector raises and lowers (the vector multiplied by the output matrix).
   - The strength multiplies the whole vector A − B: + pushes toward A, − toward B. **Picture of the vector** draws it in 2D: the plane through A, B (each the average over its tokens) and the prompt's last token, with the true distances between them. The yellow arrow is A − B, and the dots show where each strength moves the prompt (click one to pick that row).
   - Click a row to compare that strength with strength 0: the steered model reads the strength 0 text, and the bars show each token's probability in both. **Open in Debugger** steps through the picked strength; the op whose output gets the vector is marked **STEER**.
   - A strength that is too large breaks the text. The vector is about as long as the residual stream itself, so with GPT-2 a strength of 0.5 to 1 is usually enough, and from about 2 the text turns into repeated words. The examples were chosen on GPT-2 small; SmolLM2 may need other blocks and strengths.
   - Steering is used only by runs started from this tab; it does not change runs started from Home.
   **Find a direction**
   - Type two groups of sentences, one per line, that differ in one way only (group **A** and group **B**, each with a name), or pick an example (**Positive / negative**, **Past / present**, **Question / statement**, **English / French**). Each group needs at least 2 sentences.
   - Pick the **row of a sentence**: its **Last token** (it has read the whole sentence) or the **Average of its tokens**.
   - Press **▶ Find the direction**. Every sentence runs once (with `<|endoftext|>` in front). At every block boundary the direction is the average row of A minus the average row of B.
   - **How well each boundary separates the groups** lists every boundary with its **separation score** (gap between the groups' average projections ÷ their spread; above about 2 they hardly overlap) and **held-out accuracy** (each sentence left out in turn and judged by the direction of the others; 50% = chance). ★ marks the boundary picked first. Click a row, or use ◀ ▶, to see another boundary: the 2D strip and the 3D view (left to right = the direction; arrow from B's centre to A's) follow.
   - **Try a new sentence**: type a sentence that is in neither group and press **▶ Which side?** to see on which side it falls (+1 = centre of A, −1 = centre of B).
   - **Steer with this direction →** opens the Steering tab with this direction and block in place of A − B (a dashed card shows it; **Use two words instead** goes back). **Draw it over the trajectory →** opens the Residual trajectory tab: after ▶ Draw the paths, the direction is an arrow and the points are coloured by their side.
   - The examples were written for GPT-2 small; how well they separate on a real model has to be checked there.
   **Studies with a 3D view: Logit attribution, Induction heads, Input importance, Residual trajectory, Factual recall, Position**
   - These six tabs do not change the model. Each runs a well-known interpretability study and shows the result twice: as exact numbers (heat maps, tables) on top and as a **3D view** of the same numbers below. Picking something in one picks it in the other. In 3D, drag to move, right-drag to turn (as in the other 3D screens), wheel to zoom, and press **Reset view** to go back. **▾ How it works** explains each study in a few lines.
   - **Logit attribution**: type the **Answer** (and optionally **Compared with**), then press **▶ Split the logit**. The prompt runs once, and the answer's logit (or answer − other answer) is split into the share each head and each MLP wrote directly (blue = for the answer, red = against). The 3D view stands one bar per head on a blocks × heads floor, with the running total as a line. **Switch this head off and compare →** opens the first tab with that head off, to check whether the head really matters. With the example on GPT-2 small, the name mover heads of block 9 and 10 should be near the top.
   - **Induction heads**: pick the **Length** and **Seed**, then press **▶ Run the repeated sequence**. A random sequence of tokens is fed twice. The loss chart shows the second copy getting much easier, and the **Induction score** heat map lights up the heads that look from each token of the second copy to the token after its first occurrence. The 3D view draws the strongest attention of the picked head as arcs over the two copies. **Run again with this head off** shows how much the loss rises.
   - **Input importance**: type the **Answer** (empty = the model's top token), pick **Replace with a space** or **Remove**, and press **▶ Hide each token**. Each prompt token is hidden in turn; the chips and the table show how much the answer's probability changes, and the 3D surface shows how much the residual stream changes at every block (tokens × blocks).
   - **Residual trajectory**: optionally type **Prompt B**, pick **Last token** or **Every token of A**, and press **▶ Draw the paths**. The residual stream is projected onto its three main directions (PCA) and drawn as a path through the blocks. **Logit lens along the path** shows the top token at each block, so you can see where the answer appears.
   - **Factual recall**: pick an example (or type a fact, drag over its **Subject** tokens and type the **Answer**), then press **▶ Trace (MLP)**. Noise on the subject's embeddings makes the model forget the fact; then each cell of the tokens × blocks map is a run with one place put back from the clean run. Red cells bring the answer back. Switch to **Residual stream** or **Attention** and press ▶ again to add those maps. **Restoring vs writing directly** compares each MLP's causal effect with what it writes straight into the answer. One map takes tokens × blocks × noise samples runs (about 400 on GPT-2 small), so it takes a few minutes on the CPU.
   - **Position**: press **▶ Compare**. **A** puts the **Word** at each of the **Positions** after the filler text and shows, for every block, how similar its vector is to the word at the first position. **B** runs the same words in two orders and shows both next-token lists and where the two last tokens start to differ. The 3D view (no run needed) shows how the model stores positions: GPT-2's position embeddings as a helix, SmolLM2's RoPE as three turning pairs of dimensions.
   **Text in and out: Tokenization and Sampling**
   - **Tokenization**: write the same thing in several ways, one per line (or pick an example such as **Addition written four ways** or **A space at the end**), type an **Answer** if you like, and press **▶ Run the lines**. The table shows each line's tokens, the top 3 next tokens and the answer's probability; click a line to see its characters, UTF-8 bytes and tokens lined up (a token that holds only part of a character is red). Under **Cut a text the unusual way**, pick **Characters**, **Bytes** or **My cuts (|)** and press **▶ Compare the two cuts**: the same text is fed as other tokens, and the top next tokens of both cuts are compared.
   - **Sampling**: set up to three columns of sampling settings (temperature, top-k, top-p, repetition penalty; **Home's** copies Home's), choose **Runs per setting** and **Tokens per run**, and press **▶ Generate many times**. Run *s* uses seed *s*, so every result can be repeated. The first-token bars compare each token's probability with how often it was drawn; the texts are grouped with their counts and distinct-2; **Move the temperature** redraws the first token at another temperature; the 3D trees show where the runs branch apart. Pick a text and press **Open in Debugger** to step through it with its setting and seed.
   - Results stay while the model stays loaded. If you change the settings after a run, a note asks you to press ▶ again.
   **Knock out each head**
   - Type the **Answer** (and optionally **Compared with**), pick **Set to 0** or **Set to its mean**, and press **▶ Knock out every part**. The prompt runs once unmodified, then once per part with only that part switched off: every head, each block's whole attention and each MLP (GPT-2 small: 168 runs, SmolLM2: 330). Nothing is generated. The map fills in while it runs, and **■ Cancel** stops it.
   - The map has blocks as rows and heads as columns, then **Attn** (the block's whole attention) and **MLP**. Red = switching the part off lowers the answer, blue = raises it. Without a second answer the numbers are the change of p(answer) in percentage points; with one, the change of logit(answer) − logit(other).
   - **Set to 0** removes the part's output. **Set to its mean** replaces it by its average over the prompt: the part still adds its usual value but no longer reacts to the tokens, so the model is broken less. Try both on the same prompt.
   - **Parts that matter most** lists the 12 largest changes. **Compare with logit attribution** adds two columns, both in logit units: **direct** (what the part writes straight to the output, from the Logit attribution tab) and **total** (how much the logit drops when it is switched off here). A big gap means the part works mostly through later blocks; in the IOI example the S-inhibition heads 7.3, 7.9, 8.6 and 8.10 do.
   - Click a part, then **Switch this part off and compare texts →**: the first tab opens with only that part switched off, so you can press ▶ Compare and read the text without it.
   - The 3D **head tower** draws the same numbers as bars (height = size of the change, red = the answer drops), one row per block.
   **Attention sink**
   - Type the **Answer** (empty = the model's top token) and press **▶ Measure the sink**. The prompt runs three times: as it is, with `<|endoftext|>` in front, and with the first token hidden from every head (queries after the first attend to the other tokens only, and their weights are renormalised).
   - **Attention on the first token** shows, for each head, the mean weight on the first token over every query after it (yellow = high). Click a head to see its whole attention below (rows = query, columns = key, the first column in yellow).
   - **Answer in three runs** compares p(answer) and the top token. If hiding the first token breaks the answer, the model relies on the sink. Hiding is only used in this experiment; the Debugger always runs the normal model.
   - **Length of the first token's vector** compares, at every block boundary, the first token's vector with the mean of the other tokens. In many models it grows tens of times longer in the middle blocks.
   - This tab has no 3D view.
   **Train a student: Distillation**
   - Knowledge distillation, level 1. Type a prompt (or pick an example) and press **▶ Read the teacher's prediction**: the loaded model (the teacher) runs the prompt once, and its K most likely next tokens become the candidates. Parts switched off on other tabs and steering do not apply to the teacher, and nothing in the model changes.
   - The two students are vectors of scores (one logit per candidate), not models: they stand in for the small model that real distillation would train. They start equal. **Student A** learns only the teacher's top-1 token; **student B** learns how likely the teacher finds every candidate. Press **+1 update**, **+10**, **+100** or **▶ Auto**, and **↺ Start over** to go back. The bars show the teacher, A and B inside the candidates (the teacher's whole-vocabulary value in small print, the share outside the candidates under the bars); the curves show KL(teacher ‖ student) at temperature 1 and each student's own loss.
   - **Go on word by word**: after at least one update, press **Add A's top word** or **Draw a word with B** (a lottery by B's probabilities) under **Next word**. The word goes into the text and into the green **Distilled sentence** box (with the chat template, into the answer), the teacher reads the longer text, and two new students start. Go on until the sentence is finished; **↶ One word back** takes a word back.
   - Try the first update: A is closer to the teacher at first, then puts almost everything on one token and moves away, while B keeps the second and third choices. With "The capital of France is Tokyo. The capital of France is" GPT-2's top-1 is wrong, and A learns only that mistake.
   - **Distillation temperature T** is used only while B learns; it is not Home's generation temperature. Here B ends at the teacher for any T, so T only changes the path. The students copy this one input only: the tab does not show how they would do on other sentences.
7. **Logs**: the app's log (next section).
8. **Settings**:
   - **Language**: the screen language (section 6-4).
   - **Compute device**: where the model's math runs.
     - **CPU (JavaScript)** is the default. Its results are the ones checked against PyTorch.
     - **GPU (WebGPU)** uses the graphics card (NVIDIA, AMD, Intel or Apple) through the browser. Long prompts and `Generate all` get much faster. Stepping, breakpoints, Back, every page, switched-off or scaled parts and steering work the same: the GPU computes the whole token at once, then the Debugger shows its ops one by one, with the time of the whole token (`GPU · whole token … ms`) instead of the time of each op. GPT-2 small and SmolLM2 both run on the GPU; on the Experiment page, **Switch off or scale parts** and **Add a direction (steering)** use it too (their time shows `· GPU`, or `· CPU (the GPU failed)` in yellow if the GPU failed during the job); the other studies run on the CPU. A change applies to the next run started from Home.
     - While GPU is picked, the top bar shows it on every page: blue `Compute: GPU`, or yellow when GPU is picked but the CPU computes (no usable GPU, a model the GPU can't run yet, or a GPU error). Click it to open Settings.
     - Whether the GPU works depends on the graphics card model, its driver and the browser (Chrome or Edge is recommended). GPU mode has only been tested on three cards (AMD Radeon 680M, NVIDIA GeForce GTX 1050 Ti and AMD Radeon 8060S), so other cards may hit bugs. **Compare CPU and GPU** runs one pass on both and shows the largest difference for each op: about 0.000001 is normal rounding; above 0.001 means the GPU is not computing correctly, so switch back to CPU.
   - **Where model files come from**: for each model, whether it was read from a local file (`public/models`), the browser cache or Hugging Face, with the full path or URL, its size and when it was read. The link with the source at the top right of the window opens this page.
   - **Browser storage used by this site**, with **Remove from browser cache** for one model and **Clear whole browser cache**. A model removed from the cache is downloaded again the next time it is used (unless it is in `public/models`).

---

## 8. Logs (to investigate problems later)

The app records what it does (a log) automatically.

| Log | Where | What's in it |
| --- | --- | --- |
| App log | `logs\app-YYYY-MM-DD.log` (one per day) | PC details at start, model loading, each generated token and its timing, breakpoints, errors |
| Download log | `logs\download-model.log` | Progress and errors of the model download |
| On-screen log | The app's **Logs** page | Same content as the app log. You can filter it, copy it, or save it as a `.log` file |

Change **how much is recorded** with `Record level` on the Logs page.

- `info` (default): enough for normal use.
- `debug`: also records the time of every op and every button press. Use it when investigating a problem.
- `warn` / `error`: records only when something goes wrong.

**When reporting a problem**, include:

1. That day's `app-YYYY-MM-DD.log` from the `logs` folder (or `download-model.log` if the model download failed)
2. What you did and what happened (for example "I pressed Step over and it froze")

> Log times are your PC's local time. Log files are written only while the app runs with `npm start`.

---

## 9. Troubleshooting

| Problem | Fix |
| --- | --- |
| `git` / `node` / `npm` not found | Reopen PowerShell. If that doesn't help, restart the PC |
| "running scripts is disabled" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then reopen PowerShell (section 4) |
| `npm run download-model` fails | Check `logs\download-model.log`. Download by hand with option B in section 5 |
| `Could not load the model` on screen | Check that `public\models\gpt2\model.safetensors` (about 548 MB) or the three files in `public\models\smollm2-135m-instruct\` are there. You can also pick the file directly with `Load local .safetensors…` on the Home page |
| `Loading stopped: the file did not pass the safety checks` | The file is damaged, was replaced, or is not a published model. The red box shows the reason. For a file in `public\models`, run `npm run download-model -- all --replace`; for the browser cache, press `Delete and load again` |
| `Port 5173 is in use` | An earlier copy of the app is still running. Press `Ctrl + C` in its PowerShell window, or run `npm start -- --port 5174` |
| Blank white page | Press `F12` in the browser and check the red messages in Console, and the Logs page |
| `npm warn install-scripts ... esbuild ... not yet covered by allowScripts` at the end of `npm install` | Newer npm (v12 and later) stops libraries from running their own programs during install unless they are allowed. esbuild (the converter Vite uses) is already allowed in `allowScripts` in `package.json`. Updating to the latest version (section 6-3) makes the warning go away. If it comes back after the libraries are updated, check it and allow it with `npm install-scripts approve esbuild` |
| `X high severity vulnerability` at the end of `npm install` | A known problem was found in one of the libraries. `npm audit` shows the details. Don't use `npm audit fix --force`: it makes major upgrades on its own and can break the app. Update to the latest version (section 6-3) instead. If it still appears, report it with your log |
| A number I typed on Home changed by itself | The box only takes values the model can use (section 7). The range is shown under the box |
| The screen is in a language I can't read | Click **EN** at the right end of the top bar (section 6-4) |
| Generation is slow | The first token computes the whole prompt, so it takes a few seconds. After that it's about 0.3 seconds per token. **Settings → Compute device → GPU** makes it faster |
| GPU picked, but the top bar is yellow | The GPU can't be used (no WebGPU in this browser, no usable GPU, a model the GPU can't run yet, or a GPU error), so the CPU computes. Hover over the top bar or open Settings to see why. Try Chrome or Edge, or update the graphics driver |

---

## 10. Check that the numbers are correct (optional)

You can check that the app computes the same results as PyTorch (the library commonly used in research).
This also runs automatically every time a change is pushed to GitHub (the Actions tab on GitHub).

```powershell
winget install --id Python.Python.3.12 -e
# reopen PowerShell, then
pip install torch transformers safetensors tokenizers
python scripts\reference.py                    # GPT-2
python scripts\reference.py --model smollm2    # SmolLM2-135M-Instruct
npm test
```

If it ends with `all checks passed`, every layer's values match PyTorch.
