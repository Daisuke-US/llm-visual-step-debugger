<p align="center"><img src="docs/images/logo.png" alt="LLM Visual Step Debugger" width="180"></p>

# LLM Visual Step Debugger

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25567082.svg)](https://doi.org/10.5281/zenodo.25567082)

[English](README.md) · [Español](README.es.md) · **简体中文** · [日本語](README.ja.md)

像调试程序一样，**一次一个运算**地观察语言模型如何把提示词变成文本。
虽然名字里有“Debugger”，但它并不用来查找或修复 bug：它借用调试器的操作方式（断点、单步进入 / 跳过 / 跳出、监视），一次一个运算地走完语言模型的计算，查看其内部。

在 Home（首页）上可以在两个真实模型之间切换：

| 模型 | 参数量 | 结构 | 每个 token 的运算数 |
| --- | --- | --- | --- |
| GPT-2 small（OpenAI，2019 年） | 1.24 亿 | LayerNorm、可学习的位置嵌入、GELU MLP、12 个块 | 149 |
| SmolLM2-135M-Instruct（Hugging Face，2024 年） | 1.35 亿 | Llama 结构：RMSNorm、RoPE、分组查询注意力（9 个查询头 / 3 个键值头）、SwiGLU MLP、无偏置、30 个块。为对话而微调：会回答问题 | 395 |

模型完全在浏览器中运行，使用真实的权重和用 TypeScript 编写的前向传播（forward pass），
因此每一个中间值和每一个权重都能以具体数字查看。你输入的文本不会发送到任何服务器。

使用 SmolLM2-135M-Instruct 时，问题会先用模型的对话模板（ChatML）包起来，再切分成 token。
token 视图会显示标明说话者的特殊 token `<|im_start|>` 和 `<|im_end|>`；模型在回答末尾写出 `<|im_end|>` 时，生成就会停止。

**推荐在自己的电脑上运行**（见[两种使用方式](#两种使用方式)）。也有在线版（https://daisuke-us.github.io/llm-visual-step-debugger/），但它会向浏览器下载约 817 MB，不推荐使用。**绝对不要在手机或平板上打开。**

**安装指南与使用手册（Windows 11）：[English](docs/MANUAL.md) · [Español](docs/MANUAL.es.md) · [简体中文](docs/MANUAL.zh-CN.md) · [日本語](docs/MANUAL.ja.md)**

**界面规格（各页面的每个按钮、显示和行为）：[English](docs/WindowDetail.md) · [Español](docs/WindowDetail.es.md) · [简体中文](docs/WindowDetail.zh-CN.md) · [日本語](docs/WindowDetail.ja.md)**

**官方账号**（仅以下账号由作者运营）：X [@LLMStepDebugger](https://x.com/LLMStepDebugger) · YouTube [@LLMStepDebugger](https://www.youtube.com/@LLMStepDebugger)

![包含 3D 页面的分屏视图：GPT-2 刚刚选出“Latin”，接在“The word computer comes from the”之后。左上：3D · KV 螺旋，查询与每个缓存的键比较。右上：3D · 注意力梯田，第 3 块的所有头。左下：2D · 弧线，第 11 块的头 0 看向哪里。右下：停在采样的调试器，“Greek”和“Latin”几乎打平，各约 44%](docs/images/19-split-view-3d.png)

<sub>包含 3D 页面的分屏视图：GPT-2 刚刚选出“Latin”，接在“The word computer comes from the”之后。左上：3D · KV 螺旋，查询与每个缓存的键比较。右上：3D · 注意力梯田，第 3 块的所有头。左下：2D · 弧线，第 11 块的头 0 看向哪里。右下：停在采样的调试器，“Greek”和“Latin”几乎打平，各约 44%</sub>

![调试器：GPT-2 停在第 9 块的 Softmax，显示运算树、注意力概率、监视面板和下一个 token 的候选](docs/images/01-debugger.png)

<sub>调试器：GPT-2 停在第 9 块的 Softmax，显示运算树、注意力概率、监视面板和下一个 token 的候选</sub>

## 截图

![应用自带的分屏视图：一个窗口里同时显示同一次 GPT-2 运行的四个页面，暂停在计算“is”之后的词的途中。左上：调试器，停在第 2 块的 MLP 升维投影。右上：3D · 神经网络，已计算的楼层亮起。左下：2D · 热力图，每个头读取哪些 token。右下：分析 · Logit lens，每个块之后对下一个 token 的最佳猜测](docs/images/00-split-view.png)

<sub>应用自带的分屏视图：一个窗口里同时显示同一次 GPT-2 运行的四个页面，暂停在计算“is”之后的词的途中。左上：调试器，停在第 2 块的 MLP 升维投影。右上：3D · 神经网络，已计算的楼层亮起。左下：2D · 热力图，每个头读取哪些 token。右下：分析 · Logit lens，每个块之后对下一个 token 的最佳猜测</sub>

<table>
<tr><td width="50%"><a href="docs/images/05-3d-attention-terrace.png"><img src="docs/images/05-3d-attention-terrace.png" alt="3D · 注意力梯田：一次显示一个块的所有头；柱高 = 每个头读取每个缓存 token 的程度"></a><br><sub>3D · 注意力梯田：一次显示一个块的所有头；柱高 = 每个头读取每个缓存 token 的程度</sub></td><td width="50%"><a href="docs/images/06-3d-kv-spiral.png"><img src="docs/images/06-3d-kv-spiral.png" alt="3D · KV 螺旋：一个头的查询与每个缓存的键比较，再混合它们的值"></a><br><sub>3D · KV 螺旋：一个头的查询与每个缓存的键比较，再混合它们的值</sub></td></tr>
<tr><td width="50%"><a href="docs/images/07-3d-filter.png"><img src="docs/images/07-3d-filter.png" alt="3D · 过滤器：一个 token 的整个前向传播，每个块一块布，下一个 token 化作水滴落入杯中"></a><br><sub>3D · 过滤器：一个 token 的整个前向传播，每个块一块布，下一个 token 化作水滴落入杯中</sub></td><td width="50%"><a href="docs/images/03-2d-arcs.png"><img src="docs/images/03-2d-arcs.png" alt="2D · 弧线：查询的注意力去向，以及每个 token 的权重（红）和在输出中的份额（绿）"></a><br><sub>2D · 弧线：查询的注意力去向，以及每个 token 的权重（红）和在输出中的份额（绿）</sub></td></tr>
<tr><td width="50%"><a href="docs/images/04-2d-heatmap.png"><img src="docs/images/04-2d-heatmap.png" alt="2D · 热力图：一个块的头 × 缓存 token"></a><br><sub>2D · 热力图：一个块的头 × 缓存 token</sub></td><td width="50%"><a href="docs/images/14-2d-text.png"><img src="docs/images/14-2d-text.png" alt="2D · 文本：按注意力着色的长上下文，右侧列出排名靠前的键"></a><br><sub>2D · 文本：按注意力着色的长上下文，右侧列出排名靠前的键</sub></td></tr>
<tr><td width="50%"><a href="docs/images/08-experiment-scale.png"><img src="docs/images/08-experiment-scale.png" alt="实验 · 关闭或缩放组件：减弱、增强或反转若干个头，并与原始模型比较"></a><br><sub>实验 · 关闭或缩放组件：减弱、增强或反转若干个头，并与原始模型比较</sub></td><td width="50%"><a href="docs/images/09-experiment-steering.png"><img src="docs/images/09-experiment-steering.png" alt="实验 · 引导：在第 2 块加入 Love − Hate，用五种强度生成同一个提示词"></a><br><sub>实验 · 引导：在第 2 块加入 Love − Hate，用五种强度生成同一个提示词</sub></td></tr>
<tr><td width="50%"><a href="docs/images/02-network.png"><img src="docs/images/02-network.png" alt="网络：整个模型结构；注意力内部为 Scores → Softmax → Attention × Value"></a><br><sub>网络：整个模型结构；注意力内部为 Scores → Softmax → Attention × Value</sub></td><td width="50%"><a href="docs/images/15-debugger-smollm2-rope.png"><img src="docs/images/15-debugger-smollm2-rope.png" alt="使用 SmolLM2-135M-Instruct 的调试器：对话模板各 token 上的 RoPE 旋转角"></a><br><sub>使用 SmolLM2-135M-Instruct 的调试器：对话模板各 token 上的 RoPE 旋转角</sub></td></tr>
<tr><td width="50%"><a href="docs/images/11-weights.png"><img src="docs/images/11-weights.png" alt="权重：token 嵌入 wte（50,257 × 768）的热力图，附分布和精确数值"></a><br><sub>权重：token 嵌入 wte（50,257 × 768）的热力图，附分布和精确数值</sub></td><td width="50%"><a href="docs/images/12-analysis-logit-lens.png"><img src="docs/images/12-analysis-logit-lens.png" alt="分析 · Logit lens：每个块之后对下一个 token 的最佳猜测"></a><br><sub>分析 · Logit lens：每个块之后对下一个 token 的最佳猜测</sub></td></tr>
<tr><td width="50%"><a href="docs/images/13-analysis-mlp-neurons.png"><img src="docs/images/13-analysis-mlp-neurons.png" alt="分析 · MLP 神经元：一个块中最活跃的神经元"></a><br><sub>分析 · MLP 神经元：一个块中最活跃的神经元</sub></td><td width="50%"><a href="docs/images/10-home.png"><img src="docs/images/10-home.png" alt="首页：对话模板模式下的 SmolLM2-135M-Instruct，显示系统消息和用户消息、按颜色区分的 ChatML token，以及 GPT-2 与 SmolLM2 的对比表"></a><br><sub>首页：对话模板模式下的 SmolLM2-135M-Instruct，显示系统消息和用户消息、按颜色区分的 ChatML token，以及 GPT-2 与 SmolLM2 的对比表</sub></td></tr>
</table>

## 两种使用方式

| | **在自己的电脑上**（推荐） | **在线**：只需打开链接（不推荐） |
| --- | --- | --- |
| 方法 | 从 GitHub 获取代码，然后运行 `npm install`、`npm run download-model -- all`、`npm start` | 用 Chrome 或 Edge 打开 https://daisuke-us.github.io/llm-visual-step-debugger/ |
| 需要什么 | Git、Node.js 20 或更高版本、**约 2 GB 可用磁盘空间（推荐 5 GB 或以上）**、**8 GB 或以上内存（推荐 16 GB 或以上）**；显卡（GPU）可选 | 只需电脑（台式机或笔记本）上的 Chrome 或 Edge；**8 GB 或以上内存（推荐 16 GB 或以上）**，以及供浏览器存储用的**约 1 GB 可用磁盘空间（推荐 3 GB 或以上）** |
| 模型权重 | 用 `npm run download-model` 下载一次，保存为普通文件 | 每个模型第一次使用时从 Hugging Face 下载（GPT-2 约 548 MB，SmolLM2 约 269 MB） |
| 保存在哪里 | 项目文件夹中的 `public/models/`；Settings 页面显示完整路径 | 浏览器自己的存储区（Cache Storage）中。这不是能在资源管理器里看到的文件；Settings 页面显示它们来自的 Hugging Face 网址 |
| 保留多久 | 直到你删除这些文件 | 跨天也会保留，但清除网站数据、磁盘快满时浏览器释放空间，或在另一个浏览器中打开应用时会丢失，届时会重新下载 |
| 磁盘上的日志文件 | 有，在 `logs/` 中 | 没有（只有 Logs 页面） |
| 手机和平板 | 不支持 | **绝对不要在手机或平板上打开** |

> [!WARNING]
> **在线版总共要下载约 817 MB**（GPT-2 约 548 MB + SmolLM2 约 269 MB），保存在磁盘上的浏览器存储区中。
> 如果磁盘剩余空间不多，可能会被占满。请先确认剩余空间。不推荐在线使用本应用。
>
> **绝对不要在手机或平板上打开。** 它会下载约 817 MB，消耗大量移动数据流量和存储空间，而且不支持手机和平板。

**推荐从 GitHub 获取代码，在自己的电脑上运行**：大文件只需下载一次，能看到它们保存在哪里，出现问题时也会记录在日志文件中。不推荐使用在线版。

两种方式都需要台式机或笔记本电脑上的 Chrome 或 Edge：标签页大约使用 1–3 GB 内存。不支持手机和平板。

**内存（RAM）与速度**：8 GB 内存可以运行，但请先关闭其他应用。在一台 8 GB 内存的笔记本（Intel Celeron N5100，Windows 11）上，整台电脑的内存占用最高约 7.7 GB。16 GB 或以上会比较宽裕。在低端 CPU 上，一次生成可能需要几十秒到 2 分钟左右（在那台笔记本上，GPT-2 生成 20 个 token：CPU 129 秒，GPU 31 秒）。启用 GPU（**Settings → 计算设备 → GPU (WebGPU)**）大约快 4 倍。

任何操作系统（Windows、macOS 或 Linux）都可以运行，只要能运行 Node.js 和 Chrome 或 Edge。日常在 Windows 11 上使用，自动检查在 Linux 上运行。分步骤的手册是针对 Windows 11 编写的。

**用显卡（GPU）计算（可选）**：应用可以用显卡计算，但没有显卡也能用。默认使用 CPU，其结果已与 PyTorch 核对一致。GPU 计算通过浏览器的 WebGPU 进行（推荐 Chrome 或 Edge），两种运行方式都适用，GPT-2 small 和 SmolLM2 都能在 GPU 上运行。长提示词和 `Generate all` 会快很多，单步执行照常可用。

- **如何开启**：打开 **Settings → 计算设备**，选择 **GPU (WebGPU)**。应用会查找显卡并显示其名称（**找到 GPU：…**）。更改从下一次在 Home 开始的运行起生效；选择 GPU 时，每个页面的顶栏都会显示。
- **无法使用 GPU 时**：页面显示 **GPU 不可用**，并改用 CPU 计算。GPU 运行失败时，应用也会改用 CPU 继续并显示错误。在实验页面，**关闭或缩放组件** 和 **加入方向（引导）** 也使用 GPU；其他实验和改写了公式的运行始终使用 CPU。
- **如何检查**：同一页面上的 **比较 CPU 和 GPU** 会在 CPU 和 GPU 上各运行一次模型。差约 0.000001 是正常的（GPU 的加法顺序不同）；差大于 0.001 说明该 GPU 计算不正确，请改回 CPU。

GPU 计算只在下面三种显卡上测试过。在每一种上，GPU 生成的 token 都与 CPU 完全相同。其他显卡（NVIDIA、AMD、Intel 或 Apple）只要浏览器支持 WebGPU 应该也能运行，但尚未测试，可能有问题：可能无法运行、速度慢或数值错误。

| 显卡 | 测试用的电脑 | 与同一台电脑 CPU 相比的速度 |
| --- | --- | --- |
| AMD Radeon 680M（CPU 内置） | Ryzen 7 6800H 电脑 | GPT-2 约 3.8 倍，SmolLM2 约 4.7 倍 |
| AMD Radeon 8060S（CPU 内置） | AMD Strix Halo 电脑 | SmolLM2 约 3.6 倍 |
| NVIDIA GeForce GTX 1050 Ti（4 GB） | 电脑 | GPT-2 约 3.4 倍 |

每项速度只测了一次到几次，你的电脑上的数字会有所不同。

## 界面语言

界面可以用 **英语、西班牙语、简体中文或日语** 显示。用顶栏最右侧的 **EN | ES | 中文 | 日本語** 切换，
或在 Settings（设置）页面的“语言”面板中选择。无论浏览器是什么语言，默认都是英语；所选语言会保存在浏览器中。
切换语言只会重新绘制界面：已加载的模型、当前的运行和单步位置都保持不变。

权重名称（`q_proj`、`wte` 等）、公式、Q/K/V 等符号、模型的输入和输出，以及 Logs（日志）页面仍为英语。
**无论界面是什么语言，提示词都请用英语输入。** 两个模型几乎只学习过英语文本，其他字符会被拆成字节 token，
输出通常没有意义（Home 页面会显示警告）。

## 在自己的电脑上运行

分步骤的安装指南（安装 Git 和 Node.js、下载模型、启动和停止应用、故障排除）请看手册：
**[docs/MANUAL.zh-CN.md](docs/MANUAL.zh-CN.md)**（Windows 11）。简要步骤如下：

```bash
npm install
npm run download-model                  # 可选：把 GPT-2（约 548 MB）保存到 public/models/gpt2/
npm run download-model -- smollm2       # 可选：把 SmolLM2-135M-Instruct（约 269 MB）保存到 public/models/smollm2-135m-instruct/
npm start                               # 构建应用并打开 http://localhost:5173
```

> **Windows 11 上出现“无法加载文件 npm.ps1，因为在此系统上禁止运行脚本”？** 这在新的 Windows 11 电脑上非常常见。npm 已经安装，只是被 PowerShell 的默认设置拦住了。运行一次 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`，回答 `Y`，然后重新打开 PowerShell（或者把 `npm` 换成 `npm.cmd`）。带截图的说明见[手册第 2-3 节](docs/MANUAL.zh-CN.md)。

`npm start` 每次启动时都会构建应用（需要几秒），所以运行的总是你手上的代码；按 `Ctrl + C` 停止。如果要修改代码，请改用 `npm run dev` 启动开发服务器，文件一改页面就会自动重新加载。

`npm run download-model -- all` 会同时保存两个模型。如果跳过 `download-model`，应用会在第一次选择某个模型时从 Hugging Face 下载文件，
并保存在浏览器缓存中。也可以在 Home 页面加载 GPT-2 或 SmolLM2 的 `model.safetensors` 文件（结构由权重名称自动判断）。

模型文件在使用前会经过检查：从 Hugging Face 的固定版本下载；每次读取时都将每个文件的 SHA-256 与官方文件比较；含有隐藏数据、缺失数据或 NaN 值的 `.safetensors` 文件会被拒绝。打开自己的文件时，应用会提示其来源未知，并在使用前询问。

切换模型会丢弃当前的运行并释放旧的权重；内存中同一时间只有一个模型（约 0.5 GB）。

停止时，在命令窗口按 Ctrl + C，并关闭应用的浏览器标签页（模型位于标签页的内存中，关闭标签页后才会释放）。

### 更新到最新版本

GitHub 上的应用会不断加入修复（包括所用依赖库的安全修复）和新功能。你电脑上的副本不会自动更新，所以请**每次使用前**更新，至少在新版本发布时更新。先停止应用（`Ctrl + C`），然后在应用文件夹中运行：

```bash
git pull        # 从 GitHub 获取最新代码（显示 "Already up to date." 表示没有新内容）
npm install     # 添加或更新新版本需要的依赖库（没有变化时很快结束）
npm start
```

下载到 `public/models/` 的模型会保留，无需重新下载。想知道改了什么，请看 [CHANGELOG.md](CHANGELOG.md)（英文）或 [Releases 页面](https://github.com/Daisuke-US/llm-visual-step-debugger/releases)。如果 `git pull` 显示 "Your local changes … would be overwritten" 而停止，什么都没有丢失：请看[手册第 6-3 节](docs/MANUAL.zh-CN.md#6-3-更新到最新版本)。

## 页面

| 页面 | 显示内容 |
| --- | --- |
| Home（首页） | 模型选择（GPT-2 / SmolLM2-Instruct）及逐部件对比表；提示词（SmolLM2-Instruct：用对话模板包装的系统消息和用户消息，或不用模板的纯文本）；按角色着色的实时分词（附各角色的 token 数和输入合计）；带有各模型默认值的采样设置（数值始终在模型可用的范围内，见下文）；三种开始方式：**Step from the start**（从头单步执行）、**Run to breakpoint**（运行到断点）、**Generate all**（全部生成）（位于页面顶部）；提示词下方有只读的 **Output**（输出）框，显示生成的文字 |
| Debugger（调试器） | 逐个执行每个 token 的运算（GPT-2 为 149 个，SmolLM2 为 395 个），包括 RoPE 及其旋转角，以及按共享的键值头着色的分组查询注意力头：带断点的运算树（含断点的块带有 **BP** 标记；正在运行的块也可以点击折叠）、当前运算的张量、注意力图、显示精确数值的监视面板、时间线、下一个 token 的候选及 **抽签条**（按候选概率划分 0–100% 的条带，并标出随机数 r 落在哪里）、**自动单步**，以及 **Where you are**（当前位置）——Network 结构图的缩小版，当前块和当前运算会被填充 |
| Network（网络） | 整个模型结构及参数量，块结构图中高亮当前运算。注意力内部拆成 **Scores**（QKᵀ/√d）→ **Softmax**（总和为 1 的概率）→ **Attention × Value**（注意力 × 值 (V)） 三个方框，Softmax 画得格外醒目 |
| 2D | 用平面方式显示同一个注意力，缓存中的所有 token 都在一个画面内，并与调试器的单步同步。**Arcs**（弧线）：从查询到每个键的弧线。**Heatmap**（热力图）：头 × token（或块 × token）。**Text**（文本）：按注意力着色的上下文文本 |
| 3D | 用两个 3D 视图显示 KV 缓存，并与调试器的单步同步。**Attention terrace**（注意力梯田）：一次显示所有头，每个头一条通道，每个缓存的 token 一根柱子，柱高 = 注意力权重，前面是缓存的 K 和 V 方块。**KV spiral**（KV 螺旋）：一步一步看一个头，缓存每个 token 向上盘旋一级，查询与每个键比较（管子粗细表示权重），值混合成该头的输出向量。附有上下文窗口（已用 / 上限，80% 起为琥珀色，95% 起为红色）、KV 内存、每个 token 的计算时间和每个 token 读取键次数的仪表。点击柱子或方块后打开 **查看计算过程**，可以用本次运行的实际数值逐步看到它的权重是怎么得出的：q·k、÷ √d_k（分数）、exp、整行之和、权重，每一步都与模型自己的数值核对。**Filter**（过滤器）：把一个 token 的整个前向传播画成滴滤咖啡壶，每个块一块布（残差流，token × 维度），下一个 token 是一滴水，落入装着目前回答的杯子；液滴的路径是一条黄线，在每个已算完的块上经过新 token 反应最强处（最关注的 token × 该块改变最大的维度），并淡淡地保留前 3 个 token 的轨迹；点击黄色的布可查看该块的运算，也可以把任意一块布单独放大显示（**④ 单块**）。塔的第 n 块和 Attention terrace 的第 n 块是同一个块，点一下即可来回跳转。**Neural net**（神经网络）：把整个网络画成一座塔，每个块一层，包含最新 token 的注意力头、残差流和全部 MLP 神经元，单步执行时依次点亮；点击神经元可画出它最强的连接（权重 × 值）；固定神经元后可以关闭它们（设为 0 或平均值）并查看下一个 token 的概率如何变化，或在两个提示词上比较它们的值。在塔上即可操作：双击神经元或点击其标签上的 📌 按钮可固定或取消固定，右键单击打开菜单。“最活跃的神经元”卡片列出某个块的前 5 个神经元，每行可固定，也可一次固定前 3 个，并在塔中点亮这些柱子（最多 20 个固定） |
| Weights（权重） | 所有参数张量（GPT-2 为 148 个，SmolLM2 为 272 个）：热力图、可缩放到单个数值、分布、数值表 |
| Analysis（分析） | Logit lens、一个块中的所有注意力头、最活跃的 MLP 神经元 |
| Experiment（实验） | 十六个标签页，分为七组（关闭组件、改写公式、方向、读取内部、输入、输出、训练学生；手机上为分组菜单）。**关闭或缩放组件**：把注意力头、某个块的整个注意力或其 MLP 乘以一个系数（×0 = 关闭、×0.5、×2、×−1 等），再与原始模型比较：两段文本、每个 token 的概率、最高的候选。**加入方向（引导）**：把两个提示词之差（例如 Love − Hate）加到某个块的残差流上，比较不同强度下的文本。**寻找方向**：由两组句子（例如正面和负面）构建这样的方向，并看它在哪个块把两组分得最开。两种运行都可以在调试器中逐步执行。另有 **替换数值（激活修补）**，以及六个带 3D 视图的研究：**贡献分解**、**归纳头**、**输入重要性**、**表示轨迹**、**事实记忆**、**位置**（见下文），以及 **逐个关闭头**（逐个关闭每个头、注意力和 MLP 并排序，带 3D 头之塔）和 **注意力汇聚**，以及处理输入输出文本的 **分词** 和 **抽样**，以及让两个极小的学生学习模型下一个词元分布的 **知识蒸馏**（见下文）。**如果（公式）**：像调试器一样改写模型的公式，在同一文本上与原模型比较（KL、熵、排名、第一次不同的位置、模型内部），对公式中的一个数做扫描，并导出分析用结果（JSON + CSV，英文键，不取整）。所有结果都可保存为供 Excel 使用的 CSV |
| Logs（日志） | 应用的日志：筛选、复制、下载、记录级别 |
| Settings（设置） | 界面语言；每个模型文件从哪里读取（本地文件、浏览器缓存或 Hugging Face）及其完整路径或 URL；每个文件的安全检查结果和 SHA-256；浏览器存储使用量，以及从浏览器缓存中删除模型或清空缓存的按钮 |

## 生成设置

Home 上的每个数值都保持在已加载模型可用的范围内。输入超过上限的值会立即变成上限；输入时可以清空输入框，离开输入框时会填入下限。
范围显示在每个输入框下方。

| 设置 | 范围 |
| --- | --- |
| Max output tokens（最大输出 token 数） | 1 到（上下文长度 − 提示词 token 数）：GPT-2 的上下文为 1,024，SmolLM2 为 8,192。例如显示为 `最多可输出 1,015`（鼠标悬停显示 `上下文 1,024 − 提示词 9`）。低于模型默认值（20 / 128）时输入框变红，并出现带 **恢复默认值** / **设为最大值** 按钮的警告 |
| Temperature（温度） | 0 – 3（0 = 总是取概率最高的 token） |
| Top-k | 0 – 词表大小（50,257 / 49,152）；0 = 关闭 |
| Top-p | 0 – 1 |
| Seed（随机种子） | 0 – 4,294,967,295 |

Experiment 页面的输出 token 数保持在 1 – 200 之间。

## Experiment：关闭、缩放与引导

Experiment 页面显示一张“块 × 注意力头”的表，以及每个块的整个注意力输出（Attn）和 MLP。
点击一个单元格即可关闭该部件：它的输出在加到残差流之前被替换为 0（零消融）。残差连接保留，因此模型就像只缺少这个部件一样运行。
点击块编号可切换该块的所有头，点击头编号可切换所有块中的这个头。对于 SmolLM2，还可以一次点击切换整个键值组（3 个查询头）。

除了关闭部件，还可以把它的输出乘以一个**系数**：在工具栏中选择 ×0（关闭）、×0.5、×2、×−1，或 −5 到 5 之间的任意值，
然后点击单元格。每个单元格会显示其系数和颜色（红色 = 关闭，橙色 = 减弱，蓝色 = 增强，紫色 = 反转）。用同一个系数再点一次即可恢复。

**▶ Compare**（比较）用相同的提示词、设置和随机种子（默认温度 0）运行原始模型和关闭了部件的模型，然后显示：

- 两段生成的文本，第一个不同的 token 标为红色；
- 原始文本中每个 token 在两个模型中的概率，以及两个分布的 KL 散度。为此，关闭了部件的模型会一次读入原始文本，
  因此即使两段自由生成的文本已经分开，每个位置仍能比较；
- 所选位置上两个模型的前 5 个候选。

**Open in Debugger**（在调试器中打开）可以逐步执行关闭了部件的运行。被关闭的运算在树中标为 **OFF**，对应的头被划掉，
候选旁边会显示原始模型的概率（在两段文本仍相同时）。Network 页面会把这些部件显示为灰色。只要有部件处于关闭状态，
从 Home 开始的运行也会使用它们；Home 会在开始按钮旁边提示。关闭的部件按模型保存在浏览器中。

**Example**（示例）按钮会载入可解释性研究中的经典任务
`When Mary and John went to the store, John gave a drink to`（Wang 等，2022，“Interpretability in the Wild”）。
GPT-2 small 的回答是 ` Mary`（44.6%）。使用 GPT-2 时，另有两个按钮可关闭该论文中发现的头组
（概率在 CI 中用 PyTorch 测得，`scripts/reference.py`）：

| 关闭的部件 | p(` Mary`) | p(` John`) |
| --- | --- | --- |
| 无 | 44.6% | 6.0% |
| 名字搬运头（name mover）9.6、9.9、10.0（把名字复制到输出） | 25.2%（` them` 变成第一名） | 6.3% |
| S 抑制头（S-inhibition）7.3、7.9、8.6、8.10（抑制重复出现的名字） | 34.2% | 15.5% |
| 只关闭头 9.6 和 9.9 | 47.5%（其他头接替了工作） | 4.7% |

比较 10 个新 token 所需时间约为生成一次的三倍（原始模型的运行、关闭部件后的运行，以及读入文本的一遍）。

### 引导（steering）

**Add a direction (steering)**（加入方向（引导））标签页会把一个方向加到残差流上（activation addition，Turner 等，2023）。
输入 **方向 A** 和 **方向 B**（简短的提示词；B 可以留空，此时用空格填充）。在所选的块上，把各自的残差流按 token 取平均，
向量就是 A − B。然后用相同的设置和随机种子，以五种强度（−最大、−最大/2、0、+最大/2、+最大）或以 0 和一种强度生成提示词，
在进入该块的残差流中，除第一个位置外的每个位置都加上 强度 × 向量。

- 向量卡片显示向量的长度和该块残差流的平均长度，以及它最能提高和降低的 token。2D 示意图显示 A、B，以及每个强度把提示词推到哪里。
- 点击某一行，可以逐个 token 地把该强度与强度 0 比较，也可以在调试器中打开它，接收向量的运算会标为 **STEER**。
- 示例是在 GPT-2 上挑选的：在第 6 块从 `I think that you are` 加入 Love − Hate（+0.5 时写出“a good person”），
  在第 4 块从 `Today I feel` 加入 Happy − Sad，在第 4 块从 `I went up to my friend and said` 加入 ` weddings`
  （+0.5 时写出“the best wedding ever”）。
- 向量的长度与残差流本身差不多，所以强度达到 2 以上时文本会变成重复的词；默认的最大强度为 1。引导只用于从这个标签页开始的运行。

### 寻找方向

**Find a direction**（寻找方向）标签页用两组句子而不是两个词来构建方向（均值之差）。在 A 组和 B 组中每行写一句（或选一个示例：正面／负面、过去／现在、疑问句／陈述句、英语／法语），然后按 **▶ 寻找方向**。每个句子运行一次；在每个块边界取其残差流中的一行（最后一个 token，或 token 的平均），方向就是 A 的平均 − B 的平均。

- **各边界把两组分开的程度**：分离度（两组投影平均值之差 ÷ 离散程度，类似 Cohen 的 d）和留出准确率（依次留出每个句子，用其余句子的方向判断它）。★ 标出可用于引导的最佳边界。
- 2D 条带和 3D 视图显示句子沿方向的分布（左右为方向，另外两个轴是其余部分的主方向），并有从 B 的中心指向 A 的中心的箭头。◀ ▶ 逐个切换边界。
- **试一个新句子** 显示不在任何组中的句子落在哪一侧：方向可以当作简单的分类器。
- **用这个方向引导 →** 用它（在其块上）代替 A − B 打开引导标签页；**叠加到轨迹上 →** 在表示轨迹标签页中把它画成箭头，并按所在一侧给点着色。

### 带 3D 视图的研究

另外六个标签页在已加载的模型上运行可解释性研究中常用的方法。每个都同时显示精确的数字（热力图、表格）和相同数字的 3D 视图；在其中一个中选择，另一个中也会被选中。

- **贡献分解**（direct logit attribution，Elhage 等，2021）：运行一次提示词，把答案的 logit（或“答案 − 对比答案”）分解为每个头和每个 MLP 直接写入的份额。3D 视图在“块 × 头”的地面上为每个头立一根柱子，并用一条线显示累计值。**关闭这个头并比较 →** 会打开第一个标签页并关闭该头。
- **归纳头**（Olsson 等，2022）：把一段随机 token 序列连续输入两次。在第二遍中从每个 token 看向第一遍里同一 token 之后那个 token 的头，归纳分数会很高，第二遍的损失也会下降。3D 视图把最强的注意力画成两段序列上方的拱线。**关闭这个头后再次运行** 可以看到损失上升了多少。
- **输入重要性**（遮挡）：把提示词的 token 逐个替换为空格（或删除），测量答案概率的变化，并以 3D 曲面显示每个块的残差流变化。
- **表示轨迹**：把最后一个 token（或所有 token）的残差流投影到三个主方向（PCA）上，画成穿过各块的路径；logit lens（nostalgebraist，2020）显示每个块排第一的 token。输入提示词 B 会画出第二条路径以便比较。
- **事实记忆**（因果追踪，Meng et al.，2022）：给一个事实（“Bill Gates was the founder of” → “ Microsoft”）的主语加噪声，让模型忘掉它；然后从干净运行中一次放回一处（某个 token 上某块的输出、MLP 或注意力）。token × 块的图和 3D 地形显示答案在哪里恢复。
- **位置**：同一个单词放在几个位置时向量如何变化，同样的词用两种顺序（“Mary gave John a book” / “John gave Mary a book”），以及在 3D 中模型如何保存位置：GPT-2 学到的位置嵌入绕成螺旋；SmolLM2 按位置旋转成对的维度（RoPE）。
- **分词**：把同一件事的几种写法（2 + 3 = / 2+3= / two plus three is、末尾的空格、大写、其他语言）每行一种排列，比较词元的切分、
  下一个词元的前几名和答案的概率，还能看到字符、UTF-8 字节和词元的对应。也可以把文本以不寻常的方式切分后输入
  （逐字符、逐字节或按 | 的位置），看模型是否仍预测相同的下一个词元。
- **抽样**：用同一个提示、最多 3 个抽样设置多次生成（每次换一个种子）：第一个词元是否按概率被抽中、出现了哪些文本及次数
  （distinct-2）、温度滑块，以及显示各次在哪里分叉的 3D 树。
- **知识蒸馏**（第 1 级）：把已加载的模型当作教师，在一个提示上读取一次；它下一个词元概率最高的 K 个成为候选。
  学生 A 只学教师的第 1 名，学生 B 学候选内教师的整个分布（蒸馏温度 T 与生成温度分开）。更新 1、10、100 次或自动更新，
  比较条形和 KL 曲线：A 一开始更接近，随后押注在一个词元上，而 B 保留了其余候选。
  之后可把 A 的第 1 名或按 B 的概率抽中的词加入文本，逐词继续到句子结束。学生每次只模仿一个输入，不涉及其他句子。

这些标签页不会改变模型；模型保持加载期间结果会保留。

### 逐个关闭头、注意力汇聚

- **逐个关闭头**：不再手动挑选组件，而是逐个关闭每个头、每个块的整个注意力和每个 MLP（GPT-2 small 运行提示词 144 + 24 = 168 次，SmolLM2 为 270 + 60 = 330 次），把答案概率（填写第二个答案时为 logit 差）的变化画成块 × 头的热图、排序列表和 3D 头之塔。**设为 0** 去掉组件的输出；**设为均值** 用它在提示词中的平均值代替，对模型的破坏较小。**与贡献分解对比** 把每个组件的直接份额与总体效果并排显示：差距大说明该组件主要通过后面的块起作用。选中组件后按 **关闭此组件并比较文本 →** 可查看没有它时生成的文本。
- **注意力汇聚**（attention sink，Xiao et al.，2023）：没有可看的内容时，许多头会把注意力放在第一个 token 上。块 × 头的热图显示每个头对第一个 token 的平均注意力（点击某个头可查看其注意力）；然后在前面加上 `<|endoftext|>`、以及对所有头隐藏第一个 token 各运行一次，比较答案的概率。另有表格显示第一个 token 的向量在每个块处比其他 token 长多少倍。仅 2D。

### 追踪一个词元，保留一个结果来比较

- **追踪一个词元**：在“关闭或缩放组件”和“引导”的比较中，按前 5 名表格中词元旁的 ⌖，或输入一个词元（带开头空格的 `␣Tokyo`，或按 ID 输入 `#11790`）。表格会显示它在每个位置、两次运行中的概率和在整个词表中的排名，即使远在前 5 名之外（“<0.01%”不是 0；排名显示它掉到了多低）。“分析 → Logit lens”也有同样的输入框：显示所选列在每个深度的概率和排名，以及每个格子里的排名。
- **保留此结果**：在内存中保留一次比较（不保存）。下一个结果会显示所选位置同一词元在保留结果和当前结果中的概率以及变化（百分点），柱子上用黄色标记显示保留的值。输入文本不同时会提示；加载另一个模型时自动解除。

### 把结果保存给 Excel（CSV）

标签页行右端的 **保存 CSV** 会保存当前标签页的最后结果，**复制表格** 则以可粘贴到 Excel 或 Google 表格的形式复制相同内容。
文件分为四个块：**[1] 输入**（提示词、词元、设置）、**[2] 改动之处**（组件和倍数、引导方向、激活修补的方向等）、
**[3] 输出**（原始与改动后的输出，或下一个词元的前几名）和 **[4] 模型内部**（每行一个值的长表：按词元、按头、按块 × 位置等，
可直接用于筛选和数据透视表）。**保存实验记录** 保存每次运行一行的记录（日期、模型、实验、提示词、改动、两个输出、主要结果），
便于在一张表中比较多次运行。文件为带 BOM 的 UTF-8，用 Excel 打开中文也不会乱码；概率写为 0 – 1。“复制表格”旁边的**复制实验条件**把当前结果的条件复制为文本（每行一个 `key: value`，键为英文：版本和提交、模型、输入格式、计算设备、实验、设置和改动；取消“包含输入文本”可省略提示文本）。在引导标签页，这一行还显示 CSV 包含的范围（**已生成 5/5 · 详细比较 2/4**）和**计算其余全部**。

## 数值旁的定义与录制模式

一些数值（答案恢复率、KL、logit、余弦、向量长度、注意力权重、值的贡献、温度）旁有小的 **ⓘ**：悬停显示一行定义，点击在帮助中打开完整定义（页面规格 0-6）。顶部栏的**录制模式**（或 **Alt+R**）为上课和录屏隐藏 CPU／内存仪表、版本一行和灰色的小号辅助说明；▾ 菜单还可以关闭悬停提示、放大主要数字。结果和设置不变。

## 运行条件：与默认值有何不同

顶部栏始终显示已加载模型的条件是**默认设置**还是**有更改（N）**。点击可列出所有与默认值不同的条件（默认值、当前值，以及作用于所有运行还是仅实验页面），一个按钮即可全部恢复。启动时若恢复了上次的设置，会短暂显示提示。提示词、实验日志、其他模型的设置、显示设置和 CPU / GPU 的选择不计入，也不会被重置。

## 上下文窗口仪表

每个页面顶栏的正下方都有一条栏，显示模型的上下文窗口用了多少（GPT-2 最多读取 1,024 个 token，SmolLM2 为 8,192）：紫色是系统消息，蓝色是提示词，绿色是已生成的 token，斜线部分是本次运行还可能写出的 token（最多到 Max output tokens）。用到 80% 时变为琥珀色，95% 时变为红色。在 Home 上它会预览下一次运行，如果仅提示词就放不下，会给出警告。**Reset**（清空）会清空上下文：丢弃当前运行（文本、KV 缓存和步骤），保留 Home 上的提示词。

## 调试状态栏

每个页面的菜单下方都有一栏，显示目前的文本（每个 token 一个小块，正在计算的 token 带边框；对话模型的系统消息折叠成一个小块）和单步按钮。
调试器停在哪里（`Token #3/20 · Block 5 · Softmax · op 53/149`）显示在窗口右下角的状态栏中，正在运行的版本（`v1.0.0 · 分支 · @ 提交 · 日期`）显示在左下角。
版本右侧按从新到旧显示最近 3 次操作，带时间和页面名（`🖱 15:42:07 实验 › 「▶ 比较」 ← 15:41:55 实验 › 最大输出 token 数 → 12 ← …`），因此截图也能看出刚才做了什么。悬停可查看最近 10 次；每次操作也会写入日志。有运行时，第二行还会显示该运行开始时的设置（`⚙ 最大输出 token 数 40 · 温度 0 · Top-k 40 · Top-p 0.95 · 种子 42`）。
点击某个 token 或位置即可打开调试器。

## 自动单步

顶栏的 **⟳ Auto**、调试器工具栏的 **⟳ Auto step (1s)** 或 **A** 键会每秒按一次“单步进入”（Step into），这样无需一直按着键也能观察模型工作。
运行期间，窗口带有橙色边框，顶栏显示 **AUTO** 标记、节拍条和 **■ Stop**（停止）。遇到断点、运行结束，或按下其他任何单步命令、Esc 或 A 时会停止。

## 改写公式

![改写公式：GPT-2 停在 Block 5 › GELU 激活，打开 ✎ 改写公式，为所有块输入 `max(u, 0)` 代替 `gelu(u)`](docs/images/17-debugger-formula-edit.png)

在调试器中，公式右侧的 **✎ 改写公式** 可以改写一个运算，看模型的行为如何变化：选择一个变体（GELU → ReLU、无残差、softmax 温度 2、不 ÷√d、无位置嵌入等），或自己写右边，例如 `max(u, 0)` 或 `x + 0.5*m`。公式对每个值分别计算，所以形状不会改变；只能使用该运算输入的名称、数字、`+ - * / ^`、括号和固定的函数。其他字符无法输入，错误会在运行前标出位置（公式由应用自己读取，不执行 JavaScript）。**应用** 后，用改写后的公式从第一个词元重新运行同一个提示（一个块或所有块）。未改写的模型在相同词元上同步运行，所以每个运算都能以“改写后 / 原来 / 差”显示，调用栈标出变化扩散到哪里，横幅显示两段生成文本。**↺ 恢复原公式** 可撤销。有些变体带滑块（位置 × α、用 ÷ c 代替 ÷√d、残差的 α·x + β·F）。它只改变这次运行的计算，不改变权重：不是用新公式重新训练的模型。改写后的运行会在底部状态栏显示 **✎ 已改写**，即使选了 GPU 也在 CPU 上计算；实验页面保持原公式。最多可以同时开启 6 项改写（对所有块的改写也算 1 项）：调试器上方的 **已改写的公式** 列表列出每一项（运算、范围、原公式 → 改写后的公式），带开/关、✎（修改公式）和 ✕（删除）。关闭的改写会保留公式，无需重新输入即可恢复；在按 **▶ 应用并从头运行** 之前，更改显示为“尚未应用”；**↺ 全部关闭并运行** 回到原公式。第 7 项改写，或对同一运算范围重叠的改写（例如所有块和块 5），会被拒绝并说明原因。

**两种应用方式：** **▶ 应用并从头运行** 用改写后的公式从第一个 token 重新运行同一提示。**▶ 从这里应用** 保留正在单步运行的这次运行，此后计算的每个运算都使用新公式（本 token 中已经过的运算从下一个 token 开始）。已计算的步骤和为之前 token 缓存的 K、V 仍保持计算时的公式，因此结果可能与从头运行不同；列表会显示每次更改从哪个 token 的哪个运算开始。在 GPU 上，正在计算的 token 保留 GPU 的结果，更改从下一个 token 开始，在 CPU 上计算。

![同时开启 6 处改写：已改写公式列表分两列显示 6 / 6 ON，下方并列改写后与原始的两段生成文本](docs/images/18-debugger-formula-six.png)

## 断点

![GPT-2 停在断点处：Block 9 › Softmax 上的红色圆点、第 9 块的 BP 1 标记、运算上的 ▶，以及它的注意力图和精确数值](docs/images/16-debugger-breakpoint.png)

<sub>GPT-2 停在断点处：Block 9 › Softmax 上的红色圆点、第 9 块的 BP 1 标记、运算上的 ▶，以及它的注意力图和精确数值</sub>

断点的用法与程序调试器相同。先开始一次运行（例如 Home 上的 **Step from the start**），然后：

1. **设置断点**：在调试器左侧的树中，点击运算左边的圆点（●）。红色圆点就是断点，再点一次即可取消。块所在行的圆点会停在该块的第一个运算。树下方的 **Break on op in every block**（在每个块的此运算处中断）可以一次在所有块的同一个运算（例如 Softmax）上设置断点。含有断点的块会显示 **BP N** 标记（N = 个数），即使块被折叠也能找到。
2. **运行到断点**：点击 **▶ Continue** 或按 **F8**（新开始一次运行时，用 Home 上的 **Run to breakpoint**）。模型会不停顿地逐个计算运算，直到遇到断点。
3. **停在那里**：树中该运算标有 ▶；中间面板显示该运算的张量（注意力运算显示注意力图），监视面板显示精确数值，状态栏显示位置，例如 `Token #3/20 · Block 5 · Softmax · op 53/149`。其他页面（Network、2D、3D、Weights、Analysis）也显示同一时刻。之后可以用 → ↓ ↑ 逐步执行，或再按 **F8** 运行到下一个断点（下一个 token 也会在同一个运算处停下）。自动单步遇到断点也会停止。

从 Home 开始新的运行时，断点会保留。

## 调试器按键

| 按键 | 作用 |
| --- | --- |
| → 或 F11 | 单步进入（一个运算） |
| ↓ 或 F10 | 单步跳过（执行完当前块） |
| ↑ 或 Shift+F11 | 单步跳出（运行到选出 token 为止） |
| ← | 后退一个运算（在当前 token 内） |
| N | 下一个 token |
| F8 | 继续运行到下一个断点 |
| Esc | 暂停 |
| A | 打开 / 关闭自动单步（每秒单步进入一次） |

这些按键在 Debugger、Network、2D、3D、Weights 和 Analysis 页面都有效，单步时这些视图会随之更新。
在 Weights 页面，**Follow debugger**（跟随调试器，默认打开）会显示当前运算使用的权重矩阵；单步停下 0.2 秒后才切换，因此按住按键时不会反复重绘大矩阵。

## 日志

- 应用内：**Logs** 页面（筛选、复制、下载）。默认记录级别为 `info`，`debug` 还会记录每个运算和每个命令。
- `npm start` 运行期间的磁盘文件：`logs/app-YYYY-MM-DD.log`（浏览器的日志会发送到本机运行的应用服务器）。
- 模型下载：`logs/download-model.log`。

## 工作原理

- `src/engine/models.ts` 列出模型；`src/engine/weights.ts` 读取它们的文件（本地文件 → 浏览器缓存 → Hugging Face）。`src/engine/integrity.ts` 根据 `src/engine/modelManifest.json` 检查这些文件。
- `src/engine/tokenizer.ts` 随模型切换分词器：GPT-2 的字节级 BPE（通过 `js-tiktoken`），或读取 SmolLM2 `tokenizer.json` 的
  `src/engine/bpe.ts`（先把数字逐个拆开，再做字节级 BPE）。
- `src/engine/model.ts` 包含共用的数学运算和 GPT-2 的前向传播，`src/engine/llama.ts` 是 SmolLM2 的。两者都是每个运算后暂停一次的生成器。
  之前 token 的行会被保留，所以每个新 token 只计算自己的那一行，而每一步仍显示完整的 `[token 数, 维度]` 张量。
  界面会显示这个缓存：在调试器中，从之前 token 复用的行为灰色，一条绿线标出本次计算的行；Analysis 的 logit lens 把列标为 NEW 或 CACHED，只计算新列。
- `src/engine/session.ts` 是调试器本体：用于后退的历史、断点、单步跳过 / 跳出。
- `src/engine/attn2d.ts`、`kv3d.ts` 和 `filter3d.ts` 为 2D、3D 和 Filter 视图准备数据；3D 场景位于 `src/ui/three/`（three.js）。
- `src/ui/i18n/` 存放界面文字：每种语言一个字典（`en.tsx`、`es.tsx`、`zh.tsx`、`ja.tsx`）。其他语言的类型与英语相同，
  因此缺少或多出的键会导致类型检查失败，`tests/i18n.ts` 也会检查它们。
- `src/engine/ablation.ts` 保存一次运行中关闭的部件，前向传播会读取它。`src/engine/compare.ts` 分段运行 Experiment 页面的比较
  （两次生成，再一次读入文本），以保证页面不卡顿。
- `src/engine/direction.ts` 由两组句子在每个块边界构建方向（均值之差），并计算分离度和新句子的判断。
- `src/engine/steering.ts` 构建引导向量，按各强度生成，并把每个位置与强度 0 比较。
- `src/engine/gpu/` 在 GPU（WebGPU）上运行两个模型的前向计算：每个运算的 WGSL 着色器（`kernels.ts`）、一次算完整个 token 并把所有中间结果复制回 CPU 的处理（`run.ts`，GPT-2 和 Llama 的计算分别在 `gpt2.ts` 和 `llama.ts`，上面的生成器据此按顺序给出同样的运算），以及 Settings 页面的 CPU/GPU 比较（`check.ts`）。

## 用 PyTorch 核对数值

```bash
pip install torch transformers safetensors tokenizers
python scripts/reference.py                    # 真实的 GPT-2（需要 public/models/gpt2/model.safetensors）
python scripts/reference.py --model smollm2    # 真实的 SmolLM2-135M-Instruct、其分词器和对话模板（需要 public/models/smollm2-135m-instruct/）
npm test
```

在任一命令后加上 `--random`，即可使用相同结构的随机权重（无需下载）。
`npm test` 还会用一个与 SmolLM2 设置相同的小分词器（`tests/data/tiny-tokenizer.json`，由 `scripts/tokenizer_fixture.py` 生成），
把 tokenizer.json 读取器与 Hugging Face 的 `tokenizers` 库进行比较。
CI 会用两个模型的真实权重运行全部检查。
关闭部件时（若干个头、整个注意力输出和一个 MLP）的 logits 会与做同样处理的 PyTorch 钩子比较；使用真实 GPT-2 时，还会检查 Experiment 页面示例中 ` Mary` 的概率。
每个块的输出、注意力概率和 logits 必须与 Hugging Face `transformers` 的结果在最大值的 1e-4 以内一致（通常一致到约 1e-6）。
GitHub Actions 在每次修改代码的 push 时用真实的 GPT-2 权重运行这项检查（`.github/workflows/ci.yml`；只改文档时会跳过）。

## 关于本项目

这是一个个人项目，目的是帮助理解 LLM 内部工作的基本原理。
由于是个人项目，不接受 pull request。提问、想法和使用心得，欢迎发到 [Discussions](https://github.com/Daisuke-US/llm-visual-step-debugger/discussions)。bug 报告和功能建议请提交 issue。回复可能需要一些时间。如果想修改，欢迎在 [PolyForm Noncommercial License 1.0.0](LICENSE) 的范围内（仅限非商业用途）fork 使用。

本项目完全是个人项目，不隶属于任何公司或组织（包括作者的雇主），也未获得它们的认可或委托。

### 在学校、大学或实验室使用？

如果你在课堂、课程、学校、大学或研究实验室中使用这个工具，非常希望你能告诉我该机构的名称（以及所在国家）。请通过 issue 告诉我，只需名称和国家即可。仅在获得你的许可后，我可能会以概括的方式提及，例如"在美国、欧洲和澳大利亚的大学中使用"。

## 如何引用

如果你在教学或研究中使用本工具，或撰写关于它如何构建的文章，请引用论文
[Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents](paper/building-an-llm-visual-step-debugger-with-claude-and-codex.md)（英文，Version 1.0，2026-12-23，[PDF](paper/building-an-llm-visual-step-debugger-with-claude-and-codex.pdf)，DOI [10.5281/zenodo.25491369](https://doi.org/10.5281/zenodo.25491369)）。
仓库页面右侧的 **Cite this repository** 按钮也能以 APA 和 BibTeX 格式给出同样的引用信息。
如果还想注明软件本身，请使用软件的 DOI [10.5281/zenodo.25567082](https://doi.org/10.5281/zenodo.25567082)（涵盖所有版本；Zenodo 也会为每个版本分配单独的 DOI）。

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

## 许可证与致谢

本仓库的代码以 [PolyForm Noncommercial License 1.0.0](LICENSE) 发布。简单来说：个人使用、学习、教学、研究、业余项目、非营利组织和教育机构等非商业目的，可以使用、研究、修改和分享；不得出售，也不得用于商业目的。再分发时必须附上许可证全文（或其网址）以及 LICENSE 中的 `Required Notice:` 一行。这是源码可见（source-available）许可证，不是 OSI 认可的开源许可证。

[paper/](paper/) 中的论文（正文和图）采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans) 许可；论文附录 C 中注明来源的照片遵循各自的条款。

**欢迎内容创作者（额外许可）**：你可以使用本工具制作视频、课程、文章和演讲，包括可获得收益的内容（YouTube、Udemy 等），条件是注明本项目并附上本仓库的链接。本许可不包括出售、再分发或托管软件本身。正式条文以下面的英文为准。

> **Content creators welcome.** You may use this tool to make videos, courses, articles and talks, including monetized ones (YouTube, Udemy, etc.), as long as you credit the project and link to this repository. This does not permit selling, redistributing or hosting the software itself.

**企业内的研究使用与研究发表（例外许可）**：你可以在企业等营利组织内部为研究目的使用并修改本工具，也可以通过论文、学术会议报告、海报、技术报告等形式发表该研究，包括描述本工具以及展示用本工具制作的截图和图表。条件是注明本项目并附上本仓库的链接（或引用论文）。本许可不包括出售、再分发或托管软件，不包括将其集成到产品或服务中，也不包括用它为客户提供服务。正式条文以下面的英文为准，[LICENSE](LICENSE) 文件开头也有同样的内容。

> **Research at companies (additional permission).** You may use this tool, and change it, for research inside a company or other for-profit organization, and you may publish and present that research (papers, conference talks, posters, technical reports and similar), including describing the tool and showing screenshots and figures made with it, as long as you credit the project and link to this repository (or cite the paper). This does not permit selling, redistributing or hosting the software, building it into a product or service, or using it to serve customers.

第三方库（React、three.js、js-tiktoken 等，均为 MIT）保留各自的许可证。库、模型和字体的完整清单及其许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（仅英文）。

模型权重不包含在本仓库和在线版中。浏览器会从 Hugging Face 下载它们，并且它们保留各自的许可证：

| 模型 | 来源 | 许可证 |
| --- | --- | --- |
| GPT-2 small（OpenAI，2019 年） | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | [MIT](https://github.com/openai/gpt-2/blob/master/LICENSE) |
| SmolLM2-135M-Instruct（Hugging Face，2024 年） | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | [Apache 2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |

这是一个独立的学习工具，与 OpenAI 和 Hugging Face 没有关联，也未获得其认可。
这些模型很小，可能会生成错误、奇怪或冒犯性的文本；输出不代表作者的观点。
