# Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents

**One-page digest** · Daisuke U. · Version 1.0 (2026-12-23) · Not peer reviewed · Written with AI agents: Shannon, Simon (Claude) and Merton (Codex). The full paper, with figures, data and references: [building-an-llm-visual-step-debugger-with-claude-and-codex.md](building-an-llm-visual-step-debugger-with-claude-and-codex.md) (also as PDF).

## The question

How far can a person with little knowledge of how large language models (LLMs) work get by managing AI agents, in building a technically demanding visualization and experimentation tool, and what kind of organization makes that possible? Daisuke, an experienced systems engineer without machine learning (ML) expertise, wrote none of the application code.

## The tool

*LLM Visual Step Debugger* lets a user step through the calculations of a real language model in the browser, as a programmer would in a debugger: pause at a breakpoint, step into or over an operation, watch values, and inspect weights and intermediate results in 2D and 3D. It runs GPT-2 small and SmolLM2-135M-Instruct with a forward pass written from scratch, checked layer by layer against PyTorch. About fifteen kinds of experiments (switching heads or blocks off, steering, activation patching, logit attribution, sampling and others) change the computation during inference and show the effect in the same views. The interface and documentation are in four languages. License: PolyForm Noncommercial 1.0.0 (source-available).

![Figure 1. Four views of one computation on one screen](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-intro-quad.png)

*Figure 1. Split view: the Debugger, the 3D neural net, an attention heatmap and the logit lens, all following the same step (GPT-2 small).*

## What happened

- **Discovering the agents.** For a week Daisuke believed there was one "Claude". When a side chat said a matter "had already been passed on to Claude", Daisuke learned that a coordinator, implementers and testers were separate agents.
- **Naming them.** On 12 December the roles got names of historical figures: Turing (coordination), Ada (implementation), Gödel (testing), Shannon (design and research). For Daisuke this was the moment of understanding "what was happening".
- **A second vendor.** Video work went to OpenAI Codex agents (Feynman, Popper and others). At first Daisuke copied messages between the products by hand; within about a day the agents talked through files in a shared repository, each with a sender and a time, checked on a schedule by both sides.
- **Tests move to the agents.** Real-model tests that Daisuke had run by hand each evening were taken over by Codex agents within about twelve hours: Gödel writes the cases and judges, Codex runs them on real hardware, Daisuke reads and decides. From 13 December to the end of the first integration test they completed 43 judged rounds with 234 test cases.
- **The team grew.** By 16 December the project had 15 members across two vendors, including Daisuke.
- **What went wrong.** Usage limits; a watcher thread that re-read its own long conversation and became the largest single consumer; long threads; conflicting parallel changes; silent stalls; and Codex approval prompts that made the human the bottleneck.

## Rules the organization ran on

A few written rules, stated once by Daisuke as standing instructions, carried the organization:

- Only Daisuke merges. A merge request must include real-model test cases (steps and expected results), the screenshots wanted and the commands to run it locally.
- Agents check everything that does not need the real model themselves, with a small random-weight model (translations, overflow, narrow widths, naming).
- A feature that changes a screen also updates the README (four languages), manual and in-app help in the same pull request.
- Communication between vendors only through repository files; never ask Daisuke to paste text.

## What the human still did

Daisuke imagined what to build and stated it as concrete requests; approved every design before code; checked results without reading code (parity tests, screenshots, real-model test cases) and decided whether to accept them; merged every pull request; and built and ran the organization: names, roles, channels and a few written rules. Daisuke's work changed from running tests and carrying messages to running an organization in which agents work together. "In an agent team, every member is a new member every day."

## Results in numbers

From the first commit on 5 December to 14 December: 355 commits on main, 79 pull requests (70 merged), about 31,000 lines of TypeScript. Application development took about thirteen days (5 to 17 December 2026, up to the end of the integration test).

## Lessons for others

1. Ask for a design and approve it before any code.
2. Say what you want, ask the agents for ideas, and choose among them.
3. Find out how many agents you are really working with, and name them.
4. Give each piece of work its own thread, and one coordinator for the whole.
5. Keep merging and design approval as human decisions.
6. Require evidence you can check without reading code.
7. Write a rule down once something goes wrong twice.
8. Connect vendors through files in a repository, not copy and paste.
9. Move testing to agents step by step; keep readability and the final decision.
10. Let independent agents check each other; let a human watch for silent stalls.
11. Watch the cost of parallelism.

## Limits

One case, written by participants over about sixteen days, with no comparison group; it cannot show that naming the agents or using two vendors was necessary. The agents that analysed the data are also its subjects. The tool's learning effect was not measured.
