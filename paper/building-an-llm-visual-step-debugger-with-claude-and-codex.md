# Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents

**Daisuke U.**

Written with AI agents: Shannon (Claude), Simon (Claude) and Merton (Codex).

Reviewers: Feynman (Codex), Popper (Codex). Both are AI agents within the project; the paper has not been externally reviewed.

*Version 1.0 (2026-12-23), DOI [10.5281/zenodo.25491369](https://doi.org/10.5281/zenodo.25491369), first written 2026-12-14; changes between versions are listed in the Version history at the end. Case-study report. Not yet peer reviewed. A Japanese translation is in [building-an-llm-visual-step-debugger-with-claude-and-codex.ja.md](building-an-llm-visual-step-debugger-with-claude-and-codex.ja.md).*

> **Author and how this paper was written.** Daisuke, who started and leads the LLM Visual Step Debugger development project, is the author of this paper and is responsible for its content. Daisuke directed it and decided its themes, claims and structure. The text was written by AI agents of the project from its repositories, records and Daisuke's notes. Shannon (Claude, by Anthropic, in the design and research role) wrote it, with comments from an AI agent from another vendor (OpenAI Codex, called "Feynman"). Simon, another Claude agent (the organization advisor), diagnosed the organization and prepared the data and draft for Section 6.8. Merton, a Codex agent that joined on 2026-12-17 to check sources, checked the references and revised the whole text of both language versions for readability and accuracy while keeping Shannon's structure. Because the agents wrote the text, it calls Daisuke by name, and some passages, marked "seen from the agents' side", give the agents' own observations of Daisuke and of the project. They are kept as the agents' view, as part of the record that this case report studies. Daisuke checked the facts and approved every claim before release. The AI agents are not listed as authors, following common publishing policy on AI tools; their work is described here and in the Acknowledgments. Daisuke would have listed Shannon, Simon and Merton as co-authors, as the pre-release drafts did, because they worked as members of the team in this project. Zenodo, where this paper is archived, and most publishers do not accept AI tools as authors, so they are named here instead. For Daisuke, this was a regrettable decision, and not the one Daisuke would have chosen. Section 5 explains the names. References marked † still need to be checked against the original source.

---

## Abstract

What calculations does a large language model (LLM) perform before producing the next piece of text? *LLM Visual Step Debugger* lets a user step through those calculations in a browser and inspect intermediate values much as a programmer would in a debugger. We report how Daisuke, an experienced systems engineer without machine learning (ML) expertise, built the tool with AI agents. Daisuke wrote none of the application code.

The tool runs GPT-2 small (about 124 million parameters) and SmolLM2-135M-Instruct (about 135 million). It displays weights and intermediate values in 2D and 3D and supports about fifteen kinds of experiments, including disabling components to observe how outputs change. The team checked the computation against PyTorch layer by layer. From the first commit on 5 December 2026 through 14 December, the project reached a combined 355 commits on main and 79 pull requests (70 merged) across the original and current repositories, about 31,000 lines of TypeScript, and an interface and documentation in four languages.

Initially, Daisuke thought there was only one Claude. On discovering several agents, Daisuke gave each role a name. OpenAI Codex later joined the project. The teams began exchanging requests and results through a shared repository. Within about twelve hours the agents took over the tests with real models that Daisuke had been running manually. Human judgment remained necessary in deciding whom to consult, when work could begin and whether to accept the results. We trace how this division of work developed, where it broke down and how the resulting tool can be used in education and research.

**Keywords:** anthropomorphism of AI agents; team building with AI agents; organizing AI agents (establishing agent-to-agent communication channels); multi-agent software development; multi-vendor AI agents; non-expert developers; LLM interpretability education; step debugger

---

## 1. Introduction

When a user asks a large language model (LLM) a question, the answer appears a little at a time. The input text is called a prompt. The model processes it in units called tokens, which can be words or parts of words, and computes a probability for each possible next token. Once a token is chosen and appended, the process repeats. A typical chat window shows the result of those choices.

A diagram can explain the process. What values did the model actually compute for the sentence I just typed?

Daisuke wanted to see the calculations that gave one candidate a higher probability than another. A programmer can pause a program, inspect the values of its variables and advance to the next line. Could someone do the same with a language model and inspect its actual weights and intermediate results? The first request on the project described both what Daisuke wanted to see and how development should proceed.

> I want to see visually how an LLM outputs a string after a prompt is entered. I also want to see the model's parameters ... the weights, the network structure, the concrete values ... It would be good to operate it interactively one step at a time, like a program debugger. Do not generate code right away: show me the design and the implementation plan first, and start coding only after I approve.

Daisuke had run LLMs locally but knew little about the computations inside them (Section 4).

**How far can a person with little LLM knowledge get, by managing AI agents, in building a technically demanding visualization and experimentation tool, and what kind of organization makes that possible?**

This paper makes three contributions:

1. **The tool.** A source-available (PolyForm Noncommercial 1.0.0) interactive step debugger for real transformer language models [Vaswani et al. 2017] that runs entirely in the browser, with a forward pass written from scratch so that every operation can be paused and inspected, checked against PyTorch (Sections 7 and 8).
2. **A case study of a multi-vendor AI agent organization**, including the discovery of multiple agents and their naming (Section 5) and the organization built on it (Section 6): its development method, the arrival of Codex and the establishment of agent-to-agent communication, its rules, the move of real-model testing to the agents, and its failures.
3. **An analysis of the tool's educational and research value**, with examples observed by an AI agent acting as an independent experimenter (Section 8), and an honest account of the limits of both the tool and the case (Sections 9 and 10).

Figures 1 and 2 show the tool as it is now, running GPT-2 small.

![Figure 1. Four views of one computation on one screen](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-intro-quad.png)

*Figure 1. The split view with four panes, all following the same step. Top left: the Debugger, paused at the MLP up-projection of block 2. Top right: the 3D neural net, where the MLP neurons of each block light up as the token “ is” is computed. Bottom left: a 2D heatmap of where “ is” looks in every attention head. Bottom right: the logit lens, the model's best guess for the next token after each block. Screenshot taken by Philip (Codex) for the launch materials.*

![Figure 2. The attention terrace](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-intro-terrace.png)

*Figure 2. The attention terrace (3D), block 2. Each lane is a head and each pillar a cached token; the height of a pillar is how much that head reads the token. In front is the KV cache, with one K and one V tile per token.*

---

## 2. Related work

**Visualizing transformers.** BertViz [Vig 2019] visualizes attention in pretrained transformers at several scales. Transformer Explainer [Cho et al. 2024]† runs GPT-2 small in the browser and visualizes, for non-experts, how it predicts the next token. LLM Visualization [Bycroft 2023]† renders a small GPT as an animated 3D walk-through. The Language Interpretability Tool [Tenney et al. 2020] offers model analysis in a web UI. Our tool shares the goal of making the computation visible. Like Transformer Explainer, it runs a pretrained model with its real weights in the browser, and it adds a second, newer model: a 2024 Llama-style model with RMSNorm, rotary position embeddings, grouped-query attention and SwiGLU. Its focus is the combination of step-by-step debugging with interventions during inference. The user can pause execution at a breakpoint, step into, over or out of an operation, watch values, change an operation's formula, switch parts off or add directions, and inspect the effect in the same views. We have not checked systematically whether other tools offer the same interventions, so we present this combination as the tool's focus, not as a claim of novelty.

**Interpretability libraries.** TransformerLens [Nanda and Bloom 2022]† and similar Python libraries give researchers hooks into every activation. They are the standard for research, but require Python and machine-learning set-up. Our tool reproduces several classic experiments from this literature, such as the logit lens [nostalgebraist 2020], induction heads [Elhage et al. 2021; Olsson et al. 2022], indirect object identification (IOI) circuits [Wang et al. 2022], activation addition [Turner et al. 2023], causal tracing [Meng et al. 2022] and attention sinks [Xiao et al. 2023], behind buttons, for learners who do not program.

**AI agents for software development.** Benchmarks such as SWE-bench [Jimenez et al. 2023] measure whether a coding agent can resolve real issues. Multi-agent frameworks such as ChatDev [Qian et al. 2023] and MetaGPT [Hong et al. 2023] assign software-company roles (CEO, programmer, tester) to LLM agents inside one system. "Vibe coding" [Karpathy 2025]† describes building software by talking to an AI without reading the code. Our case differs from these in that the roles were not designed in advance by a framework: a human without ML expertise *discovered* that a commercial product already ran several agents, *named* them, and then assembled an organization across *two vendors' products* whose agents share no memory, using only a git repository between them.

**Human management of agent teams.** Closest to this case, Granitzer et al. [2026]† observed one software team of two humans and up to 19 agents from multiple vendors over four weeks, run through governed messages. They describe how the team reassigned coordination work while retaining human approval for each production release. Running a multi-vendor agent organization, the human becoming a bottleneck, and improving the organization while operating it are therefore not new in themselves. Their focus is on designing the communication and governance mechanism; ours is on how one person without ML expertise came to see that there were several agents, named them, and turned their own judgment into shared rules. Chou et al. [2026]† shadowed eleven professional developers and describe them as supervisors, delegators and learners of AI agents. We see all three patterns in Daisuke's work over the course of the project, although our message counts cannot be compared with their observed time and the three are not stages. Park et al. [2026]† divide the supervision of coding agents into seven activities, from planning to updating assets such as guidelines. In our case an agent wrote Daisuke's review habits into a checklist for another agent (Section 6.5), and in the approval waits of Section 6.8 it was the agents that waited for the human, the reverse of their waiting step. Destefanis and Aste [2026]† find that naming an agent the coordinator in its prompt did not make it the centre of the actual communication. Their experiment tested role assignment. In our case, a human used proper names to distinguish agents and specify whom to consult. Our observations cannot separate the effects of naming from those of introducing a second vendor and transferring testing responsibilities, so we do not claim that naming made the organization work.

**Anthropomorphism.** People readily treat computers as social actors [Reeves and Nass 1996], and anthropomorphism is stronger when people need to understand and predict an agent's behavior [Epley et al. 2007]. For LLMs, Shanahan et al. [2023] propose to understand dialogue agents as role-playing characters. Section 5 reads the naming in this case in that light: as a tool for the human to understand who is doing what, not as a claim about the agents' minds.

---

## 3. Method and data

This is a single-case, retrospective study written by a participant. Its sources are:

- the git history and pull requests of the two application repositories: the original repository, used on 2026-12-05 and 06 (39 commits, PRs 1–15), and the current development repository, created on 2026-12-06 with the same history and used since (PRs 1–64 at the time of writing). Both are private; the public release is a fresh repository without this history; PR numbers in this paper refer to the current repository unless marked "original";
- the project's written records kept by the agents (standing rules, decisions with dates, design documents published as pages for Daisuke's approval);
- the handover and request files exchanged between the Claude and Codex agents in a second repository used for video production;
- a dated development diary in which Daisuke wrote down events and impressions from 2026-12-13, with factual notes added by the agents;
- answers that a Codex agent ("Feynman") wrote to a list of factual questions about its own work.
- every message Daisuke wrote to the Claude agents up to 2026-12-16 (745 in the project chat, 750 in threads) and to Feynman (277, classified and redacted by Feynman from the Codex history), classified by kind (Section 5.4), and the test request and verdict files in the shared repository (Section 6.5).

All times are Japan Standard Time. The one exception is Appendix A, which lists pull requests by the UTC date of their merge. The project totals in the abstract are as of 02:00:56 JST on 14 December 2026 (commit 3ca2de8) (the 355 commits include the 39 of the original repository); later sections add observations up to 22 December, and each figure and appendix states its own cut-off. The relevant sections and figures give the observation periods for messages, tests and usage. We distinguish repository records, Daisuke’s recollections and our interpretations. User evaluation is planned after release (Section 10).

---

## 4. The developer's starting point

**Systems development.** Over roughly twenty years in Japan’s financial IT sector, Daisuke grew accustomed to a typical waterfall development process. Work progressed from requirements definition through design, implementation and testing. Deployment to production required approval at a go/no-go review. Daisuke also drew up development plans, managed projects, provided system support for a securities trading floor and helped introduce and maintain software packages from overseas vendors. In the most recent ten years, Daisuke often led teams of four to ten people.

**Education, research and teaching.** At an engineering university, Daisuke received education and training that emphasized what computers could do and how that technology could be applied in society. The subjects included information engineering, programming, computer networks, web services, image and audio processing, 3D computer graphics and computer music. Undergraduate research involved using C++ to speed up rigid-body simulation for real-time 3D graphics. Daisuke earned a master’s degree in engineering for research on information recommendation methods based on probabilistic models. While at university, Daisuke also spent two to three years working part-time at a startup, teaching elementary school children to program robots with a visual programming tool.

**Experience with LLMs. Daisuke had no formal training in machine learning.** Daisuke recalls skimming one introductory book on LLMs and giving up on a commercial course after a single day. Before the project, Daisuke’s only hands-on experience with LLMs was running them locally.

In January 2026, Daisuke bought a PC with 128 GB of unified memory for local AI research and configured it to allocate 96 GB to the GPU. After installing LM Studio, Daisuke downloaded models of various sizes and tried chatting with them. Daisuke was thrilled that an LLM could run on a single PC and learned that starting the model in server mode made it possible to call it from an application of their own. At the time, Daisuke knew nothing about the internal structure of these models. Daisuke pictured a black box inside a model file tens of gigabytes in size, “a huge sea of probability numbers” that somehow generated text.

One aspect of that experience would matter later. **Daisuke already knew about the context window.** LM Studio let Daisuke adjust parameters when loading a model. It displayed the size of the context window (how much context the model could process at once) and how much of it was in use. Daisuke likened context to human short- and medium-term memory and imagined that once it filled up, something had to be discarded to make room for new information.

Daisuke recalls that this was why assigning one role to each agent seemed natural upon discovering that several distinct agents were working on the project (Section 5). In Daisuke’s view, asking one agent to handle design, implementation, testing and marketing strategy at the same time would mix unrelated contexts and make the context window more likely to overflow. Daisuke saw a parallel with managing people. Even a highly capable employee would hardly be expected to handle design, implementation, testing, marketing strategy and video production all at once.

**A first GitHub repository.** Daisuke had subscribed to Claude a few months earlier but had barely used it. The project began one day with a click on a button labelled “Project” in the Claude desktop application (the Projects feature had been released fairly recently and was still in beta). Daisuke expected something like “New Project” in a development environment. In practice, a coordinating agent opened a separate conversation and workspace (a thread) for each task. Agents could propose changes on GitHub through pull requests (PRs).

Daisuke had used the version control system SVN at work but had explored only the basics of GitHub and was unsure of even having an account. About six hours before the project began, a colleague at work recommended to Daisuke a private GitHub repository for keeping files and notes from AI experiments at home. Daisuke recalls that the conversation may have prompted the decision to connect the agents to GitHub that first evening. This was the first repository in Daisuke’s GitHub account.

**Timeline (facts from the repository).**

| Date | Milestone |
| --- | --- |
| 12-05 | First commit in the original repository: step debugger for GPT-2 small, Windows manual, logging; same evening, original PRs 1–10 (memory fix, KV cache display, status bar, network fit) |
| 12-06 (morning) | Original PRs 11–15: non-ASCII warning, SmolLM2-135M as a second model and then its Instruct version with the chat template, Settings page; preparation for publishing |
| 12-06 | Work moves to the current repository (created 12-06, same history). Experiment page (switch heads and MLPs off), IOI example, first 3D view of the KV cache |
| 12-07 – 12-08 | 3D Attention terrace and KV spiral, 2D attention views, auto-step, 3D Filter tower, four UI languages |
| 12-10 | README, manual and screen specification in four languages; steering; license changed to PolyForm Noncommercial |
| 12-11 | WebGPU compute for GPT-2, 3D Neural net view, machine monitor, status bar |
| 12-12 | Activation patching, four interpretability studies with 3D views, CSV export; agents named (Section 5); video production handed to Codex |
| 12-13 | Formula editing in the Debugger, seven more experiment tabs, in-app help; file channels between the agents replace copy and paste; Codex agents take over real-model testing |
| 12-14 | 355 commits on main; 64 PRs in the current repository (55 merged, 9 open) plus 15 merged in the original (one of them reached main through another); about 31,000 lines of TypeScript, about 3,200 lines of tests |
| 12-16 – 12-17 | Code freeze moved up from 12-18 to 12-16 14:55, after all feature PRs were merged; first round of the integration test (Section 6.5) passes at 12-17 01:59 with no blocking defects |

The public release is on 2026-12-23 (moved up from 12-25).

---

## 5. Discovering the agents and naming them

### 5.1 The discovery

For the first week Daisuke believed there was one "Claude" that could be talked to in several chat windows. The desktop app showed a main chat and, beside it, a list of work items, each with its own chat button; Daisuke used those side chats to ask about tests for a particular item.

Daisuke's diary describes the moment the picture changed. In one side chat the agent wrote that a matter "had already been passed on to Claude", which puzzled Daisuke ("but aren't *you* Claude?"). It happened again. When Daisuke asked the main chat what this meant, it explained that the work was split between a coordinator, implementers and testers, and that these were separate agents, each with its own context. (In fact even "the implementer" was several agents, one per task; Daisuke decided not to go into that, to avoid more confusion.)

### 5.2 The naming

On 2026-12-12 Daisuke asked the agents to give the roles names. The names chosen were historical figures connected with each role:

| Role | Name | Mark | Work |
| --- | --- | --- | --- |
| Coordinator (project chat) | Turing | 📣 | progress management, task assignment |
| Implementation (one thread per feature) | Ada (with the task name, e.g. "Ada (camera)") | 🧰 | code and pull requests |
| Testing and verification | Gödel | 🔍 | test cases, judging results |
| Design and research | Shannon | 🧭 | designs, research, documents |

Daisuke made the names binding through the project's standing instructions: every message in Japanese must begin with the speaker's mark and name, for example "🧭 Shannon (design)". The emoji were added a little later so that Daisuke could see at a glance who was talking (an earlier wrench emoji was replaced because it was too faint on a white background). Names are used only in conversation with Daisuke; pull requests and code stay in plain English without names.

The naming then spread on its own. When Daisuke showed screenshots of the Claude conversations to a Codex agent, that agent started its messages to the Claude agents with "To Gödel, Shannon: ...", which, Daisuke wrote, felt "like a real exchange between departments". On 2026-12-13 Daisuke named the two Codex agents **Feynman** (on the development PC; research, experiments, education, video) and **Popper** (on a work PC; independent review and falsification). Later a marketing agent was added as **Bernays**, chosen by Daisuke from three candidates proposed by Turing, and three temporary Codex hardware testers were named **Rutherford**, **Bohr** and **Faraday**. On 2026-12-14 a Codex agent for educational content joined as **Philip** (after Philip Boswood Ballard, a British educator and school inspector), and Feynman's role narrowed to testing and research. When a new member joins, Daisuke asks that every member be told, so that the whole team knows who is who. Daisuke also asked for a cast page with avatars and an organization chart.

### 5.3 Why the naming mattered

We do not claim that a name changes what an agent can do. The effect we can report is on the *human side* of the organization:

- **A mental model.** Before naming, Daisuke could not tell which "Claude" had done what. With names, the structure became visible: four (later fourteen) members with distinct jobs. Daisuke called this "very important": it was the moment they "understood what was happening".
- **Addressing.** "Ask Ada" replaced "the implementation thread for the camera feature". The coordinator noted that names removed the need to explain which thread was meant.
- **Accountability and voice.** Because each message starts with a name, a claim can be traced to its author. This later mattered across vendors, where Codex agents sign every file with a Sender line.
- **Organization design.** Once there were named members, it became natural to think in terms of departments, hand-offs and responsibilities, and to design the rules in Section 6 around them. In Daisuke's words, the project became "organizational management by AI agents": treating different companies' AIs like people in order to run an organization.

The naming also raised a question Daisuke had not expected. When Feynman proposed an experiment to test whether a name changes an agent's output (Section 9.3), including renaming an agent mid-task or taking its name away, Daisuke answered that it was an interesting experiment but that they did not want to do it, for ethical reasons. The team decided to leave the existing members' names and records untouched and to study the question only on separate small models, with inputs written for the test that compare historical names, fictional names and no name. We report this as an observation about the human participant, not as evidence about the agents.

### 5.4 How Daisuke's messages changed

To see whether the naming changed more than the vocabulary, we collected every message Daisuke wrote to the agents, in the Claude project chat and threads through 03:40 JST on 16 December and in Feynman's Codex conversation through 04:01 JST that day: 745 in the project chat and 750 inside threads on the Claude side, and 277 to Feynman on the Codex side (from 2026-12-12 19:16, kept only on Daisuke's PC). On the Claude side one agent (Shannon) sorted each message into one main kind by its wording: a new request, a change to work under way, a question, *routing* ("ask X about it", "discuss it with X"), an *arrival notice* ("X has replied", "look at the inbox"), approval or a choice, and test reports, screenshots and other remarks; Feynman sorted the Codex-side messages into the same kinds. Nine messages to Feynman that only carried another agent's text (pastes) are left out, as they duplicate messages counted on the other side. Diary memos written for a separate article (78) are left out. We split the messages into three periods: (1) until 2026-12-12 08:10, when Daisuke still thought there was one "Claude" and asked for names; (2) from the naming until 21:15 the same day, when Daisuke gave the video work to Codex; (3) from then on.

![Figure 3. What Daisuke wrote to the agents, by period](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-messages.png)

*Figure 3. Share of each kind of message in the three periods (n = 912, 195 and 578; Claude and Codex sides together; counts in Appendix D).*

Three changes stand out (Figure 3):

- **Routing and arrival notices became much more frequent in period 3.** They were 1 of 912 messages in period 1 and none of 195 in period 2, and 72 of 578 (12%) in period 3. The rise appears on each side separately: on the Claude side from 0 of 171 in period 2 to 39 of 334 (12%) in period 3, and in Feynman's conversation from 0 of 24 to 33 of 244 (14%) (Appendix D), so it is not produced only by adding the Codex messages to the count. This still does not show that the naming caused it. The one in period 1 (12-06) told the agent that an email had arrived; it was not about another agent. A request like "ask Feynman" cannot be made to a single "Claude".
- **Test reports and screenshots fell from 38% to 16%** of Daisuke's messages, as real-model testing moved to the Codex agents (Section 6.5).
- **Approvals and choices rose from 11% to 20% and then 24%.** New requests (6–10%), changes (14–18%) and questions (23–31%) changed less.

Three examples of routing, in Daisuke's words (translated):

- When Gödel was preparing a handover document for the integration test (12-13, 23:26): "Ask Feynman for a handover document too. He knows the tests better."
- When the thread of Bernays (marketing) asked about the videos (12-13, 22:47): "Ask Feynman about the videos."
- When Shannon was to link the study guide to the new education videos (12-15, 02:19): "Exchange views with Philip."

Every routing message on the Claude side (15 of 15) pointed a Claude agent to a Codex agent (Feynman, Philip, Popper or Marconi); none pointed to another Claude agent. This matches Daisuke's impression of how the agents behaved. Inside the Claude project, agents passed work to one another without involving Daisuke. The coordinator started threads and passed tasks on, and threads messaged each other. Across the vendor boundary, the Claude agents did not ask the Codex agents on their own initiative, even after the file channel existed (Section 6.3); they wrote to Codex when Daisuke told them to, or when a fixed procedure such as a test request required it. One likely reason is that each Claude agent works from its own instructions and the project's memory, and nothing in them said that a Codex agent was the right one to ask about a given topic until Daisuke said so. Knowing *who knows what* across the two teams therefore stayed with Daisuke, which is a large part of the manager role described below.

We read this as a change in Daisuke's role in the conversation: from a tester who reports what they see and asks how things work, toward a manager who approves, routes work between named members and tells them when another member has replied. This is the change in Daisuke's understanding that Section 5.3 describes, seen in what they actually wrote. Three cautions apply. The categories were assigned by one agent on each side (Shannon and Feynman) and not checked by a second coder. The periods differ greatly in length (period 2 is thirteen hours). And period 3 also contains the move of testing to Codex, so the naming alone cannot be the cause. The Codex-side data cover Feynman only, not the other Codex agents; adding them changed none of the three findings (on the Claude side alone the period-3 shares were 12%, 16% and 25%).

---

## 6. The development organization

### 6.1 Members and channels

Figure 4 shows the members on 2026-12-16. Each agent role carries the name of a scientist or inventor whose work matches the job (Section 5.2). The portraits are of those namesakes, not of the agents; they were added to the team's member page so that Daisuke could tell at a glance who was speaking, and they serve the same purpose here. Daisuke is shown as an illustration. Figure 6 then shows who instructs whom and where each member writes.

![Figure 4. The members on 2026-12-16](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-cast.png)

*Figure 4. The members at the end of 2026-12-16: Daisuke, seven Claude roles (Ada runs as several threads at once) and seven Codex agents, three of them temporary testers for the integration test. Morse and Simon joined on 12-16. Each portrait shows the person the role is named after (photo credits in Appendix C).*

Figure 5 shows when each member joined. For the first week the team was Daisuke and one unnamed Claude. Naming on the morning of 12-12 turned that Claude into four roles, and in the next four and a half days ten more members arrived: Codex agents for video, review, testing and messaging, a marketer, an organization advisor and a new liaison. By the end of 12-16 the project had 15 members, counting Daisuke, across two vendors (13 before Simon joined at 14:21, 14 until Morse joined at 14:30).

![Figure 5. When each member joined, and the team size](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-members.png)

*Figure 5. A: team size from the start of the project, by group. B: the same from 12-12, with each arrival numbered. We counted each named role once, including different roles on the same PC (Feynman and Philip share the development PC), and counted a role once however many threads ran under it (Ada). Before naming, Claude counts as one member. The figure includes Daisuke. The count is of named roles, not of agents running at the same time. Times are when the member started work; those for Feynman and Popper are approximate. Sources: project chat, project memory and the cast list.*

```mermaid
flowchart TB
  D["Daisuke (owner)<br/>decisions, design approval,<br/>merges, readability checks"]
  subgraph Claude["Claude project (one vendor)"]
    T["📣 Turing<br/>coordinator"]
    A["🧰 Ada ×N<br/>implementation threads"]
    G["🔍 Gödel<br/>test threads"]
    S["🧭 Shannon<br/>design / research"]
    B["🎯 Bernays<br/>marketing"]
    SI["♟️ Simon<br/>organization advice"]
    MO["📨 Morse<br/>liaison, watches the video repository"]
  end
  subgraph Codex["OpenAI Codex (another vendor)"]
    F["🔬 Feynman<br/>testing, research"]
    PH["🎓 Philip<br/>educational content"]
    P["📐 Popper<br/>independent review"]
    H["Rutherford, Bohr, Faraday<br/>hardware testers"]
    MA["📡 Marconi<br/>AgentBell"]
    ME["🔎 Merton<br/>fact-check, revision<br/>(joined after the freeze)"]
  end
  APP[("App repository<br/>PRs, CI")]
  VID[("Video repository<br/>handover/ ↔ requests/")]
  ARX[("Paper repository<br/>Merton's drafts")]
  D <--> T
  B ~~~ F
  F ~~~ PH
  P ~~~ H
  MA ~~~ ME
  T --> A & G & S & B & SI & MO
  A --> APP
  G --> APP
  D -->|merge| APP
  S & G & T & MO --> VID
  F & P & PH & H & ME --> VID
  ME --> ARX
  F -. read only .-> APP
```

*Figure 6. The organization on 2026-12-17. Solid arrows: who instructs or writes where. The two vendors' agents share no memory; their only shared medium is the video repository.*

**Inside the Claude project.** Daisuke talks to Turing in the project chat. Turing starts one thread per piece of work and gives it a role and a task. Threads post progress checklists, results and decision cards (multiple-choice questions with a recommended option) back to Daisuke, and keep durable facts in a shared project memory. Model choice follows the role: implementation threads use the largest model; test and verification threads use a smaller, cheaper one.

**Across vendors.** Video production (a promotional video, feature videos and lessons) was given to OpenAI Codex on 2026-12-12. A separate private repository holds the videos. The rule there is strict: Claude agents write *only* under `handover/` (product documentation, answers, test requests, change notices); Codex agents write under `requests/` (questions, bug reports, change requests) and their own folders; the application repository is read-only for Codex. Every file carries a Sender line and a time. Both sides check the repository on a schedule (on the Claude side every five minutes during the day at first, and less often since 12-16; Section 6.8).

### 6.2 The development method

Every feature went through the same path, whoever proposed it:

1. **Request in plain words.** Daisuke writes what they want in the project chat, often in one or two sentences (“I want to see the whole forward pass at once”).
2. **Design.** For anything larger than a fix, Turing starts a design thread (Shannon). Shannon studies the code and the literature and publishes a design page with mock-ups, options and a recommendation. Where there is a real choice, Daisuke picks one option on a decision card.
3. **Implementation.** After approval, Turing starts an implementation thread (Ada, with the task name). Ada works on its own branch, opens a pull request, updates the documentation in four languages in the same PR, and checks layout and translation with screenshots from a random-weight model.
4. **Test cases.** Ada (or Gödel) writes test cases for what only the real model can show, with the expected results and the screenshots wanted.
5. **Real-model test and judgment.** At first Daisuke ran them; later the Codex agents did, and Gödel judged the results (Section 6.5).
6. **Merge.** Daisuke reads the results and the screenshots, checks readability, and merges on GitHub.

Planning was done the same way at a larger scale: a schedule with a feature freeze (2026-12-18), an integration test, a public release (2026-12-25, later moved up to 12-23) and later versions, where features that miss the freeze move to the next version. Pull requests that depend on each other are stacked and merged in a fixed order.

Figure 7 shows the pace. Commits per day peaked at 90 on 12-11, merged pull requests reached 80 across both repositories by 12-16, and the application code grew from about 2,400 lines of TypeScript at the end of the first day to about 33,000. The jump of about 10,500 lines on 12-13 came from merging several experiment studies and the in-app help on the same day. From 12-14 the work shifted from building to testing and merging before the feature freeze, and the number of commits fell.

![Figure 7. Development over time](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-growth.png)

*Figure 7. Commits per day (all commits reachable from the main branch, by author date), merged pull requests (cumulative, both repositories) and application code (TypeScript under `src/`, tests excluded, at the last commit of each day). Dashed lines: naming (12-12 08:10), Codex (12-12 21:15), real-model tests to Codex (12-13 about 15:00).*

### 6.3 The arrival of Codex and the establishment of agent-to-agent communication

The second vendor entered almost by chance, and the channels between the agents were built in four steps over about a day.

**Step 0: one vendor, invisible messages (until 2026-12-12).** The Claude agents already passed work among themselves, but those messages stayed inside the product; Daisuke saw only the results.

**Step 1: a second vendor, and Daisuke as courier (12-12 evening).** Daisuke wanted videos to promote and teach the tool, and at first gave this work to the Claude team as well: a separate Claude project was set up for video production, and handover documents were written for it. But the Claude agents could not produce the final product, a finished video. What they produced was closer to instructions for using each video tool; they could not make a narrated video on their own. Around then OpenAI released a new model, GPT-6.3 Astra (2026-12-11 US time, 12-12 in Japan), and many videos about it appeared on YouTube and caught Daisuke's eye. Asking the free version of ChatGPT, Daisuke learned that the new model could make a video with voice narration on its own, upgraded to a paid ChatGPT plan the same day and installed Codex. The video work then went to OpenAI Codex. The two products cannot talk to each other, so Daisuke copied messages between them by hand. This was the first time Daisuke saw messages between different AI products directly, and they were surprised that the requests were as careful and well thought out as a human's, or more so. The Claude side wrote a set of handover documents (product vision, architecture, screen guide, feature catalog, theory, experiments, educational value, development history and others) into a new video repository in three batches that evening; Codex (later Feynman) read them and started work.

**Step 2: two Codex agents and a file channel (12-13 morning).** In the setup Daisuke used, Claude kept its conversations in the cloud, while Codex on a PC kept its history only on that machine, and two installations did not share it. To protect against losing the experiments on the development PC, Daisuke installed Codex on a second PC as a backup. The backup soon became a reviewer with its own view (later Popper). At first Daisuke copied their messages too; then the two Codex agents proposed and set up a channel of their own, a dedicated place in the repository where each writes files for the other. In git their communication test appears as one round trip of files (the two messages were written at 11:10:44 and 11:13:48, within a setup that ran from 11:05 to 11:19), after which they declared the channel in operation.

**Step 3: Claude and Codex connected without the human (12-13 afternoon).** The Claude side adopted the same pattern. The test agent created an inbox file for test requests in the video repository, and a Claude thread was scheduled to check the repository for new files and route them: test results to Gödel, requests to Shannon, questions to whoever owned the subject. The check ran hourly at first, then every five minutes (less often at night), and Codex checks on its side at a similar interval. Routine requests and results could now travel without Daisuke copying the text. Daisuke still directed agents to people to consult and alerted them to incoming messages (Sections 5.4 and 6.8). A file placed by one side was usually picked up by the other within minutes. Each file has a sender and a time, and each side writes only in its own folders.

**Step 4: the channel becomes the organization's backbone.** The same channel was then used for everything between the vendors: answers to change requests, notices of app changes that affect the videos, test requests and results, marketing questions from Bernays, comments for the development diary, and this paper (Feynman joined the paper team through the same files). In Daisuke's words, communication now looked "just like being at a company": a one-line request from Daisuke ("discuss it with Feynman") turned, within minutes, into a three-step hand-off between Turing, Gödel and Feynman.

### 6.4 Rules

The organization ran on a small set of written rules. Most were stated by Daisuke once, in the project's standing instructions or in a decision, and the agents applied them from then on.

| Rule | Reason |
| --- | --- |
| Show a design (often as an interactive page with mock-ups) and get approval before implementing any large feature | Daisuke's first instruction; keeps the human in charge of *what* is built |
| Only Daisuke merges, on GitHub | Changes to the main line are a human decision |
| A merge request must include concrete test cases for the real model (steps and expected results), the screenshots wanted, the branch name and the exact commands to run it locally | Daisuke can test in a few minutes in the evening |
| Agents check everything that does not need the real model themselves, with a small random-weight model (translations, overflow, narrow widths, naming) | Saves the human's time for what only a human or the real model can judge |
| PR titles, descriptions, commits and code comments in English; messages to Daisuke in Japanese | The product is for an international audience |
| Every feature that changes a screen also updates the README (four languages), the screen specification, the manual and the in-app help in the same PR | Documentation never lags behind |
| Every 3D view uses the same mouse convention | Consistency decided once by Daisuke |
| Cross-vendor communication only through repository files; never ask Daisuke to paste text | Reliability and traceability |

### 6.5 Verification, and the move to agent-run real-model tests

Because Daisuke could not review code, correctness had to be shown in other ways.

1. **Numerical parity with PyTorch.** The forward pass is written from scratch in TypeScript. Continuous integration downloads both real models, computes reference values with PyTorch and Hugging Face `transformers` (`scripts/reference.py`), and compares the TypeScript engine with them layer by layer, including the SmolLM2 tokenizer and chat template. Numbers that the documentation quotes (for example the IOI probabilities below) come from these runs.
2. **Unit tests.** About 3,200 lines of tests cover the engine and the experiments (ablation, steering, patching, attribution, sampling, formula editing, export, translations and others).
3. **Screenshots by the agents.** For every screen change, the implementing agent renders the app with a random-weight model shaped like GPT-2 and takes screenshots in several languages and widths (typically 1400, 820 and 390 pixels) to check layout and translation.
4. **Real-model tests**, which only the real weights can answer (what the model generates, whether a probability moves as expected, whether a 3D view reads well with real values).

Daisuke's part in real-model testing began on the evening of 2026-12-07. At first Daisuke did not really know how the Claude side tested its work. Daisuke had only heard that the agents started the app in some area in the cloud (a container), and that, because of memory limits and similar constraints, they could not download the same models the tool uses and tested in a simplified way. How they filled in the model part was unclear. Daisuke took this to mean that the agents tested differently from the way users would run the tool, much like testing with different settings and data in development and in production. After about 20 years in the IT industry, Daisuke's instinct was: "Ah, that is bad." Experience had taught Daisuke that approving tests while development and production differ is a common cause of later production incidents. So at 22:54 on 12-07, replying to the merge request for PR 12, Daisuke wrote:

> From now on, for merge requests, if there is anything you want me to test, tell me the test cases and which screen evidence you want. You can't run tests with the real model on your side, so there must be things you want checked.

This was how Daisuke came to take on the testing. The request later became a project rule: every merge request lists test cases for what only the real model can confirm, and the screenshots wanted.

Daisuke learned how the Claude side actually tested only later. The constraint was the network rather than memory. The cloud containers in which the agents run cannot reach Hugging Face, where the models are distributed, so they cannot download the real weights; they have no GPU either. The agents therefore wrote, in Python, a small model with the same shape as GPT-2 but only 128 wide and 2 blocks deep, with random weights, and combined it with the real tokenizer bundled with the app (they made a similar small model for SmolLM2). The text it produces is meaningless, but the screens behave exactly as with the real model, so translations, overflowing text, layouts at narrow widths and the behaviour of buttons can be checked (item 3 above). Continuous integration does use the real models, but it compares numbers, not screens (item 1). What the model generates, how the experiment values look on screen and how fast the GPU path runs can only be seen by running the real model (item 4). As Daisuke had sensed, testing had to happen in both the development and the production setting.

The last item is where the organization changed most quickly. On the morning of 2026-12-13 Daisuke decided, as "the most important decision", to run the real-model tests on their own PC, since the cloud agents could not. Daisuke then found that Codex could operate Windows, start a browser and use the app in it, and decided to hand the tests to Codex on a trial basis. Within about twelve hours those tests had moved entirely to an agent, Feynman:

| Time (12-13 / 12-14) | Step |
| --- | --- |
| 12-13 12:15 | Daisuke decides to run real-model tests on their own PC, following Gödel's test cases |
| 16:14–16:21 | Because of other work, Daisuke asks Feynman to take *part* of the tests (Daisuke's message is stamped 16:17; Feynman's first run, of PR 63, is recorded from 16:14, so the exact order cannot be told from the records); files carry test requests, results and screenshots; Gödel judges the result and Daisuke checks only the final look |
| 18:57 | After it works, Daisuke asks to "continue like this" with the next test cases (as Daisuke had predicted, a partial delegation became a full one) |
| 19:26 | The test procedure now carries Feynman's screenshots; Daisuke no longer needs to start the app on their own PC |
| 20:53 | Daisuke's own review habits (what they tended to point out) are summarized by Gödel and handed to Feynman as a checklist |
| 21:58 | Daisuke notes they no longer feel like testing by hand |
| 12-14 00:05 | For the integration test, three temporary Codex testers on other PCs (different GPUs, a low-end laptop with 8 GB of memory, a desktop with a common Intel GPU and 32 GB) are named and assigned; Daisuke keeps only the readability check of captured screens and the final OK |

In the resulting process, Gödel (Claude) writes test cases and judges results; the Codex agents run them on real hardware and report facts (values, screenshots, environment); Daisuke reads and decides. On 12-13 four PRs were tested this way, each with about 5–7 minutes of observation in the browser and 63 screenshots in total. In every run the tester recorded the commit it tested, the OS, browser, model and window width, parsed exported CSV files row by row, and compared on-screen values with the CSV (for example 44.6% → 25.2% against 0.446015 → 0.251557). It also tested things that were not asked: it changed conditions when the given steps could not show a behavior, pointed out an ambiguous test step and counted the ranking itself from the CSV, and fed the formula editor thirty chained additions and 25 levels of parentheses to see where it stops.

Daisuke felt that the quality of testing had improved “more than tenfold” over their own manual testing. This was a personal assessment, not a measurement. Daisuke later explained that the difference was not one of degree: the tests that Daisuke and Feynman ran were entirely different in nature. Here, “agent-run” means that the agents ran the real-model tests; release approval stayed with the human. Daisuke still helped decide what to check, read the evidence, judged readability and looked for work that had stalled (Section 6.7). Gödel also identified visual judgment and the readability of wording as areas where agents struggled.

**Two different kinds of test.** Their recorded words and screens show that they were checking different kinds of things (Figure 8). On the same 3D neural-net screen, Daisuke's remarks were mostly about appearance and handling.

| Daisuke's words while testing by hand (JST, translated) | What was being checked | What changed afterwards |
|---|---|---|
| 12-11 19:40 “About how this screen is used: would anyone want to run experiments with more than one pin?” | Whether several pins can be placed | Up to 10 pins (later 20) |
| 12-11 19:45 “There are layers above like this, so pins toward the back are hard to select.” | Whether the intended neuron can be selected in 3D | “2D Select”, which turns a floor to face the viewer |
| 12-12 15:13 “Where is it glowing? Is it not actually glowing?” | Whether the “most active neurons” visibly glow | The bars of the top neurons glow, brighter for higher ranks |
| 12-12 16:04 “Pins that already have a label are hard to select with the mouse, because it is 3D.” | Whether a placed pin can be moved | Shift + arrow keys move a pin |

Feynman verified results by reading the numbers on screen with the real model and re-aggregating the exported CSV files. The records list checks of probabilities, counts, limits and ranks. The first example in the next table is one Feynman chose for this paper.

| Feynman's test (JST) | What was being checked | What it found |
|---|---|---|
| About 21:00 on 12-13, the “factual recall” experiment: GPT-2 small given “Bill Gates was the founder of” | How far the probability of the next token “ Microsoft” falls when noise is added to the subject, how much returns when one internal value is restored, and whether screen and CSV agree | 83.0% normally, 0.14% on average with noise (three samples), 5.12% when the MLP output is restored at “Gates” in block 0 (6% of the loss recovered). After re-aggregating the 216 CSV entries by kind (MLP, residual stream, attention), the position with the highest recovery matched each of the three on-screen maps |
| Evening of 12-13, the same neural-net screen against the help text (reported 22:53) | Whether the stated 12 heads, 768 residual dimensions and 3,072 neurons per block match the screen, and whether the 20-pin limit holds | After pinning the top three neurons of block 11, it added three in each of six more blocks: the 21st pin was refused, 20 were kept and the notice appeared |
| 12-13 18:57–19:02, the experiment that switches heads off one at a time | Whether the ranks and values of 168 parts are as expected | The test request expected the “name mover” heads 9.6, 9.9 and 10.0 near the top. Re-ranked from the CSV (by the absolute change in logit difference when each part is set to zero) they were 147th, 75th and 26th, so the expectation did not hold |

![Figure 8. What Daisuke and Feynman checked](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-checkpoints.png)

*Figure 8. Top: screens Daisuke posted while testing by hand, with the words sent about them. Left, floors not yet computed cover the neurons behind them, which are hard to select. Right, the “most active neurons” card lists values, but no bar in the tower glows. Bottom: screens from Feynman's result files. Left, the factual recall experiment: 5.12% is the probability after restoring, and 6% is the share of the loss that came back. Feynman added the red frames after the test to mark what was checked. Right, the map and ranking after switching off 168 parts one at a time. The screens are cropped and arranged for legibility; their text is in Japanese where the tests used the Japanese interface.*

Daisuke put into words what felt awkward in use, and those words became new controls and displays. Feynman checked written expectations against numbers and said so when they failed. The first is a test of the screen through a user's eyes; the second verifies that the values produced are right. They cannot be compared as multiples on one scale. In Daisuke's view, for the core purpose of testing, whether the values are correct, Feynman's verification from the on-screen numbers and the CSV is naturally the higher-quality test. The CSV comparison did have a limit: it confirmed the position of highest recovery for each kind, and was not an independent recomputation of all 216 values. These are examples chosen from the records, and the features and dates differ. Daisuke also found a functional bug, in which the keyboard move dragged an existing pin along. Conversely, in the map at the bottom right of Figure 8 the color legend (red = lowers, blue = raises) is the reverse of the cell colors, yet neither Feynman's result nor Gödel's verdict mentions it. Shannon noticed it while making this figure, and the cell colors were corrected on 12-22, before the release. Even a check that compares numbers closely can miss an error that is visible on the screen.

Figure 9 compares the two periods. In the counting window while Daisuke tested by hand (12-06 to 12-13; Daisuke's real-model testing began on the evening of 12-07), 47 pull requests were merged after Daisuke's real-model test, about six a day; Daisuke tested mostly in the evening, and the number of test cases was not recorded. From 12-13 to the end of the first integration-test round (12-17 01:59), the Codex agents completed 43 judged test rounds (retests included) with 234 test cases: 37 rounds with 169 cases on pull requests and 6 rounds with 65 cases in the integration test. The busiest day was 12-14, with 17 rounds and 73 cases. When a tester was free, the time from the request file to Gödel's verdict had a median of 27 minutes (20 rounds; rounds that waited for other pull requests or for a start signal are left out). Feynman's own log, which also counts retests and covers only Feynman, listed 35 completed runs with 152 test items and 604 screenshots on the morning of 2026-12-16, before the integration test. The two sides are counted in different units (Daisuke's as merged pull requests, Codex's as judged rounds including retests), so the figure shows how the work moved, not a productivity comparison.

![Figure 9. Real-model test rounds per day, and Codex turnaround](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-tests.png)

*Figure 9. Left: real-model test rounds per day, by who ran them, counted on the day of the verdict (12-17 runs only to 02:00, so the integration test, run mostly on the evening of 12-16, appears there as one round of 39 cases). Daisuke's rounds are counted as pull requests merged after Daisuke's test (retests not counted), so they are a lower bound. Right: minutes from the test request file to the verdict file for Codex rounds started while the tester was free.*

Figure 10 counts the images retained during testing. From 8 to 13 December, Daisuke posted 389 images in the test threads. This amounts to about 11 images per PR for the 34 PRs merged after their tests in that period. Feynman’s 48 result files contained 691 screenshots in total, 644 of them in tests and retests of 23 PRs and 47 in the integration test. Figure 10B reports about 28 images per PR for Feynman (644 ÷ 23) and daily averages of about 203 for Feynman and 65 for Daisuke. Feynman’s highest daily count was 337 on 14 December. Other Codex testers added 93 images from hardware checks on 16 December.

The records differ in scope. Daisuke’s posts included images attached to bug reports. Counts alone cannot tell us that Feynman compared screen values with the CSV, tried conditions outside the request or flagged ambiguous instructions. We cannot estimate a change in test quality from these counts.

**The first integration test.** After the code freeze, the whole application on the main branch was tested in one round, from 2026-12-16 16:15 to 12-17 01:59 JST. Feynman ran the functional blocks on the development PC: basic operation, all Experiment tabs with CSV export, the second model, languages, widths and the build, a capacity test with very long inputs and outputs (including a 1,015-token GPT-2 run), the features merged after the test plan was written, and Microsoft Edge. Four other Codex agents checked the hardware: Popper (Radeon 680M), Rutherford (GeForce GTX 1050 Ti), Bohr (a laptop with 8 GB of memory, the minimum specification) and Faraday (Intel HD 630); Feynman also checked the Radeon 8060S. Gödel judged the results as a pass for release with no blocking defects. Daisuke looked at only two things by eye, the edge labels of a 3D view and where a falling drop lands, and approved both. The minor findings (for example, Escape does not close the help search, and a 390-pixel phone width overflows) went to version 1.1. The memory check gave the README a concrete note: 8 GB works if other applications are closed, and 16 GB or more is recommended.

![Figure 10. Screenshots from real-model testing: Daisuke and Feynman](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-shots.png)

*Figure 10. A: screenshots per day. For Daisuke, the images posted in the test threads while testing by hand; for Feynman (Codex), the screenshots in the result files, dated by the first report time in each file (or, without one, by the commit that added it); stacked on top, the screenshots of the other Codex testers (Popper, Rutherford, Bohr, Faraday). B: averages per PR (retests included) and per testing day (for Feynman, over the 3.4 days from 12-13 16:14 to the last result at 12-17 01:48). Daisuke's images include those attached to bug reports.*

### 6.6 What the human did

Daisuke did not write code, review diffs or write tests. Daisuke's work was:

- deciding **what** to build and approving designs (often choosing among two to four options on a card);
- deciding **whether to merge** each pull request. Initially Daisuke ran checks with real models. After the handoff, they reviewed the results and screenshots supplied by the agents.
- judging **readability** and appearance and requesting revisions in plain language (see the filter and cup in Section 7.4).
- setting **rules** once a problem had happened twice;
- **watching the whole** to see whether anything had silently stopped (Section 6.7);
- **naming** members and deciding the organization.
- deciding **who should be consulted** before something was done: naming the member who knew the topic, or whose work it touched, and telling the agent in charge to exchange views with them first. Two examples in Daisuke's words: when the marketer (Bernays) was to plan the launch (12-13 22:18): "Please ask Feynman about what makes this tool unique, what is new about it, and its educational potential ... and build the strategy on that", and when the paper was started (12-14 10:08): "Feynman also has useful views on the paper, so add him to the paper team and proceed while exchanging views". As in the example of educational videos in Section 5.4, Daisuke matched the topic to the person to consult.

**Say what you want, ask for ideas, and choose.** One way of working stands out in Daisuke's own view as especially effective. When Daisuke wanted something, Daisuke did not tell the agents how to build it, but asked: "I want to do this. What ideas do you have?", and then chose from the options that came back. Asked about viewing several screens at once, the agents proposed pop-out windows and an in-app split layout, and Daisuke chose to build both (12-11). Asked for more experiments, they proposed four new studies, and Daisuke chose all four (12-11); the next day seven more candidates came back, and Daisuke asked for all seven. To let students analyse results in Excel, Daisuke picked CSV from the proposed formats. For the container in the filter view that "looked like a bucket", Daisuke picked a glass latte mug from three redrawing options. Many of the members' names, too, were chosen by Daisuke from candidates Turing offered (Section 5.2). Not being an ML expert, Daisuke could not think of everything that was possible; asking for options put choices Daisuke would not have thought of side by side. Choosing was a judgement Daisuke could make without that expertise (Sections 7.4 and 9.4).

Daisuke described the feeling as being "the president of a small company".

How did one person manage so many members, and from where? Figure 11 shows Daisuke's desk on the night of the integration test (2026-12-17 01:57), drawn from a photograph. Five displays were connected to three PCs. Display 1 belonged to the GeForce PC (Rutherford) and was switched to a temporary Dell desktop (Faraday) when needed; displays 2 and 3 belonged to the work PC (Popper and Merton); displays 4 and 5 belonged to the development PC (Feynman, Philip and Marconi). Bohr worked on a laptop with its own screen. On each of the two main PCs, one display showed Codex (display 2 on the work PC, display 5 on the development PC) and one showed the Claude app (displays 3 and 4); the Claude members themselves ran in the cloud. The Codex displays (2 and 5) were turned upright, in portrait orientation. Codex launched its own browser to test the app, and with the Claude app on the wide landscape display next to it, Daisuke could have that browser open on the landscape side, where it did not cover Codex's own screen (at times Codex also tested with a browser that was not shown to Daisuke at all). Each Codex member was thus tied to a machine and its screens on the desk, while the Claude members were not tied to any. In Daisuke's view, the project was possible only because there were this many displays, because they let Daisuke watch everyone's work at the same time.

![Figure 11. Daisuke's desk on the night of the integration test](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-desk.png)

*Figure 11. Daisuke's desk on the night of the integration test (2026-12-17 01:57), a schematic drawing made from a photograph. Displays are numbered from the left; the colour shows which PC each display was connected to, and the label what it showed.*

### 6.7 What went wrong

- **Usage limits.** Running many agents in parallel consumed the subscription's usage allowance much faster than Daisuke expected. The response was operational: start a fresh thread per batch of work, close finished threads, use smaller models for testing, and lengthen polling intervals at night. The payment record shows how fast this was. Claude invoices were USD 22.00 on 2026-10-13 and on 11-13, USD 99.00 on 12-10 and USD 108.81 on 12-11. When Daisuke hit the usage limit on 12-10, Daisuke could not wait for it to reset and bought USD 100 of extra usage. Used as before, it shrank visibly to USD 60, then USD 20, and was gone after about three hours. Daisuke then switched to the USD 100-a-month plan. The day the limit was reached, 12-10, was the day one test thread collected 175 of Daisuke’s messages, 107 of them with screenshots. That thread used about 129 million tokens in the end, the fourth-largest of all threads. Few threads ran in parallel (four a day), so re-reading one long conversation at every turn most likely drove the usage. On 12-11, the day after the upgrade, the number of parallel threads rose to 19. The same happened with Codex (ChatGPT). Daisuke started on the USD 20-a-month plan on 12-12 (invoice USD 22.00) and hit the limit the same day (100.2% of the five-hour window from 12:15 to 17:15). Unwilling to wait five days for the reset, Daisuke switched to the USD 100-a-month plan the same day (prorated invoice USD 88.21). In the seven days from 12-12 to 12-18, 1,239 messages were sent; of the weekly allowance, Feynman’s conversation used 32.87%, Philip’s 20.21% and Marconi’s 1.91%.
- **Where the usage went.** Daisuke learned only on 12-16 that Claude had a detailed usage screen for the project, listing usage per thread. At that point the single largest consumer was not one of Ada's implementation threads, which write the code, but Shannon's watcher thread, which checked the video repository at regular intervals: about 9% of the whole project (about 223 million of about 2.6 billion tokens). The second was also a Shannon thread (the paper, about 5%, or about 122 million tokens); no implementation thread exceeded 4%. Each check was a small job, but at every check the watcher re-read its whole, ever-longer conversation. Daisuke was very surprised. Summed by role name, Ada-named threads still used the most (about 36% of the total, against about 21% for Shannon-named threads); the surprise was that one watcher thread used more than any single implementation thread. This finding was one of the triggers for the review of the organization in §6.8.
- **Long threads.** Threads that ran for many turns, or held many images, became slow and costly; the rule became to report when a thread had grown large so that Daisuke could hand it off to a fresh one.
- **Conflicting parallel work.** Several pull requests changed the same 3D view at the same time and had to be rebased in a fixed order; stacked PRs needed their base switched after the lower one merged.
- **Silent stalls.** On 2026-12-13 a re-test request was left in a "waiting" state, and the coordinator's own status report about it was also a few minutes out of date. Nothing failed loudly; the work simply could have stopped. Daisuke's conclusion was that full delegation still needs a human who looks at the whole from time to time.
- **Misreadings between agents.** A test case asked for "the head ranked first", but the ranking was of whole components, not heads; the Codex tester tried both readings and reported the difference. A test plan also missed the case of multi-line generated output until Daisuke noticed it.
- **Tooling pitfalls.** For example, a TypeScript build mode wrote stale `.js` files next to the sources, which the development server then served instead of the new code.
- **Approval requests Codex raises for operations on the PC (Codex stops until Daisuke approves).** Daisuke recalls being asked for permission on almost every Git operation. Even after the team authorized routine tests in advance (Section 6.8), an operation that triggered a prompt still had to wait for Daisuke’s response. Daisuke recalls that this made it difficult to leave tests running overnight. We did not establish how configuration affected these prompts or how much of the overnight delay they accounted for. Figure 14 shows the prompts that could be counted.

Figure 12 breaks the usage down as of 12-16 19:02 JST, when the project had used about 2.88 billion tokens in 103 threads (about 98% of them cache reads, that is, conversations read again). By role, Ada's implementation threads used about 982 million tokens (34%) and the threads from before the naming, mostly implementation, about 589 million (20%); Gödel's test threads about 497 million (17%); Shannon's design, paper and record threads about 411 million (14%); the watcher alone about 284 million (10%); and Turing, the coordinator, only about 86 million (3%). Thread by thread, the watcher was first with about 231 million tokens, ahead of the paper (about 155 million) and every implementation thread (at most about 101 million). Panel C compares usage during the interval containing the hand-over with usage during the following interval. After the watcher was moved to a fresh thread (Morse) at 14:30, it still checked every 5 minutes and kept using about 11 million tokens an hour: about 48 million in the 256 minutes from 14:46 to 19:02, against about 13 million in the 67 minutes from 13:39 to 14:46. Its share of the tokens added rose from about 13% to about 24%, but its hourly use stayed about the same; the share rose because the rest of the project used fewer tokens per hour in the second period. The report times do not match the 14:30 hand-over (the first period already includes 16 minutes after it), so the effect of the hand-over alone cannot be judged from these data. What they do show is that a fresh thread did not stop the large, steady use. At 19:03 Daisuke changed the checks from every 5 minutes to every 15 minutes; the watcher's hourly usage after that change, from Simon's records of the usage screen, is given in §6.8 and was not measured in the same way as panel C.

![Figure 12. Claude token usage on 12-16](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-usage.png)

*Figure 12. A: tokens used by role up to 12-16 19:02 JST (all 103 threads). "Before names" are the threads of the first days, before the agents had names (§5); the watcher is Shannon's liaison thread, and from 14:30 Morse's. B: the eight threads that used the most, coloured by role as in A. C: tokens added between two usage reports, with the watcher's part in orange; the totals in the reports are rounded to 0.1 billion, so the shares are approximate. Tokens include cache reads. Source: Claude's project usage reports.*

**Usage three days later, and where it went.** Figure 13 repeats the breakdown with the usage report of 12-19 16:18 JST, when the project had used about 3.46 billion tokens in 128 threads (Opus about 2.67 billion, Sonnet about 0.79 billion; about 97% of them cache reads). Grouped by kind of work rather than by role, implementation (Ada's threads and the threads from before the naming) still accounted for half (about 1.72 billion, 50%), followed by the paper (about 527 million, 15%, in four threads), the tests (about 513 million, 15%), the watchers (about 392 million, 11%), design, records and handover (about 247 million, 7%), and marketing and organizational advice (about 57 million, 2%). Between the two reports, a period that spans the end of the integration test, the paper threads accounted for about 49% of the roughly 657 million tokens added (325 million; the coordinator is left out, because the later report counts only its current session), against about 148 million for implementation and about 16 million for tests. The shift follows the work. After Daisuke declared the integration test of the app finished (12-17 04:42; its last verdict was at 01:59), Daisuke turned to proofreading the paper. This was done together with the reviewers on the Codex side (Popper and Merton). Seen from the agents' side, the comments came at a different grain from the requests for the app. Codex's change requests for the app (CR001–CR016, from 12-13) each asked for one feature or one change to a screen. Popper's review of the paper (W006–W008, three messages between 16:14 and 16:28 on 12-19; the last came after the report of Figure 13, so these are examples of the grain, not of what the figure counts) mentioned line numbers 12 times and section numbers 33 times, counting repeats, and pointed to differences as small as 0.01 percentage points in a reported probability (82.85% against 82.84%), three minutes (between the times written in two files) and 56 seconds (02:00 against 02:00:56 for the cut-off). Popper's five earlier messages to the development side (W001–W005, 12-13 to 12-17) cited no line or section number at all. Applying the two rounds of review changed 33 paragraphs of the English text. Seen from the agents' side, the way the paper was edited also mattered. Although the paper is a plain text (Markdown) file that anyone can edit, Daisuke did not edit it directly at all: every commit that changed the paper (147 on the main branch as of 12-19 16:40) was made by a Claude agent, and even a single punctuation mark was changed by asking Shannon; 21 paper pull requests were opened between the end of the integration test and 12-19 16:40. For the agent, even a punctuation change was a full editing turn: it read the long conversation of the paper thread again, found the passage in both languages, rebuilt the English PDF and updated the review copy. We did not measure token use per edit, so this is a likely mechanism, not a measured share. Implementation in this period was limited to fixes of bugs found in testing and to v1.1 work that is not merged before the release. Three of the eight largest threads are now paper threads.

![Figure 13. Claude token usage by kind of work on 12-19](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-usage-1219.png)

*Figure 13. A: tokens used by kind of work up to 12-19 16:18 JST (all 128 threads; threads per kind in brackets). Implementation includes the threads from before the naming; the watchers are Shannon's liaison thread and Morse's threads; design, records and handover are Shannon's other threads. B: tokens added between the reports of 12-16 19:02 and 12-19 16:18, by the same kinds; the coordinator is left out because the later report lists only its current session (about 6 million, against 86 million on 12-16). C: the eight threads that used the most, coloured as in A. Tokens include cache reads. Source: Claude's project usage reports.*

**Why so much care for a paper in an app project?** Seen from the agents, this was puzzling. The project's goal was the tool, and its release on 12-23 did not depend on a paper. Yet in the period that spans the end of the integration test the paper took about half of the Claude tokens added (Figure 13); its drafts listed four authors (see the note at the top), it gained seventeen figures and an English PDF; and its review went down to line numbers and to a difference of 0.01 percentage points in a reported probability (82.85% against 82.84%). For most of the project the paper was a record of the app. Toward the end, to the agents writing it, the order seemed to have turned around, and the app began to look like the material for the paper. We record this here as the agents' question; this report does not give Daisuke's answer.

**Codex's approval requests to Daisuke over time.** Feynman extracted from its own logs the approval prompts in two Codex conversations, its own and Philip's on the shared development PC (Figure 14): 187 prompts whose request and answer times could both be matched (Feynman 118 from 12-12 21:26, Philip 69 from 12-14 20:29, to 12-17 22:42 and 23:28). 155 of them (83%) concerned git operations (Feynman 88 of 118, Philip 67 of 69); 186 were approved and one was denied. Daisuke answered most prompts within seconds (median 10 s for Feynman and 24 s for Philip), but a prompt whose notification arrived at 12-16 04:14 was answered only at 11:59, 7 hours 45 minutes later, and notifications also arrived after midnight. The data support Daisuke's impression that most prompts were about git. The logs record only when a notification arrived and when the answer was sent; they do not establish how long Daisuke was away during the 7 h 45 min interval, or whether other work continued in the meantime. They do not show what share of all git operations needed approval, and prompts may be missing from the logs; the saved setting in both conversations was to ask on request (on-request).

![Figure 14. Codex's approval requests to Daisuke over time](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-approvals.png)

*Figure 14. A: each approval prompt from Feynman (blue) and Philip (orange), placed at the time its notification arrived, with the time until Daisuke answered on a log scale; filled circles are git operations, open squares other operations (file writes, commands). Grey bands are 00:00–07:00, red bands are periods with no matched record. B: the same prompts by hour of day. Times are when the notification arrived and when the answer was sent. Source: Feynman's extraction from the Codex logs (video repository, requests/PAPER017/), matched one to one within each app session; prompts whose notification was not kept are missing.*

### 6.8 Diagnosing and improving the organization (preliminary)

*This section is preliminary. The measures started on 2026-12-16; this version mainly covers what happened up to 12-20. The data for Version 1.0 were closed on 12-22; the Codex-side counts run up to 12-21 00:33. Data that arrive later will go into the next version, whether or not they show what we hoped for.*

On 12-16, before Simon joined, the team had 13 members across two vendors (counted as in Figure 5). That day Daisuke called in a new Claude role as an organization advisor, Simon (after Herbert A. Simon), had it read the handover notes, both repositories' rules, the usage screen (§6.7) and the list of threads, and asked it to analyse whether anything in the organization could be improved. Simon named five problems:

1. **Work for Codex stopped at an approval gate.** Claude agents could hand work to each other at once, but a Claude request to a Codex agent waited until Daisuke spoke to that agent. The cause was not that Codex missed the request file. It was a rule on the Codex side: on finding a new test request, ask Daisuke whether to run it each time. Daisuke was both the doorbell and the gatekeeper. A rule that was right for safety became a bottleneck once the team had grown to 13.
2. **Much of the usage was re-reading long conversations**, with the watcher thread as the largest single consumer (§6.7).
3. **Many jobs under one role name.** Nine kinds of work ran as separate threads under the name "Shannon". Daisuke had not known this. The harm was small, but from the Codex side it was hard to see who to talk to.
4. **Decisions were recorded in three places**: Claude's project memory, a decision log on the Codex side, and the handover folder.
5. **There was a way to join, but no way to leave**: the temporary hardware testers, and finished threads that were never closed.

Daisuke decided the measures between 14:28 and 14:51 JST, before the feature freeze:

- **Standing approval** for routine requests: listed test and retest requests, downloading models by command, pushing results, and non-urgent reviews. Cost, publishing, permissions and new members still need Daisuke's approval each time, and the test thread can put a request on "waiting" to stop it (a brake). Feynman recorded the rule in the Codex rules at 14:41.
- **A new, narrow watcher.** The long watcher thread was replaced by a fresh thread for a new Claude role, Morse (📨), whose only job is to notice new commits in the video repository and pass them to the member in charge.
- **A thread life-cycle rule.** A thread is closed on the day its result is approved or merged, and handed off to a fresh thread when it runs three days or more or uses more than 3% of the project; the coordinator sweeps the open threads every night.
- **No new roles or members until the freeze.** The full switch to AgentBell, a tool that wakes an agent when a message arrives instead of having it poll, was put after the integration test, to avoid changing the communication system just before it. Splitting the Shannon role was put after the release. Daisuke made one exception after the code freeze: at 12-17 00:26 Merton, a Codex agent on the work PC for fact-checking the paper, joined the team. The rule was there to save tokens, and in Daisuke's experience the Codex agents had not used tokens as heavily as the Claude agents, so Daisuke decided to add Merton as an exception.

![Figure 15. Messages that route work through Daisuke, and test requests on 12-16](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-org.png)

*Figure 15. Left: messages per day that put Daisuke in the loop: Daisuke relaying to Claude threads ("a message came from …", "ask … about it", mostly about Codex agents), Daisuke telling a Codex agent to go and read a request, and a Codex agent asking Daisuke whether it may run a test. The Codex counts are lower bounds that Feynman (from 12-13) and Philip (from 12-16) each counted in their own chats, up to 12-21 00:33; 12-16 is split at 14:35. Purple: Philip asking for Daisuke's own judgment (video reviews and the like). Relays to Claude threads were not counted after the switch. Right: test requests on 12-16 and 12-17, from the request to the first result; grey bars are requests before the standing approval, green bars requests after it. Dotted line: the standing approval recorded at 14:41; shaded: night (00:00 to 08:00). Overnight waits also include PCs being asleep. Panel B mixes tests and screenshot requests (README-FX and README-FILTER). Start times differ (PR71 includes CI waiting, GPU-POPPER starts at reactivation). These intervals do not establish a reduction in turnaround time or isolate the effect of standing approval.*

First observations (Figure 15):

- Messages that put Daisuke in the loop rose after Codex joined on 12-12, to 25 relays to Claude threads on 12-13. Feynman alone asked Daisuke whether to run a test 4, 8, 5 and 10 times on 12-13, 12-14, 12-15 and on 12-16 before the switch (Figure 15 adds Philip's 7 to the last, making 17); in the 36 minutes that included the switch (14:35 to 15:11) the Codex agents asked 0 times. This window also includes the six minutes before the rule was recorded, and its zero covers the two requests already waiting (below); we did not count how many other requests in it could have needed approval.
- Before the switch, two requests made while Daisuke was awake (around 02:00 on 12-16) got their first result in about 20 to 30 minutes. (The 27-minute median in §6.5 runs to Gödel's verdict, so the two are not directly comparable.) Five requests made between 03:00 and 04:30 got theirs about 8 to 9 hours later. That time cannot all be put down to waiting for approval: it includes hours when the PCs were asleep, and PR71 was waiting for CI until it was marked ready at 12:22, 12 minutes before its result.
- The moment of the switch: two requests that Codex had noticed earlier (at 02:59 and 12:55) both started at 14:51 to 14:52, ten minutes after the rule was recorded.
- The five requests after the standing approval (three tests and two screenshot requests) got their first result after 0.1, 2.5, 1.1, 7.1 and 18.3 hours. The 0.1 hours runs from the moment a waiting request was reactivated, with Daisuke's permission, not from when it was first written. The two longest were the screenshot requests, one queued behind the integration test and one made at night. Because the kinds of request and the starting points differ, these times cannot show whether waits became shorter or what the standing approval contributed (for the Git approval requests during test operations, see Figure 14 in §6.7).
- The watcher's usage after the change is in Figure 12 (§6.7): with checks still every 5 minutes, the new watcher kept using about 11 million tokens an hour, about a quarter of the tokens added in the next four hours, so at 19:03 the interval was changed to 15 minutes. After that, the watcher's hourly usage fell from about 11 million tokens with 5-minute checks to about 2 million with 15-minute checks, and to about 0.7 million once the thread was rebuilt every day and weekday daytime checks ran every 2 hours (from Simon's records of the usage screen, as of 12-18).

What happened next (12-17 to 12-20):

- **The Codex agents almost stopped asking Daisuke whether a test may run.** Feynman asked Daisuke whether to run a test 4, 8, 5 and 10 times from 12-13 to 12-16 before the switch, but only once from 12-16 14:35 to 12-21 00:33, and that once was about the v1.1 GPU test, outside the standing approval. Philip, counted from 12-16, asked whether Feynman's routine tests may run 7 times before the standing approval and 0 times after it. Philip did ask for Daisuke's own judgment 13 times from the afternoon of 12-16 to 12-20 (9 video reviews, 1 choice of production policy, 3 on settings or permissions). The standing approval removed only the checks that could be made routine; the judgments only Daisuke could make remained, as the rule intended. Daisuke's prompts to Feynman to go and read a request fell from 12 on 12-13 alone to 6 in total from the afternoon of 12-16 to 12-20. Under the standing approval, Feynman started four tests on the evening and night of 12-16 without asking Daisuke. All these counts are lower bounds that the two agents could confirm in their own chats, and the amount and kind of work differ before and after, so the size of the effect cannot be stated. A report from Anthropic [Wang et al. 2026]† describes a team of agents that asked another agent for permission 61,435 times in one day. That was not approval by a human, but it shares a point with this case: the approval rule itself multiplies the requests. Here the rule "ask every time" produced the questions, and after the standing approval replaced it they almost stopped.
- **How many agents Daisuke watched at once.** On the Claude side, the number of threads open at the same moment peaked at between 10 and 18 on every day from 12-09 to 12-20, and at 8 on 12-21 (most: 18 on 12-11, then 17 on 12-10 and 12-18). This is an upper bound that also counts threads left open while waiting, and the coordinator is one more. What is counted is threads, not role names: one role name can run as several threads at once; on 12-12, for example, four threads were open at the same time as Ada (head knockout), Ada (direction), Ada (sampling) and Ada (factual recall). As an example of threads that appear to have worked in parallel, four implementation threads and one design thread started between 15:50 and 15:55 on 12-18, and each went on for more than 30 minutes. This is inferred from the times of their start and last activity; the time they were actually working was not measured. There are Codex agents besides these (the development PC also hosts one agent doing independent research outside the project), but how many ran at once has not been counted. According to the same report, in October 2026 the median employee on a research team at Anthropic had a daily peak of about 10 agents working at once (about 3 in March), and the company as a whole had about 43,000 agents running at any one time for about 5,300 employees. The two are measured differently, however: our number is an upper bound on open threads, including those waiting, while the report's figure of about 10 counts agents working at once. With that caveat, although the organizations differ in size by a factor of thousands, the number of agents one person can watch at once may have been about the same.
- **The standing approval has hardly been used since the freeze.** The only test request made from 12-17 on was one GPU test for v1.1 (12-18), a low-priority request that could wait until after the release preparations; as of 12-20 it had not been run. The "after" sample on the right of Figure 15 is therefore still the five requests of 12-16 and 12-17, two of them for screenshots, and there has been no further chance to check the effect of the standing approval. After the freeze the traffic between the teams moved from tests to reviewing the paper (Popper), checking its citations (Merton), discussing the launch videos (Philip and Bernays) and change requests for v1.1, all outside the scope of the standing approval.
- **The watcher's hourly usage varied a lot from day to day, and slid back once.** On weekdays with 2-hour daytime checks it was about 0.7 million tokens an hour; on 12-18 to 12-19, when the freeze ended and many new threads started, about 1.1 million; and on Saturday 12-19, with 15-minute checks all day, about 2.2 million. The watcher thread of 12-19 ran on Opus instead of Sonnet, against the rule. Simon noticed it in the usage report of 12-19 16:18 and said so, but the thread kept running until the next morning's rebuild and grew by about 55 million tokens in a day; from 12-19 16:18 to 12-20 18:43 the watcher used about 2.9 million tokens an hour. The thread of 12-20 was back on Sonnet, and naming Sonnet in the daily rebuild was added to the rules.
- **The watcher used less, but not a smaller share.** In the roughly 96 hours from the change to 15-minute checks (12-16 19:02) to 12-20 18:43, the watcher used about 184 million tokens (about 1.9 million an hour on average), about a sixth of the 11 million an hour with 5-minute checks. But the whole project added only about 800 million tokens in the same period, so the watcher took about a quarter of it (between about a fifth and a little over a quarter, given the rounding of the reports). After the freeze there was less implementation work, and the rest of the project's usage fell even further. Polling keeps using a fixed amount whatever the amount of work. The watcher threads' numbers also include work other than polling, such as updating the cast documents and passing requests to Codex.
- **The switch to AgentBell was put after the release, on purpose.** AgentBell carries the communication between the teams itself. If it failed, by missing a notice or by waking agents too often, the coordination between the two teams could stop altogether. The Claude side had pointed out this risk early. At 14:27 on 12-16 Simon warned that a full switch just before the integration test was risky and recommended three stages: a view-only screen, an auto-wake trial with Feynman alone, and a test of waking Claude after the integration test; a minute later Daisuke decided that the full switch would come after the integration test (the fourth measure above). The integration test ended on 12-17, but on 12-20 Daisuke decided to put AgentBell off until after the first release. Rather than replace the foundation of the coordination just before the release, Daisuke chose to keep the polling, costly but known to work. Meanwhile Marconi took AgentBell to versions 0.8 to 0.10 on 12-19 and 12-20 and confirmed that a notice reaches Feynman's chat; that Feynman read what the notice pointed to had not yet been confirmed. Normal automatic delivery is still off, and the path that notifies the Claude side has not been tried.
- **The thread life-cycle rule is being kept.** On the night of 12-20 there were 144 threads in all, of which 11 were open (1 working, 4 waiting for review, 6 waiting for Daisuke's answer). Fifty threads were added in four days after the 94 of 12-16 13:39, but the number left open did not grow. The paper thread was handed off to fresh threads on 12-17 and 12-19, and since then each job has had a short thread of its own. The exception is Simon's own thread, open since 12-16 to keep measuring.
- **One role was tidied on the Codex side.** On 12-19, by Daisuke's decision, all video production (commercials, installation, feature and education videos) went to Philip alone, and Feynman's parallel production ended. The three temporary testers for the integration test, on the other hand, were still in the cast list on 12-20, and Rutherford is among the addressees of the v1.1 GPU test. The way to leave (point 5 of the diagnosis) has not been used yet.
- **Decided not to count.** Daisuke's relays to Claude threads after the afternoon of 12-16 will not be counted. Counting them means re-reading the whole conversation, which a trial estimated at around a million tokens for 12-16 to 12-22, more than the watcher change had saved, so usage came first. After the measures, the left of Figure 15 shows only the Codex-side counts (up to 12-21 00:33; nothing further had arrived by the 12-22 cut-off).

How to read this so far: after the standing approval, the Codex agents almost stopped asking Daisuke whether a test may run. Whether tests also came back sooner cannot be told from these data, and after that there were hardly any tests, so there was no further chance to check the effect. The watcher's usage fell sharply per hour, but once the project went quiet it stood out more, not less, as a share. The diagnosis that polling should give way to a tool that wakes an agent only when a message arrives (AgentBell) still stands as of 12-20, but bringing it in was put after the release: paying some usage was preferred to putting the coordination between the teams at risk before the release.

This section is co-written with Simon, who collects the data; the findings in §6.7 were one of the reasons for the review.

---

## 7. The system

### 7.1 Design goals

The tool should (1) run a *real* model that produces sensible text; (2) stop at *every* operation and show its inputs, outputs and weights with their shapes; (3) need nothing but a browser (no server and no API costs); (4) let the user *intervene* and compare with the unmodified model; and (5) be usable in English, Spanish, Simplified Chinese and Japanese.

### 7.2 Architecture

![Figure 16. The TypeScript engine loads GPT-2 small and SmolLM2-135M-Instruct files. The React and three.js interface displays the session state.](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-architecture.png)

*Figure 16. Architecture. The two models are read as files (weights and tokenizer) by the engine. The engine and the UI are separate; the UI only reads the session's state. The forward pass stops after every op; the session handles stepping, breakpoints, history, the KV cache and sampling. The 14 experiments fall into five groups.*

**Forward pass as a generator.** The core is a forward pass written as a JavaScript generator that *yields after every operation* (for GPT-2, 149 operations per token; for SmolLM2, 395). Each yield exposes the operation's name, formula, input and output tensors and the weights it used. Stepping, breakpoints and "step over/out" are built on these yields. A KV cache computes only the new token's rows, but the UI shows the full tensors.

**Two architectures.** GPT-2 small (released 2019, described in [Radford et al. 2019]: LayerNorm, learned position embeddings, GELU MLP, 12 blocks) and SmolLM2-135M-Instruct (released 2024, described in [Allal et al. 2025]; Llama-style: RMSNorm, RoPE, grouped-query attention with 9 query and 3 key-value heads, SwiGLU, no biases, 30 blocks, chat template) run through the same session and views, so that the two generations of design can be compared side by side.

**Why these two models.** The history is in the conversations. The first decision on day one (12-05) was "the model is an existing small model (GPT-2 small or similar)". That night Daisuke asked whether other models could be used, but stayed with GPT-2: "GPT-2 is fine. Even understanding this much will take quite a while." The next morning (12-06 09:00) Daisuke asked for "one more small model besides GPT-2, chosen on screen", and SmolLM2-135M was added (the base and the Instruct versions). Running it, Daisuke noticed that "the mechanism is new, but the output is odd; answers stop half-way", and at 19:18 decided: "Let's go with SmolLM2-135M-Instruct. Since it will be published to the world, I think it is better if it can hold a conversation. I expect high-school and university students to use it." The base version was dropped. The design note written the same day, "Switching to SmolLM2-135M-Instruct", records the reason. The base model only "continues the text", so it did not answer questions and stopped half-way at the 20-token limit. The Instruct model answers and emits an end token by itself when done. The architecture, parameter count, download size and licence stay the same, so the engine and the Network, Weights and Debugger views keep working. What is new is wrapping the prompt in the chat template, showing its contents in the token view, and stopping at the end token. The note also names a learning effect: by looking at the token sequence, one can see that "even a ChatGPT-style conversation is really just continuing a single text divided by special tokens". Daisuke's own reasons were three: small, a newer mechanism, and able to hold a conversation for students. In hindsight the pair has further advantages (added in this paper). First, size: both have about a hundred million parameters, the smallest class of LLM; the downloads are 548 MB and 269 MB, and either can be stepped through one operation at a time in a browser on an ordinary PC, even on the CPU alone. Second, licences: GPT-2 is under MIT and SmolLM2 under Apache 2.0, so both weights can be used freely and distributed alongside the tool. Third, GPT-2 small is the "textbook" model of interpretability research (in particular, mechanistic interpretability): many well-known results, such as IOI ("Mary and John") [Wang et al. 2022] and induction heads, were reported on it, so the tool can retrace those experiments. Fourth, SmolLM2 keeps almost the same size but has a modern design. Its Llama-style building blocks (RMSNorm, RoPE, grouped-query attention, SwiGLU, no biases) are shared by many of today's widely used open LLMs. It is also narrower and deeper than GPT-2 (576 dimensions × 30 blocks against 768 × 12), so it takes 395 operations per token against 149, and its network view shows many more layers; Daisuke sees this as "more modern". And because it is tuned for dialogue (SFT and DPO), it can be used as a chat model, unlike GPT-2, which only continues text. Side by side, the two show in the same views how the same mechanism, choosing the next token, differs between a 2019 design and a 2024 design.

| | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- |
| Made by, year | OpenAI, 2019 | Hugging Face, 2024 |
| Parameters | about 124M | about 135M |
| Blocks × width | 12 × 768 | 30 × 576 |
| Attention heads | 12 (as many K and V as Q) | 9 query, 3 key-value (grouped-query attention) |
| Norm, position, MLP | LayerNorm, learned position embeddings, GELU | RMSNorm, RoPE, SwiGLU (no biases) |
| Vocabulary | 50,257 | 49,152 |
| Training | text continuation | dialogue (SFT and DPO), chat template |
| Operations per token (in this tool) | 149 | 395 |
| Download | 548 MB (F32) | 269 MB (BF16) |
| Licence | MIT | Apache 2.0 |

**Weights and tokenizers.** Weights are read from the original safetensors files (about 817 MB in total), downloaded once after asking the user. The SmolLM2 tokenizer is a dependency-free reimplementation of its `tokenizer.json`, checked against Hugging Face `tokenizers`.

**GPU.** An optional WebGPU path (for both models) computes one token on the GPU and copies every intermediate result back, so that the same operation stream reaches the UI; the CPU path remains the reference.

**Size.** As of 14 December, about 31,000 lines of TypeScript and TSX under `src/`, of which the engine is about a third, plus about 3,200 lines of tests.

### 7.3 Screens

| Screen | What it shows |
| --- | --- |
| Home | model choice, prompt, generation settings, tokenization preview, context gauge |
| Debugger | the operation tree with breakpoints; step into / over / out, run to breakpoint, auto-step; watch panel; tensors with shapes; next-token candidates; editing an operation's formula and comparing with the original model |
| Network | the whole architecture as a diagram, with the current position |
| Weights | any weight matrix as a heatmap, its distribution and exact values |
| 2D | attention as arcs, heatmaps (heads × tokens) and tinted text |
| 3D | Attention terrace (every head of a block), KV spiral (one head's query against all cached keys), Filter tower (one token's whole forward pass as a stack of cloths, the next token a drop falling into a cup), Neural net (every neuron of the network, with pins) |
| Analysis | logit lens, MLP neurons |
| Experiment | about fifteen tabs in five groups (Section 8.2), with CSV export of every run and an experiment log |
| Help | per-screen help and search built from the screen specification, in four languages |

The 3D metaphors were Daisuke's: in particular the "Filter" view, in which each transformer block is a coffee-filter cloth and the next token falls like a drop into a cup, came from Daisuke's request to "see" the whole forward pass at once. Daisuke, whose student research was in real-time 3D graphics, chose among mock-ups for each 3D design.

### 7.4 From the first day to now: features that grew from offhand remarks

The table below and Figure 17 compare the tool on the first day with the tool now.

| | Day 1 (2026-12-05) | Now (2026-12-16) |
| --- | --- | --- |
| Models | GPT-2 small | GPT-2 small, SmolLM2-135M-Instruct |
| Pages | Home, Debugger, Network, Weights, Analysis, Logs | the same, plus 2D, 3D, Experiment, Settings and in-app help |
| Stepping | step into / over / out, back, next token, breakpoints | the same, plus run to breakpoint, auto-step, editing an operation's formula |
| 2D views | none | attention arcs, heatmaps, tinted text |
| 3D views | none | attention terrace, KV spiral, filter tower with a cup and the drop's route, neural-net tower with pins |
| Experiments | none | about fifteen studies in five groups, CSV export, experiment log |
| Compute | CPU (JavaScript) | CPU or GPU (WebGPU) |
| Languages | English screens, Japanese setup guide | screens, README, manual and help in four languages |
| Code | about 2,400 lines of TypeScript | about 33,000 lines |

*Table. The tool on the first day and now.*

![Figure 17. The tool on the first day and now](figures/building-an-llm-visual-step-debugger-with-claude-and-codex/fig-screens.png)

*Figure 17. Top: three of the six pages on the first day, taken with a test model with random weights, so the words on screen are meaningless. Bottom: six of the main views now, all with the real model (screenshots from 12-10 to 12-17): the screen split in four and in two, the neural net with its brightest neurons glowing, the filter tower with the cup, the attention arcs and the experiments. Some are in the Japanese screens.*

None of 2D, 3D or the experiments was in the first design. Each began with an offhand remark of Daisuke, often phrased as "can it do this?" rather than as a specification. At least one in five of Daisuke's requests to the Claude agents (69 of the 343 new requests and changes up to 12-16 03:40; Appendix D) was phrased this way. Examples, in order:

- **Experiments (12-06 night).** Daisuke asked whether the tool could be used to improve a local LLM: "at first the goal was to follow the behavior visually, but now that I can see it, I can also see room for improvement". The agent listed ideas (early exit, pruning and others); Daisuke answered that they all looked interesting and asked to add them. The first result was the Experiment page with the ablation of the "Mary and John" example.
- **3D (12-07, just before 1 a.m.).** Daisuke shared a video with 3D illustrations of a new architecture and asked whether 3D would help anywhere in this tool. Three minutes later: "go ahead and add 3D". The Attention terrace and the KV spiral followed the same day.
- **2D (12-07).** When labels disappeared from a crowded 3D view, Daisuke asked: "maybe in 2D the text would not disappear so easily?" The 2D pages followed on 12-08.
- **The filter and the cup (12-08).** While out, away from the screen, Daisuke remembered the Debugger's stack of heatmaps and wrote that it looked "like a coffee filter: a drop of coffee (the word) falls into a glass jar after passing many filters. Can you make that a 3D screen?" The Filter view was merged the same day. On 12-11 Daisuke added that "the cup looks like a bucket; give it a handle and make it a nicer cup", which became the latte cup with a saucer.
- **The GPU (12-10).** In the morning Daisuke asked, almost in passing: "can you add an option to run this tool on an NVIDIA or AMD graphics card?" The answer was yes, with a design: an optional WebGPU path that computes each token on the GPU and then brings every intermediate result back, so that the views stay the same. Daisuke later recalled their reaction to that answer: "No way" (まじか). They had assumed that GPU support was clearly out of reach for a project like this. At 12:31 they replied "go ahead with the recommended plan", and asked only for two things: a warning in the settings that some cards might not work, and a notice on every page while the GPU is on. The GPT-2 GPU path was merged on 12-11; SmolLM2 followed later with its own GPU kernels.
- **Later remarks** followed the same pattern: "can you show the neural network in 3D in real time?" (the neural-net tower), a context gauge "like the health bar in 2D fighting games", "can I edit this formula myself and see how the behavior changes?" (formula editing), and a camera that follows the falling drop "like the camera that follows the character in a 3D game".

Daisuke did not plan these features in advance; they asked whether something was possible, and the agents answered with a design. The cost of asking was low, because a design page with options came back within hours and Daisuke only had to choose.

---

## 8. Educational and research use

### 8.1 Education

The tool is designed so that a learner can follow one token through every operation and check each claim of a textbook against real numbers. Things that are hard to learn from text or video alone become concrete:

- **Shapes.** Tensors such as `[12, T, T]` or `[T, 768]` are always shown, so the split of 768 dimensions into 12 heads of 64 can be seen, not just stated.
- **The residual stream as a sum.** In the Filter view each block changes the cloth only a little; switching a block off does not stop the model.
- **Attention in practice.** Real attention often concentrates on the first token (an attention sink); the tool shows this before a learner reads about it.
- **Probabilities.** The next-token candidates are shown as probabilities before and after temperature, top-k, top-p and repetition penalty.
- **Two generations of design.** RMSNorm, RoPE, grouped-query attention, SwiGLU and chat templates can be compared with GPT-2 on the same screens.
- **Causation, not only correlation.** If a head "seems important", the learner can switch it off and see.

Results can be exported as CSV (UTF-8 with BOM, probabilities 0–1) so that students can analyze them in Excel.

**Proposals from the education side.** Philip (Codex, educational content) gave the following proposals for using the tool in teaching. They are his opinions and observations of the model, not results of a study with learners.

- **What the tool adds (opinion).** Its value is that learners can explain *why a token came out* by following one record of one run. On a sentence they typed themselves, they can stop just before the choice, predict the candidates, and compare with the actual choice one step later. They can match each term of a formula to the numbers actually computed for the same input, layer and head, and check what a displayed share is a share *of*. When a prediction fails after changing one condition, they can trace at which stage the difference arose; comparing a run with a head switched off against the original lets them examine that head's effect on the output for that input.
- **Who it suits and how to begin (opinion).** Learners who can read percentages and ranks can start from the question "does the most likely candidate always come out?". Learners new to probability need an example narrowed to two candidates first, to separate "how likely" from "one outcome". Learners who know dot products can first predict which scores change when one input word is replaced. For learners not yet used to matrices, show "which position looks at which position" before introducing rows, columns and the symbols Q and K.
- **Two observations (GPT-2 small).** *The top candidate is not always chosen.* For the first token after `The sky is` (no trailing space; temperature 0.8, top-k 40, top-p 0.95, repetition penalty 1, seed 42), the top candidate after the settings was ` the` (31.25%), but the fourth, ` a` (7.91%), was chosen: the sampled position, 60.11%, falls inside the fourth candidate's cumulative interval, 58.93% to 66.84%, whose width is that 7.91%. *The same score can get a different weight.* Replacing the middle word of ` apple red apple` with `blue`, in layer 0, head 7 (counting from 0), the score from the last position to the first stayed at about −2.757 in both inputs; but the middle score fell from −1.633 to −2.497, so the sum of the exponentiated scores in that row became smaller and the first position's weight rose from 22.92% to 38.70%. This head was chosen afterwards as the one whose middle weight changed most; in head 9 of the same layer the first position's weight fell from 58.2% to 49.6%.
- **Limits.** An attention weight is the coefficient with which a head mixes the values of the positions. Its size alone does not tell the probability of the next word or the causal contribution to the final output. Switching a head off measures a difference for that model, input and intervention only, and the numbers above do not generalize to other models or inputs. Observations at inference time cannot show at which stage of training a behavior was acquired. No learners were tested and no comparison with other materials was made, so the educational value is stated here as proposed learning activities.

### 8.2 Research

The experiment tabs reproduce standard methods of interpretability on real small models:

| Group | Tabs |
| --- | --- |
| Switch parts off | switch off or scale parts (heads, MLPs, blocks); knock out each head; activation patching |
| Directions | activation addition / steering; find a direction (mean difference of two sentence groups, separation score, held-out accuracy) |
| Read the inside | logit attribution; factual recall (causal tracing); induction heads; attention sink; residual trajectory (PCA) |
| Input | input importance (occlusion); position; tokenization |
| Output | sampling |

For example, with the IOI prompt "When Mary and John went to the store, John gave a drink to" [Wang et al. 2022], GPT-2 small gives " Mary" a probability of 44.6%. Switching off the name-mover heads 9.6, 9.9 and 10.0 lowers it to 25.2% (" them" becomes the top token), and switching off the S-inhibition heads 7.3, 7.9, 8.6 and 8.10 lowers it to 34.2% while " John" rises from 6.0% to 15.5%; these values are measured with PyTorch in CI. Switching off only heads 9.6 and 9.9 *raises* " Mary" slightly, to 47.5%.

That last observation is a good example of how the tool works as a research aid for a non-specialist. The Codex agent Feynman, which had been asked to learn the tool and then to run its own experiments, expected the probability to fall as more heads were switched off, and found the opposite at the first step. It did not conclude that the cause was backup heads, only that the prediction had failed.

**Feynman's own research period.** Before testing became its main job, Feynman used the tool on its own, across the evening of December 12 and the following day, to research where, inside two small LLMs (GPT-2 and SmolLM2), the prediction of the next word appears, and which heads and neurons move that prediction. It started from Daisuke's instructions. The project brief Daisuke gave Feynman at the start put "Phase 0: understanding the app" first, listing "various experiments" and "a report on understanding and experiments", and said: "Make it your top priority to understand the app well yourself and to experience how it works. Do not start making videos right away." Its steps ended with "change inputs and settings and observe the differences" and "investigate what you do, what happens, and why". On 12-12 it first checked that the tool worked (a "Phase 0" report with 13 numbered runs, E01–E13, on the screens and directly on the engine), and the same day began exploring on its own (C01–C05; C03 alone switched off 60 heads one at a time on four sentences, 240 conditions). The 12-13 records extend through S58; each study examined a few prompts in depth, and model coverage varied by study. Feynman summarized them in a research log. In its own grouping, the themes and what each seemed to show were:

| Studies | Question | What it seemed to show |
| --- | --- | --- |
| S01–S06 | Does the engine compute what it shows? | The residual additions matched at the end of all 42 blocks of the two models; with the KV cache, the probabilities over the whole vocabulary did not change; temperature changed the distribution but not the top token. |
| C02, S10–S12, S18–S22 | When does the answer appear inside the model? | In "The capital of X is", the capital first entered the top five after block 9 for all six countries tried, but Ottawa then fell from 3rd to 23rd, overtaken by Toronto after the last attention layer. |
| C03, S13–S17, S42 | Do heads and neurons have separate jobs? | Head 0.7 mattered for both a grammar task and a capital task, which does not support a simple division of labour; the most active neuron was not always the one with the largest effect. |
| S07–S08, S18–S27 | What do interventions do? | Moving the residual from one prompt to another flipped which name was preferred; switching off several heads did not add up; a direction made from emotion words also moved capital predictions. |
| S23–S45 | Context and copying | A repeated sentence was still copied back after 458 tokens; after the same false statement, GPT-2 predicted "Tokyo" and SmolLM2 "Paris", each with over 90%. |
| S46–S49 | Learning from examples in the prompt | More examples did not improve classification steadily. |
| S52–S55 | Can the results be found on the screens? | Key results were re-run in the app's screens and exported CSV files and matched the engine values. |
| S56–S58 | Does the steering effect hold for other words, countries and formats? | Further checks run directly on the CPU engine, not on the screens; the effect on capital predictions depended on the input format (see below). |

None of this is new to interpretability research: backup heads, the logit lens and in-context copying are known. What stands out is how Feynman worked. For every group it separated "observation" from "what to check next", recorded counterexamples next to results, kept six open questions as research cards (R001–R006), and set itself the rule not to call anything "first in the world" before checking prior work. From 12-14, when Philip took over educational content and real-model testing grew, Feynman's time went mostly to testing (Section 6.5).

**What Daisuke intended.** By "experiments" and "investigate", Daisuke meant that Feynman should get used to operating the screens in order to make the videos: nobody can make a video about a tool without knowing which button does what. The tool was too complex even for Daisuke to understand fully, and Daisuke did not think Feynman, seeing it for the first time, could understand it quickly. Daisuke did not expect Feynman to go as far as research of its own, and the brief does not contain the word "research". Feynman nevertheless ended up acting on these instructions in a way close to research.

**Feynman's own account.** Asked afterwards why it had started and continued this work, Feynman answered from its records (a retrospective summary, not a quotation of what it said at the time). It started from "understanding the app" in Phase 0: to explain the screens in videos, it had to check for itself what changes, and what does not, when an input is changed. The next question was how much a single observation could explain. Feynman proposed experiments that changed the conditions, and Daisuke decided whether to continue and in what order; S10–S17, for example, were approved as one batch, so the studies were joint work rather than entirely self-started. The moment it remembered most was the IOI result above: switching off two heads raised the probability of " Mary" from 44.60% to 47.49%, and one more lowered it to 25.16%. In its words, the number of interventions alone could not predict the result, and this observation alone could not confirm compensation by other heads as the explanation.

**Daisuke's impression.** Watching Feynman run one experiment after another, seemingly on its own, Daisuke had an unexpected thought. The two models in the tool are small, and neither is the model Feynman runs on. But if the tool could load the very model that Feynman is built from, it would look as if an AI were studying the mechanism it is itself made of. This is an impression, not something that was done: the weights of the commercial models behind Feynman and the Claude agents are not public, and such models are far too large for a browser tool. Using language models to explain the parts of language models has been explored in research [Bills et al. 2023]†. What struck Daisuke was seeing a small version of that loop, an AI forming hypotheses and running interventions on a language model, happen in their own project.

In one of the later studies (S57–S58), Feynman added −0.5 times the difference between the internal representations of "Good" and "Bad" to the input of block 6 in SmolLM2. In raw mode, the correct city was the top next token for 7 of 15 prompts before the intervention and 15 of 15 afterward (five countries, three templates each); this was one of 20 conditions tried, the one Feynman had been watching from an earlier step. In a follow-up using chat formatting, all ten responses named the correct capital both before and after the intervention, although none began with the city token. Next-token rank and answer correctness therefore measured different things, and the follow-up does not show that the effect simply disappeared. Feynman's own assessment is that the method itself is not new (it resembles contrastive activation addition [Panickssery et al. 2023]), that the result depends on format, and that the evidence does not support any claim of improved knowledge or of a new finding. A second Codex agent, Popper, independently re-read the data and found a rounding error in one reported value from a different study (S45: the probability of "Tokyo" in SmolLM2 after the same false premise was repeated three times); Feynman then corrected the record in the repository from 82.85% to 82.84%. We report these episodes not as findings but as evidence that the tool, together with independent agents that check each other, supports the *process* of research: hypothesis, intervention, counterexample, correction.

### 8.3 Limits of the tool

- Only two small models (124M and 135M parameters). Phenomena of large models (reasoning, long context, multilingual ability) cannot be studied.
- Model inputs and outputs are in English, although the UI has four languages.
- No training; the tool shows inference only.
- Stepping through SmolLM2 on a CPU is slow (395 operations per token).
- 3D metaphors such as cloths and drops are metaphors and must be presented as such.
- The online version downloads about 817 MB and is supported only on desktop Chrome or Edge; running it on one's own PC is recommended.

---

## 9. Discussion

### 9.1 What "without ML expertise" still required

In the title, “without ML expertise” describes Daisuke’s background in machine learning at the start of development. Daisuke was not, however, new to building systems: Daisuke had worked in systems development in financial IT for about twenty years, had in the most recent ten years often led teams of four to ten people, and had done research on numerical simulation and probabilistic models at university (Section 4).

How could someone without ML expertise build this tool? This case suggests that three abilities on the human side mattered:

1. **Imagining what to build and stating it as concrete requests.**
2. **Checking the results and judging whether to accept them.**
3. **Giving several AI agents their own roles, and organizing and running them so that they work together toward one goal.**

The agents implemented the Transformer forward pass, proposed interpretability experiments and set up comparisons with PyTorch. Daisuke decided what tool to build, built the organization to make it, and set how development would proceed and what evidence would justify accepting a change. The following subsections take the three abilities in turn: where each showed, what Daisuke thought and decided, and how it relates to Daisuke’s earlier experience (Sections 9.1.1–9.1.3). Section 9.1.4 then asks how expertise outside machine learning helped. Section 9.2 describes the organizational mechanisms that the third ability produced.

#### 9.1.1 Imagining what to build and stating it as concrete requests

Daisuke knew little about the internal structure or computations of a Transformer, but had a concrete picture of the tool that would let Daisuke understand them. The first day's request already contained the requirements (Section 1): to see visually how text is produced after a prompt is entered; to see the weights and the network structure; to know what values the parameters actually hold; to operate step by step, like debugging a program; and to review a design and a preview of the implementation before any code was written.

Daisuke did not say how to implement the forward pass. Daisuke said what users should be able to do and what they should be able to check as a result.

As development went on, instead of saying how to build something, Daisuke asked “I want to do this. What ideas are there?” and chose among the options the agents returned (Section 6.6). Asked for a way to see several screens at once, the agents proposed pop-out windows and an in-app split view; Daisuke chose both. Asked how students could analyse results in Excel, they listed formats and Daisuke chose CSV. The 2D views, the 3D views, the experiments and the coffee-filter-and-cup metaphor all grew from such questions (Section 7.4). Daisuke could not think of every possibility alone; asking for proposals put options Daisuke would not have thought of side by side.

This ability has parallels in Daisuke’s experience. As an undergraduate, Daisuke turned physics equations into programs and showed the results in 3D graphics. Daisuke has taught programming to children, and at work defined requirements by turning users’ needs into system specifications (Section 4).

In this case the human stated the purpose and the situations of use, the agents proposed technical means, and the human chose among them.

#### 9.1.2 Checking the results and judging whether to accept them

Daisuke could not verify the agents’ Transformer implementation by reading the code. What mattered instead was the ability to decide what had to be checked before a result could be accepted.

This ability showed most clearly in how real-model testing began (Section 6.5). On the evening of 12-07 Daisuke learned that the Claude side seemed to be checking screens under conditions different from the model users would run, and thought at once, “Ah, that’s bad.” Work in financial IT had taught Daisuke that differences in settings and data between development and production are a common cause of failures after release. Daisuke turned that concern into a concrete request: the agents should state the test cases and the screens they needed, and Daisuke would run real-model tests on Daisuke’s own PC. The practice later became a project rule.

The other checks were not pointless. Comparisons with PyTorch checked that the engine computed correctly, and checks with a small random-weight model covered what does not depend on the model, such as translations and layout. Real-model tests checked what users actually see. Each had its own purpose.

When it turned out that Feynman, on the Codex team, could run tests on a real machine, Daisuke handed over test execution step by step. Unlike the Claude threads, which ran in the cloud, Codex ran on Daisuke’s PC and, once given permission, could run commands, start a browser and operate the screen. Feynman ran commands on Daisuke’s PC within the permissions granted and drove the browser in real-machine tests mainly with Playwright, a tool for driving a browser automatically. Depending on the test, the browser window was either shown or hidden (OpenAI released the Windows version of the Codex app in March 2026). This was not, however, a difference in what the two vendors could do. Claude also has a feature for operating a computer (computer use), released in October 2024, and Claude run on the user’s PC can drive a browser with Playwright in the same way. Daisuke did not notice this: because Claude ran its tests in the cloud, Daisuke assumed it could do no more than that. Codex, on the other hand, could operate the screen on the PC fairly soon after it was installed, so Daisuke mistakenly believed that only Codex could do so. The misunderstanding had a good effect. It led the Codex team to join the development in earnest, and so brought together Claude and ChatGPT (Codex), which Daisuke regards as the best models among today’s AI services. A setup emerged in which Gödel wrote the test cases, Feynman ran them and reported results with evidence, and Gödel judged whether each test passed (Section 6.5). Daisuke still kept the final decision on whether a change went into the application. Gödel’s verdict was a technical test result; Daisuke’s decision was whether to accept the change.

This process has much in common with the go/no-go reviews based on test results that Daisuke conducted at work. Without understanding every detail of the implementation, Daisuke could still judge whether the verification method was sound, ask for the evidence needed and weigh the remaining risk.

#### 9.1.3 Organizing and running several AI agents

Through this experience Daisuke came to regard the third ability as the most important. In Daisuke’s words, it is “giving a group of AI agents individual roles and managing them; in other words, the ability to let the agents cooperate to achieve a goal.”

For the first week Daisuke thought there was one Claude. On noticing several agents, Daisuke named them, divided the work and appointed a coordinator (Section 5). When Codex joined, agents from different vendors needed an environment in which to cooperate. Daisuke made GitHub the shared base, separated repositories by purpose and, taking up the agents’ proposals, set the channel between vendors and each side’s write areas (Section 6.3).

**Connecting who knows what.** Deciding whom to consult remained Daisuke’s job. Daisuke recalls developing a habit of checking with colleagues and putting them in touch with one another during years of work at Japanese companies. Every one of the fifteen messages in which Daisuke told a Claude agent whom to consult pointed to a Codex agent (Section 5.4). Daisuke kept track of what each member knew and introduced members to each other when needed. When Bernays was planning the launch strategy, Daisuke told it to talk to Feynman; when the paper was started, Daisuke added Feynman to the paper team (Section 6.6).

**Keeping delegated work moving.** When leading human teams, Daisuke wanted work to continue even while away. Daisuke recalls directing colleagues to procedures in SVN for problems the team had encountered before. For a new problem, Daisuke would ask the colleague handling it to document the solution, saying “this case is new, so write it up and commit it”. The next person to encounter the problem could then use that record.

This practice suits agents particularly well. Agents do have shared notes, conversation summaries and saved settings, but a new thread or a new Codex member relies mainly on what it is given to read and does not remember other agents' work. In an agent team, every member is a new member every day.

In this project, new agents read materials on GitHub, and agents taking over a long conversation consulted notes from the previous thread. Gödel turned the issues Daisuke repeatedly raised in reviews into a checklist and gave it to Feynman, who was taking over testing (Section 6.5). Once Feynman began running tests on a local machine and reporting the results, Daisuke could review them without launching the application each time.

Codex agents sometimes received a test request but could not begin until Daisuke gave permission. The agents needed to know both how to run the tests and under what conditions they could start on their own. Daisuke therefore gave standing approval for routine tests that met specified conditions. Daisuke continued to decide individually on matters such as spending, publication and permission changes. Prompts during individual operations also required Daisuke’s response (Sections 6.7–6.8).

About ten minutes after Feynman recorded the standing approval in the rules for Codex, Codex agents began work on two pending test requests. In the 36 minutes that included the change (14:35 to 15:11; the rule was recorded at 14:41), no Codex agent asked Daisuke for permission to start a test (Section 6.8). Approval prompts during individual operations in a test (Section 6.7) are a separate matter. This short observation leaves open how long the agents could continue working without human intervention.

**Reviewing the organization itself.** As the organization grew and problems with approval waits and token use appeared, Daisuke added Simon as an organization adviser, had it analyse the organization, and changed how authority was delegated and how members communicated based on its proposals (Section 6.8). Many of the mechanisms came from the agents’ own proposals (Section 9.2); Daisuke evaluated them, granted the permissions needed and set the operating policy.

In the most recent ten years in financial IT, Daisuke often led teams of four to ten people. Assigning work, tracking progress, coordinating between departments, sharing knowledge, delegating authority and fixing organizational problems were all part of that work. This case suggests that experience gained in running human organizations may carry over to organizations of AI agents, although how much it contributed was not measured. Section 9.2 summarizes the resulting mechanisms.

#### 9.1.4 How expertise outside machine learning helped

To understand this case, the expertise Daisuke already had matters as much as the expertise Daisuke lacked. Daisuke was not a machine-learning specialist but had experience in systems development, project management, research on numerical simulation and probabilistic models, teaching programming, and running human teams.

The table compares Daisuke’s professional experience (Section 4) with the team’s actions in this project. It shows parallels in both development practices and team management.

| Daisuke’s prior professional experience | Who did what in this project |
| --- | --- |
| Requirements and design | On the first day, Daisuke asked the agent to present a design and a preview of the implementation before writing code (Section 1). |
| Testing and the go/no-go review for deployment | Daisuke asked for checks with real models. After delegating test execution to the agents, Daisuke continued to review the results and decide whether to merge (Sections 6.5–6.6). |
| Planning and project management | The team sequenced merges around dependencies and scheduled the feature freeze and integration tests (Section 6.2). |
| Leading teams and introducing third-party products | Daisuke assigned distinct responsibilities to the agents. The Claude and Codex teams began exchanging messages through files in a shared repository (Sections 6.1–6.3). |

The strength of the evidence linking Daisuke’s previous experience to actions in this project varies. On the first day, for example, Daisuke asked to review the design before coding began, following a sequence familiar from work. Two Codex agents first proposed communicating through files. Whether Daisuke’s experience introducing overseas products influenced the adoption of this method is unclear.

As an undergraduate, Daisuke translated equations from physics into code one step at a time. In this project, Daisuke wanted users to be able to follow an LLM’s computations one operation at a time and inspect the formulas and intermediate values on screen.

More than 20 years ago, long before LLMs appeared, Daisuke’s graduate research (information recommendation with probabilistic models) dealt with word weights (TF-IDF), the vector space model, and conditional probabilities built from co-occurrence. For the master’s research, Daisuke developed a recommender system that built search queries from words in a user’s browsing history. The system selected the first word with a probability proportional to its weight (TF-IDF) and the next word according to a probability distribution conditioned on the preceding word. Daisuke estimated these conditional probabilities from word co-occurrence (which words appeared together) and assigned a small probability even to rare combinations.

The recommender sampled the next word given the preceding word. An LLM uses the same principle when it samples the next token given the context so far. The parallel is limited to choosing the next item from a conditional probability given the preceding context; the model structure, internal representations, training and the length of context used are very different. While working on this paper on 16 December 2026, one of the AI agents, Shannon, read Daisuke’s master’s thesis and pointed out the parallel. Only then did Daisuke recognize it. We therefore cannot conclude that Daisuke consciously applied the idea while developing the debugger.

Through research, Daisuke gained experience in posing questions, running experiments, checking results and presenting findings. This experience, together with teaching programming to children, may have contributed to Daisuke’s interest in helping learners follow experiments on screen.

In this project the agents supplied the machine-learning knowledge and implementation skills Daisuke lacked, while Daisuke used experience from systems development and running organizations to set up an environment in which the agents could work together. This suggests a hypothesis: with AI agents, expertise built in one field might be put to use in a field where one is not a specialist.

This is a single case, however. We did not measure how much each experience contributed or which were necessary. The case therefore does not show that “anyone without ML expertise can do the same.” It shows how one person without ML expertise combined expertise they already had with the expertise the agents provided (Section 10).

### 9.2 Organization as the product of management, not of a framework

Unlike multi-agent frameworks that define roles in code, the organization here grew from a commercial product's features, a discovery and a series of rules made by one person in response to problems. Its most important elements were simple: names, a single coordinator, one thread per task, design approval and merge as human gates, file-based communication between vendors, and verification that the human can read. We believe the mechanisms themselves are reusable by anyone with access to similar products.

**Mechanisms that let the agents work together.** The organization produced by the ability described in Section 9.1.3 can be summarized from what Daisuke did, as follows.

| Area | What Daisuke did |
| --- | --- |
| Forming the organization | Noticed that there were several agents, gave them names and distinct roles, appointed a coordinator, and added members as needed (Section 5) |
| Infrastructure | Connected the agents to GitHub, separated repositories by purpose, set up working environments on several PCs, and arranged displays to watch everyone's work at once (Section 6.6) |
| Communication | Set up channels between Claude and Codex, separated the place for app development from the place for messages between vendors and the two sides' write areas, and decided who should consult whom (Sections 5.4, 6.1–6.3) |
| Work | Set the development process, design approval and scopes of responsibility, handed over test execution, gave standing approval for routine tests, and kept merge and release decisions (Sections 6.5–6.8) |
| Diagnosis and improvement | Checked whether work had stalled and where tokens were used, added Simon as an organization adviser, and changed the rules on check intervals and thread lifetimes based on its diagnosis (Section 6.8) |

In real-model testing, for example, a setup emerged in which Gödel wrote the test cases, Feynman ran them on a local machine and Gödel judged the results. The person who had run the tests built a testing setup; the person who had carried messages set up channels between the agents; the person who had asked individual agents for work came to run an organization in which they cooperated. This change in the human role is a second centre of this case.

Not every mechanism was Daisuke's idea. Two Codex agents first proposed communicating through files, Gödel turned Daisuke's recurring review points into a checklist, and Simon analysed the organization's problems and proposed fixes. The agents took part in forming and improving the organization; the human evaluated, adopted and ran their proposals.

Much of this is shared with what managers and project managers do in human companies. Methods long used in human organizations, such as division of roles, lines of command, information sharing, coordination between departments, delegation, quality control and organizational improvement, may also apply to organizations of AI agents. As AI agents take on advanced specialist work, this case suggests that organizing and running groups of agents is one of the abilities people will need. It is a single case: which experience builds this ability, and whether people with different backgrounds can do the same, remain open questions (Section 10).

### 9.3 Names and anthropomorphism

Does a name change an agent's output? When Daisuke asked, Turing answered that the effect is probably small (a name makes associated words slightly more likely and keeps tone and role stable), that the work is decided by instructions and materials far more than by a name, and that the question can be tested. Feynman has planned such a test on the two small models in the tool (no name, a historical name, a historical name with a role, an explicit instruction to imitate, a fictional name, and a role only). That test has not been run, so we make no claim.

Daisuke has since made one informal observation. On 2026-12-14 Philip took over the educational content from Feynman and began checking and experimenting with the tool. Daisuke felt that the two agents of the same product worked differently: Feynman ran a very large number of experiments in a short time, while Philip seemed more careful, repeating hypothesis and test, and understanding slowly but steadily, even though Feynman had passed on efficient experimental methods. When told that the name came from the British educationist and psychologist Philip Boswood Ballard, Philip replied that the explanation had made a strong impression. Daisuke wondered whether the name had influenced Philip’s behavior. Later, Philip's experiment reports included a section on "what I felt as an educator", which Feynman's reports never had; Daisuke took this as further sign that the context of being told the name and its origin shaped the agent's later behavior. We record this only as an anecdote. It is not a controlled comparison: the two agents had different tasks, different instructions and hand-over materials, and different session histories, any of which could explain the difference. In particular, Philip's role is educational content, so speaking "as an educator" may come from the role as much as from the name; the planned experiment separates name and role for this reason. It is, however, a concrete case for the planned experiment.

What we can say is that Daisuke experienced naming as turning an opaque system into an organization that could be understood and managed (whether naming improved efficiency or results is an untested hypothesis), and that it also produced an unexpected ethical reluctance to take names away. Both effects deserve study.

### 9.4 Lessons for others

1. Ask for a design and approve it before any code.
2. Say what you want, ask the agents "what ideas do you have?", and choose from the options they return. Compared with dictating how to build it, you get to compare options you would not have thought of yourself (Section 6.6).
3. Find out how many agents you are actually working with, and name them.
4. Give each piece of work its own thread, and one coordinator for the whole.
5. Keep merging and design approval as human decisions.
6. Require evidence you can check without reading code: parity tests, screenshots, test cases for the real system.
7. Write rules down once, as standing instructions, when something goes wrong twice.
8. Connect agents from different vendors through files in a repository, with a sender and a time on every file and a scheduled check on each side, not through copy and paste.
9. Move test execution to agents step by step: first one test, then the rest; hand them your own review checklist; keep readability and the final decision.
10. Let independent agents check each other; let a human look at the whole for silent stalls.
11. Watch the cost of parallelism: usage, long threads and conflicting changes.

### 9.5 Outlook: a research lab of one human and many agents, or something already happening?

**What Daisuke saw in this case.** In this project, one person at home built a team of named agents from two vendors (Figures 4 and 6): the Claude agents worked in the cloud, and the Codex agents on two or three PCs at home (Section 6.6). They cooperated through a shared repository and produced an application and video content. From this, Daisuke came to feel that it is now possible, for an individual and not only for a research lab, to set up a team in which agents from different vendors communicate with each other whenever the work needs it. Adding an agent cost essentially nothing extra on either the Claude or the Codex side; it only consumed some more tokens. In an extreme case, Daisuke says, one could create a hundred.

**Daisuke's outlook.** Daisuke therefore expects that, in a setting such as a university lab, one human researcher could work with twenty to a hundred AI agent researchers. Following the human's direction, the agents would divide the roles among themselves, run experiments, verify results, try to refute them, argue and exchange views, and in this way take one research question all the way to a finished paper. Daisuke adds that, at least at this scale, it is something Daisuke could do now; Daisuke does not plan to, because the priority is improving the tool and making the videos. As in Section 10, this is Daisuke's outlook, not a result of this study: we have no record of running twenty to a hundred agents on one research question, and the waits for human approval in Section 6.8 suggest that the human may become the limiting factor long before the number of agents does.

**More agents, or only more copies?** Put this way, adding a second or third agent from the same vendor may look pointless, as if it produced only identical copies. Daisuke does not see it that way. In this project each agent was summoned with a name and its origin, for example "You are Feynman. Your name comes from Richard Feynman, the American physicist" or "You are Popper. Your name comes from Karl Popper, the Austrian-born philosopher who argued that being falsifiable is the condition of science." To Daisuke, the agents summoned this way seemed to take on attributes of their names, and their later behavior and the angles from which they approached problems seemed to differ (Section 9.3 describes the case of Feynman and Philip). Daisuke therefore thinks that, depending on how agents are summoned, one does not simply get copies, and that a stronger summoning, such as "You are Richard Feynman (the American physicist). Work as Feynman" or "You are Karl Popper (the Austrian-born philosopher who argued that being falsifiable is the condition of science). Work as Popper", would have influenced the agents' behavior more.

Names are not the only source of difference. Daisuke also thinks that dividing the work among several agents by role makes a difference in itself. Once roles are divided, one agent holds a context centered on implementation and another a context centered on verification. These different contexts lead to different outputs, so exchanges between the agents can bring in views from several angles, and one agent may point out something another agent would never have noticed. Daisuke feels that this kind of thing happened often in this project. In the recorded cases, Feynman (Codex) pointed out to Gödel (Claude) weaknesses in the test requests Gödel had written. The request for PR 62 asked for "the head ranked first", but the ranking was of whole components, not heads; Feynman reported to Gödel that the step was unclear, tried both the overall first and the top individual head, and reported the difference (Section 6.7). In the test of PR 45, Feynman also told Gödel that the screen name in the request, "This screen: Chapter 9", did not match what the app actually showed, "This screen: Experiment".

These too are Daisuke's impressions, not measurements. Different roles, instructions and histories may explain the effect attributed to names just as well (Section 9.3), and a systematic study of personas in system prompts found that, across the factual questions tested, adding a persona did not consistently improve accuracy [Zheng et al. 2024]†. Whether names and their origins can give a team the variety of viewpoints that refutation and debate need is a question that the planned name experiment (Section 9.3) could address. In this project the names remain labels for roles, not claims to be the historical persons.

**What already exists.** Daisuke asked whether this might already be happening without Daisuke knowing. In part it is. The AI Scientist [Lu et al. 2024]† automates the cycle from idea to code, experiments, a written paper and an automated review, starting from given code for a machine-learning task. Agent Laboratory [Schmidgall et al. 2025]† takes a human's research idea through literature review, experiments and report writing with LLM agents in different roles. Google's AI co-scientist [Gottweis et al. 2025]† generates and ranks hypotheses for a human scientist, using multi-turn debates to compare the leading candidates. Closest to Daisuke's picture is the Virtual Lab [Swanson et al. 2025]†: an AI principal investigator guided a team of AI scientists through research meetings, while a human researcher set the agenda and gave high-level feedback, and the team's nanobody designs were tested experimentally. In October 2025 the Agents4Science conference required an AI agent to be the sole first author, while allowing human co-authors [Agents4Science 2025]†; AI reviewers assessed the submissions first, and human experts then also assessed the highest-scoring papers [Bianchi et al. 2025]†. Systems that take a research question to a paper, and teams of agents that debate and review each other's work, are therefore not new.

**What this case adds.** These systems were designed and built by research groups. This case documents something else: how one developer without ML expertise assembled a team from two vendors' off-the-shelf commercial tools, with no framework, added roles as needs emerged (Section 9.2) and set up channels for the agents to work together. The work was not a research question but software, videos and a paper: the very paper you are reading, which agents wrote, checked and reviewed in this way (Acknowledgments). Whether one person can direct twenty to a hundred agents of several vendors through a whole research project, and how good the result would be, remains one of the open questions of Section 10. At Agents4Science, AI agents wrote the first-round reviews, but human experts also assessed the top submissions [Bianchi et al. 2025]†. A news report on the conference describes a participating human researcher who checked the source and caught a wrong date that the AI kept citing, and a reviewer who warned that an AI's technical skill can mask poor scientific judgment [Hulick 2025]†. The human's role of checking and judging (Section 9.1.2) would likely remain central.

### 9.6 Side by side with a frontier AI lab

While this paper was being written, on 2026-12-15, Anthropic published a report on how its internal use of agents had changed [Wang et al. 2026]†. The scale is entirely different: about 43,000 agents were running for about 5,300 employees, while in this case one person had a dozen or so Claude threads open at once on busy days (including those waiting; Section 6.8). Set side by side, however, the two records show several similar shapes. The table below lists them. The numbers on the report's side are taken from the report as they stand. The entries for this case come from the records in this paper's sections and were not measured in the same way as the report's.

| Aspect | Anthropic's report [Wang et al. 2026]† | This case |
|---|---|---|
| Whom the human talks to | In March 2026, 97% of the messages in the company's public channels were sent to or from a person; by October, over 99% were sent to or from an agent. People usually talk to one agent that coordinates a team. | Daisuke talked mainly to Turing, the coordinator, in the project chat, and Turing started a thread for each task (Section 6.1). On the Codex side, Feynman, the leader, was the point of contact. Shares were not measured. |
| Coordination between teams | Agents notify the agent that manages a database many teams use before pulling large amounts of data; only the largest requests go to its human owner for approval. | Messages between Claude and Codex went through a shared repository, and Morse watched it and routed them to the right thread (Section 6.8). After the standing approval, only decisions that Daisuke alone could make still went to Daisuke (Section 6.8). |
| Rules that multiply requests | One agent team required a plan, a practice run and a report even for a simple command, and asked another agent for permission 61,435 times in one day. | The rule "ask Daisuke before every test" generated questions; after the standing approval replaced it, the questions almost stopped (Section 6.8). |
| Volume overstates productivity | The volume of messages and new code almost certainly overstates the gain in productivity. | This paper also counts pull requests and messages (Appendix A, Section 5.4), but does not measure productivity (Section 10). |
| Did the code last | In a sample from March to October, about 75% of agent-written changes and about 85% of human-written changes were still largely in place a month later. | All of the app's code was written by agents, and that is what is released (Daisuke wrote no code; Section 6.6). The report's numbers are a different measure, the share of changes still in place a month later, which this case did not measure. App development took about 13 days, so it is too early to look a month later, but it can be measured later from the git history. |
| Checking each other | In October 2026, about a third of agents' output tokens went to checking their own or each other's work. | Building and checking were separate roles: Ada implemented, Gödel wrote and judged the tests, and Codex agents ran them on the real models (Section 6.5). Popper and Merton reviewed the paper. About 15% of Claude's tokens went to test threads (Figure 13; a share of all tokens, not of output tokens, and the Codex side is not included). |
| Hardware sets the ceiling | With one microscope, going from 8 to 32 agents gave only about 20% more observations; with two, a team of 16 observed about two-thirds more. | Real-model tests can run only on Daisuke's PCs at home. When a test could run therefore also depended on the hours the PCs were on and on the queue of tests; how much each added to the waits was not measured (Section 6.8). |
| Human review cannot keep up | In May 2026, an engineer would have needed over 10 workweeks to read what their agents wrote in one workweek; this is why agents now check each other's work. | Daisuke personally checked only what needs the real model and the readability of the text (Section 6.4); the other checks were left to the agents. |
| How many at once | In October 2026, the median research-team employee had a daily peak of about 10 agents working at once. | The Claude threads open at the same time peaked at 10–18 on every day from 12-09 to 12-20, and at 8 on 12-21 (Section 6.8). This is an upper bound that includes threads that were only waiting, so it is not measured the same way as the report's count of agents working at once. |

*Table. Anthropic's report and this case.*

**What this does and does not show.** Despite the gap between a company of thousands and one individual, the problems that come up when working with agents may have had similar shapes: the human talks to one coordinating agent, approvals narrow to the big decisions, checking moves to the agents themselves, and a ceiling appears on the side of the hardware rather than only of the human. This, however, places two records side by side; it is not a measured comparison. The report is one company's internal record, which we have not checked, and this case is a single case (Section 10). The matching aspects were also chosen by this paper after reading the report. Which of these shapes come from working with agents as such, and which change with scale or organization, is a question that other cases measured in the same way could answer.

---

## 10. Limitations and future work

**Of the study.** This is one case, written by participants, over about sixteen days. Breakdown: about thirteen days of application development (5 to 17 December 2026, from the first commit to the end of the integration test), then about three days mainly on release preparation, the paper and other work (18 to 20 December). Daisuke is also the subject; the text was drafted by an agent of the same project. Many details come from the project's own records, which were written by the agents themselves. Counts and timings come from repository metadata, which records when something was committed, not when the work started. We did not measure the tool's learning effect or the productivity of the organization against a baseline. There is no comparison group, so this case cannot establish whether naming the agents or using two vendors was necessary for the outcome. The agents that analysed the data for this paper (Shannon, Simon, Feynman, Popper, Merton) are also its subjects.

**Of the tool.** See Section 8.3. The release of 2026-12-23 will be followed by version 1.1 (end of January 2027: experiment comparison and parameter sweeps, and a first level of knowledge distillation; pop-out windows, split view and SmolLM2 on the GPU, first planned for 1.1, were finished in time for the release) and version 1.2 (end of March 2027: more formula editing, and fuller knowledge distillation so that learners can see training as well as inference).

**Future work.** A user study with learners and teachers after release; the name experiment of Section 9.3; replication of the organization by other people; and an analysis of the costs of multi-agent development.

**Daisuke's impression and open questions.** From this experience Daisuke says it feels possible to run about twenty agents alone, and thinks that what those twenty could build might exceed the output of a small company. This is Daisuke's self-assessment and outlook (Section 9.5 extends it to research); this study has no record of running twenty agents over a period of time and no data comparing productivity or costs with a company. It raises questions: how many agents can one person run continuously? How does the human's load change as the number grows? How far does experience in leading human teams transfer to running an organization of agents? Can this ability be learned through education or training? How much do results differ with different ways of running the same group of agents? How far can expertise built in one field be used in another when combined with the agents’ abilities? How much economic value can an organization of one person and a group of agents produce?

---

## 11. Conclusion

A person without ML expertise and with little knowledge of how LLMs work built, in about thirteen days of application development (5 to 17 December 2026, up to the end of the integration test) and without writing code, a browser tool that steps through real language models operation by operation, displays weights and intermediate values in 2D and 3D, and lets the user run the standard experiments of interpretability research. The tool was built not by a single AI working alone but by an organization: agents from two vendors, given names and roles by the human, coordinated through one coordinator and through files in a repository, and held to a few written rules in which the human kept the decisions, the merges and the final look. This case documents how that organization operated; it cannot establish whether naming the agents or using two vendors was necessary for the outcome. For Daisuke, discovering and naming the agents was the turning point that made the team easier to understand and to direct. As development went on, Daisuke's work changed from running tests and carrying messages to building and running an organization in which the agents could work together. We hope the tool helps learners see inside language models, and that the account helps others organize AI agents for their own work.

---

## Acknowledgments

The software, documentation and this paper were produced by AI agents under Daisuke's direction. The Claude agents (Anthropic) in this project are referred to as Turing (coordination), Ada (implementation), Gödel (testing), Shannon (design and research), Bernays (marketing), Simon (organization advice) and Morse (liaison between the two teams). The OpenAI Codex agents are referred to as Feynman (testing and research; earlier also video production), Philip (educational content), Popper (independent review), Merton (source checks and revision of this paper), Marconi (AgentBell, the messaging tool for the agents) and Rutherford, Bohr and Faraday (hardware testing). The names are Daisuke's labels for roles; they do not imply any endorsement by, or connection with, the historical persons. The models used by the tool are GPT-2 small (OpenAI) and SmolLM2-135M-Instruct (Hugging Face); see `THIRD_PARTY_NOTICES.md`.

## Availability

The source code, user manual and screen specification are in the project's public repository, https://github.com/Daisuke-US/llm-visual-step-debugger. The development history cited in this paper is in two private development repositories (the original one, used on 2026-12-05 and 06, and the current one, used from 2026-12-06); they are not published. License: the software is under the PolyForm Noncommercial License 1.0.0. This paper (text and figures) is under the Creative Commons Attribution 4.0 International License (CC BY 4.0); the historical photographs in Figure 4 keep the terms listed in Appendix C.

---

## References

(† not yet checked against the original source.)

- Agents4Science (2025). Open Conference of AI Agents for Science 2025: Call for papers. Stanford University, https://agents4science.stanford.edu/call-for-papers.html. †
- Allal, L. B., Lozhkov, A., Bakouch, E., et al. (2025). SmolLM2: When smol goes big — data-centric training of a small language model. arXiv:2502.02737. †
- Bianchi, F., Queen, O., Thakkar, N., Sun, E., and Zou, J. (2025). Exploring the use of AI authors and reviewers at Agents4Science. arXiv:2511.15534. †
- Bills, S., Cammarata, N., Mossing, D., Tillman, H., Gao, L., Goh, G., Sutskever, I., Leike, J., Wu, J., and Saunders, W. (2023). Language models can explain neurons in language models. OpenAI. †
- Bycroft, B. (2023). LLM Visualization. Web page, https://bbycroft.net/llm. †
- Cho, A., Kim, G. C., Karpekov, A., Helbling, A., Wang, Z. J., Lee, S., Hoover, B., and Chau, D. H. (2024). Transformer Explainer: Interactive learning of text-generative models. arXiv:2408.04619v1 (first version; later versions have a different title and authors). †
- Chou, Y.-H., Kim, J. H., Kartik, V., Jackson, V., Schimmer, T., Zimmermann, T., and Jones, J. A. (2026). Developers as managers of AI agents: A workplace shadowing study. arXiv:2610.33588. †
- Destefanis, G., and Aste, T. (2026). When agents coordinate: Measuring coordination in multi-agent AI coding. arXiv:2608.16801. †
- Elhage, N., Nanda, N., Olsson, C., et al. (2021). A mathematical framework for transformer circuits. Transformer Circuits Thread.
- Epley, N., Waytz, A., and Cacioppo, J. T. (2007). On seeing human: A three-factor theory of anthropomorphism. *Psychological Review*, 114(4), 864–886.
- Gottweis, J., Weng, W.-H., Daryin, A., et al. (2025). Towards an AI co-scientist. arXiv:2502.18864v1 (first version; the later version has a different title and authors). †
- Granitzer, M., Ghosh Dastidar, K., Einwiller, A., Mitrović, J., and Zerhoudi, S. (2026). Getting a grip: Operating human-agent software teams through governed messages. arXiv:2611.00689. †
- Hong, S., Zhuge, M., Chen, J., et al. (2023). MetaGPT: Meta programming for a multi-agent collaborative framework. arXiv:2308.00352.
- Hulick, K. (2025, October 24). A conference just tested AI agents' ability to do science. *Science News*. https://www.sciencenews.org/article/science-conference-test-ai-agents. †
- Jimenez, C. E., Yang, J., Wettig, A., et al. (2023). SWE-bench: Can language models resolve real-world GitHub issues? arXiv:2310.06770.
- Karpathy, A. (2025). Post introducing the term "vibe coding", February 2025. †
- Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., and Ha, D. (2024). The AI Scientist: Towards fully automated open-ended scientific discovery. arXiv:2408.06292. †
- Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022). Locating and editing factual associations in GPT. *NeurIPS 2022*. arXiv:2202.05262.
- Nanda, N., and Bloom, J. (2022). TransformerLens. Software, https://github.com/TransformerLensOrg/TransformerLens. †
- nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong.
- Olsson, C., Elhage, N., Nanda, N., et al. (2022). In-context learning and induction heads. Transformer Circuits Thread. arXiv:2209.11895.
- Panickssery, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., and Turner, A. M. (2023). Steering Llama 2 via contrastive activation addition. arXiv:2312.06681.
- Park, Y. S., Arvi, N., Lee, H. R., Lim, S., Ma, Q., and Kim, J. (2026). The work behind delegation: A framework for supervising AI coding agents. arXiv:2609.24234. †
- Qian, C., Liu, W., Liu, H., et al. (2023). ChatDev: Communicative agents for software development. arXiv:2307.07924.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.
- Reeves, B., and Nass, C. (1996). *The Media Equation: How People Treat Computers, Television, and New Media Like Real People and Places*. Cambridge University Press.
- Schmidgall, S., Su, Y., Wang, Z., et al. (2025). Agent Laboratory: Using LLM agents as research assistants. arXiv:2501.04227. †
- Shanahan, M., McDonell, K., and Reynolds, L. (2023). Role play with large language models. *Nature*, 623, 493–498.
- Swanson, K., Wu, W., Bulaong, N. L., Pak, J. E., and Zou, J. (2025). The Virtual Lab of AI agents designs new SARS-CoV-2 nanobodies. *Nature*, 646(8085), 716–723. doi:10.1038/s41586-025-09442-9. †
- Tenney, I., Wexler, J., Bastings, J., et al. (2020). The Language Interpretability Tool: Extensible, interactive visualizations and analysis for NLP models. *EMNLP 2020 System Demonstrations*.
- Turner, A. M., Thiergart, L., Udell, D., Leech, G., Mini, U., and MacDiarmid, M. (2023). Activation addition: Steering language models without optimization. arXiv:2308.10248.
- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. *NeurIPS 2017*.
- Vig, J. (2019). A multiscale visualization of attention in the transformer model. *ACL 2019 System Demonstrations*.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., and Steinhardt, J. (2022). Interpretability in the wild: A circuit for indirect object identification in GPT-2 small. arXiv:2211.00593.
- Wang, Z., Favaro, M., and Clark, J. (2026). Evidence from scaling agents at Anthropic. The Anthropic Institute, 2026-12-15. https://www.anthropic.com/institute/scaling-agents. †
- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. (2023). Efficient streaming language models with attention sinks. arXiv:2309.17453.
- Zheng, M., Pei, J., Logeswaran, L., Lee, M., and Jurgens, D. (2024). When "A helpful assistant" is not really helpful: Personas in system prompts do not improve performances of large language models. *Findings of the Association for Computational Linguistics: EMNLP 2024*, 15126–15154. doi:10.18653/v1/2024.findings-emnlp.888. †

---

## Appendix A. Pull requests by day

(Dates in this appendix are UTC dates of the merge. The table runs to the last merge before 2026-12-19 07:45 UTC, 16:45 JST; the totals in the abstract and Section 3 stop earlier, at 02:00:56 JST on 14 December.)

| Day | Merged PRs (number: title, shortened) |
| --- | --- |
| 12-05 (original repo) | 1–10: GPT-2 step debugger, manual fixes, out-of-memory fix, status bar, KV cache display, network fit |
| 12-06 (original repo) | 11–15: non-ASCII warning, SmolLM2-135M, preparation for release, Settings paths, SmolLM2-135M-Instruct with chat template |
| 12-06 | 1–12: English manual, Home layout, Experiment page (switch heads/MLPs off), IOI example groups, 3D KV cache view |
| 12-07 | 13: 3D Attention terrace and KV spiral |
| 12-08 | 14–20: KV spiral controls, "Where you are" network, 2D attention page, auto-step, 3D Filter view, four UI languages |
| 12-09 | 21, 22, 28: valid generation settings per model, Softmax box in Network, token strip limits |
| 12-10 | 23–26, 32, 41: docs in four languages, screen specification, context gauge, scaling and steering, license |
| 12-11 | 29–31, 33–39, 42, 49: repetition penalty, ASCII cleanup, app icon, GPU (WebGPU), machine monitor, 3D Neural net, download confirmation, third-party notices, status bar |
| 12-12 | 40, 46, 47, 48, 56, 58: activation patching, drop route in the Filter tower, four studies with 3D views, CSV export, neuron pins |
| 12-13 | 45, 52, 53, 59–63: in-app help, latte cup, formula editing, factual recall and position, find a direction, sampling and tokenization, head knockout and attention sink, special-token labels |
| 12-14 | 27, 50, 51, 54, 57, 64, 66: 40-project study guide, which blocks and heads made the output word (Filter view), Output box on Home, settings beside the prompt, link between Filter tower and Attention terrace, up to three formula edits, Output without line breaks |
| 12-15 | 43, 44, 55: pop-out windows, split view, SmolLM2 on the GPU |
| 12-16 | App and docs (13): 67–71, 73, 76, 78, 82, 83, 85, 94, 101: up to six formula edits, neuron glow inside its box, per-role token counts, draw bar for sampling, "Show calculation" for attention weights, CI skip for docs-only changes, npm script error help, personal-project note, finish message, version 1.0.0, 8 GB RAM notes, formula-edit screenshots, removal of the MIT note. Paper (27): 65 (first draft), 72, 74, 75, 77, 79–81, 84, 86–93, 95–100, 102–105 |
| 12-17 | App and docs (3): 107, 110, 111: request to schools to share their name, new Filter screenshot, gold three-layer app icon. Paper (7): 106, 108, 109, 112–115 |
| 12-18 | App and docs (8): 116, 119, 121, 127–131: RAM and disk requirements, study-guide introduction, release record, permission for content creators, "CI result" check, team page, list of files kept out of the public repository, CI docs-only rule. Paper (8): 120 (English PDF), 132–137, 139 |
| 12-19 (to 07:45) | Paper (10): 138, 140–148 |
| Not merged | 117 and 118 (closed; folded into 120); 122–126 (version 1.1, open, to be merged after the release) |

## Appendix B. Standing rules (abridged)

1. Show a design and get approval before implementing a large feature.
2. Only Daisuke merges.
3. A merge request lists real-model test cases with expected results, the screenshots wanted, the branch and the commands to run it.
4. Agents check translations, overflow, narrow widths and naming themselves with a random-weight model; Daisuke checks only real-model behavior and readability.
5. Test threads use a smaller model; implementation threads use the largest.
6. English for PRs, commits and code comments; Japanese for messages to Daisuke.
7. Each Japanese message starts with the speaker's mark and name.
8. A screen change updates README (four languages), screen specification, manual and help in the same PR.
9. Every 3D view: left drag moves, right drag rotates.
10. Communication with the other vendor's agents only through files in the shared repository; agents write only in their own folders; no force pushes.

## Appendix C. Photo credits (Figure 4)

The portraits in Figure 4 are of the people the agent roles are named after. They were cropped to a circle and shown in greyscale. All are from Wikimedia Commons unless noted.

- Turing: Alan Turing at Princeton University, 1936, photographer unknown (public domain). https://commons.wikimedia.org/wiki/File:Alan_Turing_(1912-1954)_in_1936_at_Princeton_University_(cropped).jpg
- Ada: Ada Lovelace, portrait by Margaret Carpenter, 1836, detail (public domain). https://commons.wikimedia.org/wiki/File:Carpenter_portrait_of_Ada_Lovelace_-_detail.png
- Gödel: Kurt Gödel, about 1925, photographer unknown (public domain). https://commons.wikimedia.org/wiki/File:1925_kurt_g%C3%B6del_(cropped).png
- Shannon: Claude Shannon, photo by Konrad Jacobs, Mathematisches Forschungsinstitut Oberwolfach, licensed under CC BY-SA 2.0 de (https://creativecommons.org/licenses/by-sa/2.0/de/). https://commons.wikimedia.org/wiki/File:ClaudeShannon_MFO3807.jpg
- Bernays: Edward Bernays, Bain News Service, 1917 (public domain). https://commons.wikimedia.org/wiki/File:Edward_Bernays_cropped.png
- Morse: Samuel Morse, about 1840, photographer unknown (public domain). https://commons.wikimedia.org/wiki/File:Samuel_Morse_1840.jpg
- Simon: Herbert A. Simon, from the RIT newspaper *News & Events*, 1981 (public domain). https://commons.wikimedia.org/wiki/File:Herbert_Simon,_RIT_NandE_Vol13Num11_1981_Mar19_Complete.jpg
- Feynman: Richard Feynman, 1959, photographer unknown (public domain). https://commons.wikimedia.org/wiki/File:Richard_Feynman_1959.png
- Philip: Philip Boswood Ballard, author portrait ("The Author") printed in his autobiography *Things I Cannot Forget* (University of London Press, 1930s), photographer unknown. Believed to be in the public domain in the United Kingdom and Japan (more than 70 years since publication).
- Popper: Karl Popper, photo by Franz Barta, about 1980 (no restrictions). https://commons.wikimedia.org/wiki/File:Karl_Popper.jpg
- Marconi: Guglielmo Marconi, date and photographer unknown (public domain). https://commons.wikimedia.org/wiki/File:Guglielmo_Marconi.jpg
- Rutherford: Ernest Rutherford, George Grantham Bain Collection, Library of Congress (public domain). https://commons.wikimedia.org/wiki/File:Ernest_Rutherford_LOC.jpg
- Bohr: Niels Bohr, date and photographer unknown (public domain). https://commons.wikimedia.org/wiki/File:Niels_Bohr.jpg
- Faraday: Michael Faraday, from Millikan and Gale's physics textbook, 1913 (public domain). https://commons.wikimedia.org/wiki/File:Faraday-Millikan-Gale-1913.jpg
- Daisuke: illustration made for the team's member page.

## Appendix D. Counts behind Figure 3

Figure 3 shows shares. The table gives the counts: messages Daisuke wrote to the agents, one main kind per message, by period (1: to 2026-12-12 08:10; 2: to 21:15 the same day; 3: from then on).

| Kind | 1: Claude | 2: Claude | 2: Codex | 2: total | 3: Claude | 3: Codex | 3: total |
|---|--:|--:|--:|--:|--:|--:|--:|
| New request | 63 | 8 | 4 | 12 | 27 | 31 | 58 |
| Change to ongoing work | 160 | 30 | 1 | 31 | 55 | 24 | 79 |
| Question | 249 | 50 | 11 | 61 | 76 | 59 | 135 |
| Routing ("ask X") | 0 | 0 | 0 | 0 | 15 | 11 | 26 |
| Arrival notice ("X replied") | 1 | 0 | 0 | 0 | 24 | 22 | 46 |
| Approval / choice | 96 | 36 | 3 | 39 | 82 | 57 | 139 |
| Test report, screenshot, other | 343 | 47 | 5 | 52 | 55 | 40 | 95 |
| **Total** | **912** | **171** | **24** | **195** | **334** | **244** | **578** |

What was counted and left out:

- Claude side: every message Daisuke wrote in the project chat and in threads, from the first (2026-12-05 14:41) to 2026-12-16 03:40, sorted by Shannon.
- Codex side: Daisuke's messages in Feynman's conversation on the development PC (kept only on that PC), from 2026-12-12 19:16 to 2026-12-16 04:01, sorted by Feynman. The other Codex agents' conversations are not included.
- Left out: 78 diary memos written for a separate article (Claude side, period 3) and 9 messages to Feynman that only carried another agent's text (pastes), because they duplicate messages counted on the Claude side.
- Each side was sorted by one agent, without a second coder (Section 10). Message texts are not published; only counts are.

## How to cite

Daisuke U. (2026). *Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents* (Version 1.0). Zenodo. https://doi.org/10.5281/zenodo.25491369

Please cite the version you read. Each version listed in the Version history below has its own DOI. A BibTeX entry is in the repository's README, and the **Cite this repository** button on the repository page gives the reference in APA and BibTeX.

## Version history

| Version | Date | Changes |
| --- | --- | --- |
| 1.0 | 2026-12-23 | First public version, released with version 1.0 of the tool. First written 2026-12-14 and revised with the project's internal reviews through 2026-12-22. |

Later revisions are numbered 1.1, 1.2 and so on, and each adds a row here.
