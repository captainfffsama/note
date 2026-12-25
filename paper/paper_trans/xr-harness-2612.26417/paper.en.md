---
title: "XR-Harness: Unified Embodiment Primitives for Physical Foundation Models"
authors: "X Square Robot Team"
arxiv: https://arxiv.org/abs/2612.26417
version: v2
code: https://github.com/X-Square-Robot/xr-harness
project: https://x2robot.com/pages/xr-harness
tags:
  - AI
  - paper-translation
  - robotics
  - embodied-ai
  - VLA
  - agent-harness
---

# XR-Harness: Unified Embodiment Primitives for Physical Foundation Models

*Knowing others is intelligence; knowing the self is enlightenment.*

**X Square Robot Team**

**Links:** [arXiv:2612.26417](https://arxiv.org/abs/2612.26417) · [Code](https://github.com/X-Square-Robot/xr-harness) · [Project Page](https://x2robot.com/pages/xr-harness) · [LaTeX Source](https://arxiv.org/src/2612.26417) · [PDF](https://arxiv.org/pdf/2612.26417)

## Abstract

General-purpose **physical intelligence** requires more than learning direct mappings from observations and states to actions. It requires organizing sustained, goal-directed interaction across multiple representations of a continuously evolving physical world, where models reason, act, verify outcomes, and revise plans while linking decisions, physical consequences, and corrections. By relating actions to observed effects over time, models can learn the underlying structure, dynamics, and causal relationships of the physical world, enabling increasingly complex and compositional problem solving. We present **XR-Harness**, a unified framework for physical-world interaction and agentic experience generation that unlocks existing foundation models today while laying a learning-ready foundation for next-generation physical foundation models. Its **Robot Agent Protocol (RAP)** makes embodiment a runtime-discoverable context rather than a hardcoded assumption, exposing unified embodiment primitives and physical contracts shared by deliberative VLMs and compatible visuomotor policies. Above RAP, an asynchronous execution runtime coordinates multi-rate reasoning, continuous control, grounded verification, and reversible human intervention, capturing live interactions as structured, provenance-tracked experience. On RoboDojo, XR-Harness achieves four-dimension average scores of **75.5** with **GPT-6-Astra** (69.3% success), **93.9** with **GPT-6.3-Astra** (92.2% success), and **45.9** with **DeepSeek-V4.1-Flash-1214** (37.7% success). Across heterogeneous simulators and real multi-arm hardware, the same upper-stack harness and RAP-compatible tools operate without code changes while substantially reducing discovery cost, token cost, and routine launch latency.

<a id="introduction"></a>

## 1 Introduction

Foundation models are advancing from isolated input–output prediction toward solving complex problems through sustained interaction. In software engineering, coding agents move beyond standalone code generation to navigate repositories, formulate hypotheses, execute programs, and refine solutions from test feedback ([1](#bib-swe-agent)). Standardized operating environments allow such interactive capabilities to be exercised and evaluated jointly ([2](#bib-osworld)), while historical records of software evolution, including past issues and code revisions, provide supervision for reinforcement learning ([3](#bib-swe-rl)). Drawing on this progression, we argue that realizing general-purpose **physical foundation models** requires an analogous shift. Vision-language-action (VLA) models establish an important starting point by mapping observations and instructions to robot actions ([4](#bib-rt2), [5](#bib-pi05), [6](#bib-openvla)). Real-robot evaluations of WALL-OSS-0.5 ([7](#bib-wall-oss-05)) and WALL-OSS-1.0 ([8](#bib-wall-oss-10)) show that pretrained policies can perform manipulation tasks without task-specific fine-tuning. Solving complex physical tasks extends this capability to sustained interaction across multiple representations and timescales, linking active information acquisition, spatial and physical reasoning, planning, and outcome verification with continuous control.

The central challenge is enabling models to combine these capabilities iteratively as a task unfolds, rather than treating perception, reasoning, and action as isolated mappings. In [Figure 1](#figure-1), the information needed to solve the task is absent from the initial context: a model must act on the environment to uncover an occluded drawing, infer the goal from what its action reveals, execute the manipulation, and verify whether the world has reached the intended state. Learning from how decisions, actions, observed consequences, and revisions evolve together offers a path toward more generalizable representations of physical structure, dynamics, and causal relationships. Unlike interaction in standardized digital environments, however, physical interaction has yet to converge on a unified substrate that links online capability composition with the relationships among reasoning, action, and feedback needed for learning. **How can we organize physical interaction to support compositional problem solving while preserving the experience required to learn from it?** Addressing this question raises three core challenges.

<a id="figure-1"></a>

![Figure 1: Physical problem solving as a source of experience.](images/fig1.png)

**Figure 1. Physical problem solving as a source of experience.** The instruction names neither the object nor its destination. Once the robot lifts the toast, the drawing prompts the model to replace the remaining clearing steps with a plan to put the apple in the basket. XR-Harness preserves the link between this observation, the plan revision, the ensuing motion, and the visual confirmation of success. The dashed arrow indicates a potential use of such traces in training future models.

**Unifying embodiment primitives.** Just as uniform file and shell primitives enabled the shift from code generation to coding agents, physical foundation models need a shared basis for complex, long-horizon interaction and learning. Physical bodies vary widely in morphology, sensing, and control semantics. While programmatic interfaces ([9](#bib-cap)) expose predefined capabilities and cross-embodiment learning ([10](#bib-oxe)) facilitates transfer across platforms, a complementary challenge is enabling models to understand their own embodiment at runtime. A unified framework must therefore provide embodiment primitives that make live capabilities, observation semantics, and physical constraints discoverable in context, allowing models to reason not only about the external world but also about how they can interact with it.

**Cross-timescale interaction.** Physical environments evolve continuously, independent of model inference, while complex tasks require deliberative reasoning, spatial grounding, executable programs, continuous control, and outcome verification to coexist across distinct timescales. Synchronous turn-taking can stall physical interaction during deliberation, whereas loosely coordinated asynchronous updates can apply feedback-driven plan revisions ([11](#bib-inner-monologue)) to steps the robot has already completed. A unified framework must therefore support the composition of these diverse capabilities while maintaining execution continuity and context consistency.

**Learning from physical experience.** Existing training paradigms largely separate high-level multimodal knowledge from low-level action experience. Static multimodal corpora capture semantic and visual relationships, while robot trajectories primarily encode observations and actions ([12](#bib-droid)). Neither fully captures the interactive processes underlying complex physical problem solving. Intermediate reasoning, execution outcomes, failed attempts, plan revisions, and human corrections ([13](#bib-hg-dagger), [14](#bib-hil-serl), [15](#bib-recap)) constitute valuable learning signals, yet their relationships across representations and timescales are often left implicit. Capturing these signals within a unified experience representation is essential for advancing toward models that learn from physical interaction.

We present **XR-Harness**, a unified framework for physical-world interaction and agentic experience generation. It unlocks existing foundation models while establishing an interaction substrate for next-generation physical foundation models. Built around unified embodiment primitives, XR-Harness coordinates perception and action across diverse bodies and captures live interactions as structured, provenance-tracked experience. Our main contributions are threefold:

- **Unified embodiment primitives.** We introduce the Robot Agent Protocol (RAP), which exposes an embodiment's live capabilities, observation semantics, and physical constraints through discoverable, machine-interpretable contracts. Supporting dynamic tool discovery for existing vision-language models (VLMs) and compatibility checking for VLA policies under one protocol, RAP establishes a model-agnostic embodiment interface toward future physical foundation models ([Section 2](#rap)).
- **Compositional physical-world interaction.** XR-Harness enables foundation models to compose deliberative planning, continuous control, scene monitoring, and grounded outcome verification asynchronously across distinct timescales. By validating plan revisions against the live execution state and control authority, it rejects stale updates without interrupting ongoing execution and supports reversible human takeover within the same run ([Section 3](#architecture)).
- **Unified agentic experience.** We establish a shared experience representation that links observations, executed actions, intermediate reasoning, verification outcomes, plan revisions, and human corrections under a common execution context. By preserving timing and provenance across timescales, these traces lay the groundwork for post-training and reinforcement learning from physical interaction ([Section 3.4](#arch-experience)).

On RoboDojo ([16](#bib-robodojo), [17](#bib-unexpected-policy)), XR-Harness achieves four-dimension average scores with GPT-6-Astra at 75.5 (69.3% success), GPT-6.3-Astra at 93.9 (92.2% success), DeepSeek-V4.1-Flash-1017 at 29.8 (22.0% success), and DeepSeek-V4.1-Flash-1214 at 45.9 (37.7% success) ([Table 4](#table-4)). The same upper-stack harness operates unchanged across heterogeneous bimanual simulators and real desktop leader-follower hardware. These findings motivate a broader perspective on physical intelligence, in which foundation models and their interaction substrates co-evolve. The same embodiment primitives that unlock the physical capabilities of existing foundation models can also structure the experience from which future physical foundation models learn.

<a id="rap"></a>

## 2 RAP: Unified Embodiment Primitives

Closing the self-knowledge gap introduced in [Section 1](#introduction) starts with the first bottleneck: giving models a unified interface to heterogeneous, dynamically changing hardware. Because robot morphologies, tool attachments, coordinate calibrations, and live actuator health form an open set that changes independently of model training, embodiment structure cannot be hardcoded into per-robot adapters ([9](#bib-cap), [18](#bib-uni)) or compressed into fixed action tensors ([10](#bib-oxe)). We therefore introduce the **Robot Agent Protocol (RAP)** to factor embodiment structure out of scripts and model weights into an *explicit runtime channel for embodiment awareness* ([Figure 2](#figure-2)). Just as a human body schema tracks limb geometry and incorporates external tools ([19](#bib-body)), RAP lets both deliberative VLMs and visuomotor policies discover live capabilities, verify observation provenance, and negotiate valid actuation before motion begins.

<a id="figure-2"></a>

![Figure 2(a): From policy pose to robot motion](images/fig2a.png)

*(a) From policy pose to robot motion*

![Figure 2(b): Live capability adaptation and provenance](images/fig2b.png)

*(b) Live capability adaptation and provenance*

**Figure 2.** RAP adapts commands, tracks dynamic capability changes, and decouples embodiment streams.

<a id="rap-abstraction"></a>

### 2.1 Embodiment State via Three Primitives

RAP strictly separates embodiment state into three orthogonal streams: *declarations* of hardware topology and capabilities, *observations* of measured physical state, and *execution events* tracking active operations ([Figure 3(a)](#figure-3)). For a connected robot $r$ at decision time $t$, the protocol exposes the unified runtime embodiment representation

$$
\mathcal{B}_{t}^{r} = ( \mathcal{D}_{t}^{r} , \mathcal{O}_{\le t}^{r} , \mathcal{E}_{\le t}^{r} ) , \quad \mathcal{D}_{t}^{r} = ( \mathcal{G} , \mathcal{C} , \mathcal{F} , \mathcal{A}_{t} ) , \tag{1}
$$

where $\mathcal{G}$, $\mathcal{C}$, $\mathcal{F}$, and $\mathcal{A}_{t}$ denote robot $r$'s device tree, capability set, declared coordinate frames and transforms, and live capability availability, respectively. The subscript $\le t$ reflects physical reality: observations and execution events arrive asynchronously at their own capture timestamps rather than as an instantaneous global snapshot.

Within $\mathcal{D}_{t}^{r}$, RAP decouples physical device identity from executable capability identity: each device declares a unique instance identifier, hardware type, and parent link in $\mathcal{G}$, while each capability in $\mathcal{C}$ is addressed by a composite *(device instance, capability)* pair. Every capability entry binds typed input/output schemas to physical semantics—units, reference frames, limits, and completion rules—alongside a public *contract reference* naming the abstract operation and a server-computed *binding digest* pinning its concrete hardware binding, enabling fail-fast checks whenever underlying hardware changes ([Section 2.3](#rap-validity)).

Across all sensors and actuators, interaction reduces to three unified gRPC primitives—**Describe**, **Read**, and **Write**—aligned directly with declarations, observations, and execution ([Table 1](#rap-contract-table)). Vendor SDKs and bus drivers stay encapsulated inside hardware providers, so foundation models and upper runtimes interact exclusively through these three primitives and their declared contracts.

<a id="rap-contract-table"></a>

**Table 1.** The three RAP protocol primitives and their role in embodiment awareness.

| Operation | Exposed information | Role in embodiment awareness |
| --- | --- | --- |
| **Describe** | Device tree $\mathcal{G}$, capability contracts $\mathcal{C}$, frames $\mathcal{F}$, availability $\mathcal{A}_{t}$ | Discover what the connected robot can sense and execute. |
| **Read** | Measured payloads, source timestamps, clock & frame IDs, operation status | Ground reasoning and policies in observations with explicit provenance. |
| **Write** | Structured commands or binary streams $\rightarrow$ lifecycle events $\mathcal{E}_{\le t}^{r}$ | Dispatch actions under pinned contracts and track execution lifecycle. |

<a id="rap-observation"></a>

### 2.2 Separating Measured Reality from Command Status

Foundation models acting in physical environments frequently conflate issued commands with world state, treating a successful API return as proof that an object moved as intended ([11](#bib-inner-monologue), [20](#bib-reflect), [21](#bib-doremi)). RAP prevents this embodiment hallucination at the protocol layer by keeping measured observations $\mathcal{O}_{\le t}^{r}$ strictly separate from commanded actions and tagging every sample with explicit provenance: target capability, payload, source capture timestamp $\tau_{i}$, clock identifier, timestamp provenance, and spatial frame. Multi-target reads are merged only within a shared snapshot provider, ensuring independent hardware streams are never fabricated into a pseudo-synchronized observation. When a task or policy requires tight multi-sensor alignment, callers may optionally enforce freshness, clock-ahead, and inter-sensor skew policy bounds over targets $i \in \{1, \ldots, m\}$ at read time $t_{\mathrm{read}}$:

$$
-\Delta_{\mathrm{future}} \le t_{\mathrm{read}} - \tau_{i} \le \Delta_{\mathrm{age}} \, ( \forall i ) , \quad \max_{i} \tau_{i} - \min_{i} \tau_{i} \le \Delta_{\mathrm{skew}} . \tag{2}
$$

The protocol invariant is explicit provenance rather than a single hardcoded timeout. Latency-sensitive visuomotor loops can enforce strict [Equation (2)](#rap-observation) gates (e.g., $\Delta_{\mathrm{future}} = 50\text{ ms}$, $\Delta_{\mathrm{skew}} = 100\text{ ms}$) to reject stale or misaligned bundles, whereas deployments over high-jitter links can relax those thresholds while still preserving every raw capture timestamp for downstream reasoning.

Execution events $\mathcal{E}_{\le t}^{r}$ likewise form an independent lifecycle stream rather than a proxy for physical success. Each *Write* stream reports admission, per-batch progress, and terminal status (succeeded, failed, or cancelled), interpreted strictly under the target capability's declared completion rule: *dispatch-confirmed completion* verifies only that commands reached the controller, whereas *state-verified completion* checks measured joint or pose arrival. Because neither proves that an object was grasped securely or placed inside a receptacle, RAP keeps command admission, controller completion, and task-level physical outcome strictly separate. This three-way separation directly counters the "execution-as-effect" hallucination quantified in [Section 4.1](#eval-end-to-end), delegating semantic outcome verification to the harness in [Section 3](#architecture).

<a id="rap-validity"></a>

### 2.3 Live Hardware Adaptation and Exclusive Control

Physical embodiments evolve during operation rather than staying fixed at boot: tools or sensors may be hot-plugged or disconnected, an arm may fault, or calibration and controller bindings may update mid-run. RAP enables fail-safe adaptation to these changes without restarting the agent stack ([Figure 2(b)](#figure-2)). Each *Write* target can pin the expected contract reference and server-computed binding digest observed in $\mathcal{D}_{t}^{r}$; at dispatch, the admission gate verifies both pins and the payload schema against the live capability. If hardware has been swapped, recalibrated, or revoked since discovery, the admission gate rejects the stale command with a precondition-mismatch diagnostic before any motion occurs, directing the agent to refresh *Describe* and adapt immediately—rerouting to remaining capabilities or pausing safely without restarting.

Safe physical agency also requires tracking live controllability. RAP separates static capability presence in $\mathcal{C}$ from live availability in $\mathcal{A}_{t}$, since a declared actuator may be degraded, faulted, or claimed by another active operation. Within a single batch, the runtime rejects conflicting writers targeting the same physical resource; across operations, it enforces exclusive resource ownership until bounded teardown (graceful completion or controlled draining) finishes, giving upper layers explicit diagnostics to defer or reroute control.

<a id="rap-matching"></a>

### 2.4 Unified Projection for VLMs and VLAs

Above the protocol boundary, XR-Harness projects the unified embodiment representation $\mathcal{B}_{t}^{r}$ onto both deliberative multimodal models and continuous visuomotor policies with zero per-robot wrappers. For deliberative models, a unified RAP tool exposes discovery, observation, and actuation directly, while optional per-capability tools are synthesized from $\mathcal{C}$ complete with instance schemas, physical units, contract pins, and live availability—letting a reasoning model's action interface adapt dynamically to whatever robot is connected.

For continuous visuomotor (VLA) policies, XR-Harness replaces vendor-ID whitelists and silent array reshaping with verifiable declaration-level negotiation against $\mathcal{D}_{t}^{r}$ before granting control ([Figure 3(b)](#figure-3)). Negotiation verifies action dimensionality, arm topology, camera views, coordinate frames, gripper conventions, and required spatial references, yielding one of three explicit outcomes ([Table 2](#rap-matching-table)). Undeclared prerequisites are never guessed: a live arm pose cannot substitute for a missing reset reference, and a single-arm robot is never zero-padded to mimic a bimanual platform.

<a id="rap-matching-table"></a>

**Table 2.** Declaration-level capability matching between visuomotor policies and RAP embodiments.

| Outcome | Condition | Examples & runtime behavior |
| --- | --- | --- |
| **Direct** | Policy schemas, frames, units, and views match $\mathcal{D}_{t}^{r}$ | Dispatch directly without coordinate or unit conversion. |
| **Converted** | A declared finite adapter satisfies all preconditions | Quaternion $\leftrightarrow$ Euler conversion, calibrated gripper scaling, or observation-bound body/tool transforms. |
| **Unsupported** | Required views, frames, references, or DoFs are absent | Reject before motion admission with explicit diagnostic reasons (e.g., missing reset reference or undeclared physical units). |

<a id="figure-3"></a>

![Figure 3(a): One interface across embodiments](images/fig3a.png)

*(a) One interface across embodiments*

![Figure 3(b): From runtime state to model actions](images/fig3b.png)

*(b) From runtime state to model actions*

**Figure 3.** A common RAP interface supports discovery and capability matching across robots.

Every supported conversion is parameterized strictly by declared geometry and provenance-checked state in $\mathcal{O}_{\le t}^{r}$. When a policy predicts an end-effector pose in body frame $B$ for a robot accepting tool-center-point commands in frame $W$ (with ${}^{A}T_{B}$ denoting the rigid transform from frame $B$ to $A$), the dispatched command is

$$
{}^{W}T_{\mathrm{TCP}}^{\mathrm{cmd}} = {}^{W}T_{B} \, {}^{B}T_{\mathrm{EE}}^{\pi} \, {}^{\mathrm{EE}}T_{\mathrm{TCP}} , \tag{3}
$$

where ${}^{W}T_{B}$ and ${}^{\mathrm{EE}}T_{\mathrm{TCP}}$ are verified as valid rigid transforms against $\mathcal{F}$ and bound to observations from the same reset episode (rejecting cross-reset or cross-arm reference mismatches), while state inputs apply the inverse chain prior to policy inference. Linear gripper conventions map normalized policy outputs $g_{\pi} \in [0, g_{\pi,\mathrm{max}}]$ onto declared physical endpoints $[g_{r,\mathrm{closed}}, g_{r,\mathrm{open}}]$ via $g_{r} = g_{r,\mathrm{closed}} + (g_{\pi} / g_{\pi,\mathrm{max}})(g_{r,\mathrm{open}} - g_{r,\mathrm{closed}})$. By exposing $\mathcal{B}_{t}^{r}$ as a discoverable, verifiable contract across heterogeneous hardware, RAP establishes the unified embodiment primitives on which [Section 3](#architecture) builds cross-timescale orchestration, reversible intervention, and unified experience capture.

<a id="architecture"></a>

## 3 XR-Harness: Cross-Timescale Execution in Physical Time

RAP resolves the embodiment interface problem by giving foundation models an inspectable primitive contract for any robot body ([Section 2](#rap)). Yet acting reliably in the physical world introduces a second fundamental constraint largely absent from digital agent harnesses ([22](#bib-claude-code), [23](#bib-openai-codex), [24](#bib-antigravity), [25](#bib-deepseek-harness), [26](#bib-kimi-code)): *continuous, irreversible physical time*. In software environments, files and repositories wait quietly while a model deliberates across discrete turns. In physical environments, cameras stream continuously, contact-rich dynamics evolve over milliseconds, and the workspace shifts while a high-level model thinks—a gripper can reach its commanded width while the object slips onto the table. Bridging this system coordination bottleneck requires aligning heterogeneous model latencies with real robot frequencies rather than pausing or warping virtual clocks. XR-Harness organizes this coordination around a *delegated execution session*: a first-class execution scope that decouples cognitive roles by timescale, context bandwidth, and control authority while grounding every stream onto a single physical timeline ([Figure 4](#figure-4)).

<a id="figure-4"></a>

![Figure 4(a): Execution at multiple rates](images/fig4a.png)

*(a) Execution at multiple rates*

![Figure 4(b): Execution context on a shared timeline](images/fig4b.png)

*(b) Execution context on a shared timeline*

**Figure 4.** Multi-rate execution with context-checked intervention.

<a id="arch-delegation"></a>

### 3.1 Breaking the Monolithic Context Bandwidth Bottleneck via Multi-Rate Roles

In principle, one could route every camera frame, proprioceptive reading, and execution update into a single monolithic reasoning loop. In practice, this consolidation violates *resource rationality* and cannot scale ([Figure 5(a)](#figure-5)). Multi-view video streams (e.g., three cameras at 30 Hz)—even under aggressive downsampling—rapidly saturate bounded context windows, inflate inference latency, and bury salient state transitions beneath redundant visual tokens. Simultaneously, coupling 10–30+ Hz visuomotor control to multi-second autoregressive deliberation creates a severe frequency mismatch: waiting on global reasoning stalls physical motion, whereas polling a frontier model on a fixed clock drives quadratic growth in long-horizon *cognitive cost* (cumulative token consumption, which scales with both Brain wake-up frequency and growing per-wake-up context bandwidth).

Patching a monolithic loop by reducing turn count, issuing selective queries, or overlapping a single background tool call addresses only fragments of this bottleneck. Open-ended, long-horizon execution in continuous physical time cannot rely on one shared context that simultaneously tracks global task memory, parses continuous video, and reacts to millisecond-scale anomalies. Instead, a physical harness must decompose cognition into *concurrent, specialized roles* with isolated contexts and distinct cadences—continuously compressing raw sensory bandwidth and executing low-latency situational judgments independently of slow global deliberation.

Expanding the cross-timescale hierarchy of [Figure 1](#figure-1), XR-Harness partitions each delegated execution session into four logical roles with isolated contexts, distinct lifecycles, and complementary authority ([Figure 5(b)](#figure-5) and [Table 3](#arch-roles)). The **Brain** maintains long-horizon task intent, durable memory, and strategic planning: it can invoke a RAP primitive directly or delegate a subtask to the **Cerebellum**, where a capability-matched VLA policy or native controller executes continuous motion cycles while subtask-scoped **Watchers** and a continuous **Monitor** operate concurrently. Delegation returns an asynchronous *execution handle* immediately so global reasoning remains non-blocking. Crucially, these four roles define *model-agnostic architectural boundaries* of context, lifecycle, and cadence rather than rigid model tiers: Brain, Watcher, and Monitor may share one multimodal model or pair specialized models. Even as future physical foundation models internalize more of this orchestration into unified weights, separating long-horizon memory, fast situational triggers, and continuous visual compression remains an explicit systems boundary for reliable operation in continuous physical time—and allows today's VLM and VLA stacks to interoperate under one runtime.

<a id="figure-5"></a>

![Figure 5(a): Fixed-clock polling](images/fig5a.png)

*(a) Fixed-clock polling*

![Figure 5(b): Asynchronous roles in XR-Harness](images/fig5b.png)

*(b) Asynchronous roles in XR-Harness*

**Figure 5.** Asynchronous roles let planning updates and motion proceed in parallel.

<a id="arch-roles"></a>

**Table 3.** Logical roles, operating cadences, information-processing functions, and authority boundaries within a delegated execution session.

| Role | Cadence & lifecycle | Information & context | Decision or output authority |
| --- | --- | --- | --- |
| **Brain** | Slow · Long-lifecycle | Global task goal, durable long-term memory, compressed Monitor chronicles, and Watcher trigger events | Decompose tasks, spawn subtask Watchers, invoke RAP reads, revise active plans, and write authoritative long-term memory. |
| **Cerebellum** | High-rate · Session-scoped | Active step instruction, live observations, and matched RAP binding | Execute continuous VLA or native RAP control cycles and emit execution status. |
| **Watcher** | Fast/Mid · Subtask-scoped | Subtask criteria, live multi-view images, RAP telemetry, and Monitor history | Act as a fast decision trigger (code, VLM, or human): advance steps, open correction episodes, raise intervention triggers, or emit terminal verdicts. |
| **Monitor** | Continuous · Session-scoped | Rolling multi-view visual streams | Pure observer: compress continuous video into objective, task-agnostic factual text chronicles; holds zero control or stopping authority. |

<a id="arch-feedback"></a>

### 3.2 Decoupled Situational Awareness: Watcher, Monitor, and ECP

**Watcher: Generalized Fast-Decision Triggers.** Human cognition operates across timescales at every moment: slow, deliberate reasoning over long-term goals runs alongside immediate, situational judgments driven by live perception. Grounded in this cross-timescale principle, XR-Harness defines the **Watcher** not merely as a narrow instruction-completion checker, but as a *generalized fast-decision trigger* bridging high-rate Cerebellum actuation and slow Brain deliberation. For any phase or subtask, the Brain dynamically spawns one or more subtask-scoped Watchers wired directly to RAP *Read* streams. Because a model-based Watcher ingests arbitrary embodiment state alongside multi-view images, it handles rapid situational judgments ranging from grasp verification to object recognition, navigation checkpoints, posture assessment, and thermal or hardware safety guards.

Classical robotics relies on programmatic triggers—timers, kinematic predicates, or threshold alerts—to fire handlers. XR-Harness elevates *foundation-model inference into a first-class trigger* under the exact same runtime contract, allowing deterministic code predicates, learned VLM triggers, and human verdicts to compose seamlessly without mutual exclusion. Brain and Watcher coordinate through a deterministic reducer: the Watcher pairs each delegated step with observable criteria and maps evaluations into four canonical states—*ongoing*, *complete*, *unrecoverable error*, or *recoverable mistake*. Local completion advances the step sequencer without waking the Brain; a recoverable mistake within budget triggers an immediate safe stop and opens a bounded *correction episode* overlaid on the active step. Every verdict binds to its exact step index and correction episode so late evaluations are discarded once execution advances, and across multi-stage workflows the Brain gates phase transitions on read-only RAP checks or verified completion receipts rather than generic dispatch acknowledgments.

**Monitor: Stateless Visual Compression to Reduce Cognitive Cost.** Whereas the Watcher *decides and triggers*, the **Monitor** exists primarily to *reduce long-horizon cognitive cost (token consumption)*. Strictly a pure observer with zero stopping or step-advancement authority, the Monitor never issues stop sentinels or emits task verdicts. Instead, it processes rolling multi-view video in stateless windows and compresses high-bandwidth streams into concise, objective, task-agnostic *factual chronicles*—recording salient physical transitions, gripper–object interactions, observed anomalies, end-of-window workspace state, and explicit perceptual uncertainties. By absorbing raw visual entropy at constant per-window cost before it reaches the Brain, the Monitor breaks quadratic visual token growth while supplying both the Brain and active Watchers with compact, grounded historical context (quantified in [Section 4.3](#eval-cognitive-cost)).

**ECP: Asynchronous Horizontal Coordination.** Coordinating concurrent cognitive roles also exposes the rigidity of blocking 1-to-1 request–response agent protocols ([27](#bib-a2a)), which break down when a long-lifecycle Brain must absorb asynchronous signals from heterogeneous modules at unpredictable moments. Whereas RAP standardizes vertical interaction with the robot body, XR-Harness introduces the *Embodied Coordination Protocol* (**ECP**) as its horizontal messaging fabric across three core primitives. First, structured *provenance envelopes* stamp every message with sender identity, addressee, causal reply thread anchored to the session identifier, and a send-time epoch timestamp, eliminating source ambiguity across concurrent modules while anchoring asynchronous traffic directly onto the session's shared physical timeline. Second, separating *primary addressees* (expected to act) from *passive observers* (notified for awareness without action obligation) decouples visibility from control responsibility—letting a memory logger archive Monitor chronicles silently and allowing the Brain to observe inter-module exchanges without forced intervention. Third, explicit *priority tiers* (urgent wake-up interrupts, durable state updates, and routine background context) enable autonomous Brain attention gating over incoming traffic.

Built on ECP ([Figure 6](#figure-6)), XR-Harness preserves context budget without dropping critical anomalies through priority-keyed coalescing, temporal provenance, and asymmetric memory authority. Routine Monitor summaries share a single coalesced slot per execution session and yield whenever an unread report is already queued, whereas urgent Watcher triggers, scene alerts, step transitions, and exactly-once terminal receipts occupy independent keys that wake an idle Brain or steer an active one at its next turn boundary. Visual attachments carry explicit temporal provenance: frames from earlier reporting windows are tagged as *historical*, prompting a fresh RAP *Read* before acting on objects that may have moved. Memory authority follows the same clean asymmetry: the Monitor emits continuous mid-term factual chronicles, while the **Brain remains the sole authoritative writer of durable long-term memory**, publishing read-only snapshots back to the Cerebellum and active Watchers.

<a id="figure-6"></a>

![Figure 6(a): Watcher and Monitor](images/fig6a.png)

*(a) Watcher and Monitor*

![Figure 6(b): ECP and frame provenance](images/fig6b.png)

*(b) ECP and frame provenance*

**Figure 6.** Generalized Watcher triggers, Monitor summaries, and ECP message delivery.

<a id="arch-revision"></a>

### 3.3 Safe Concurrency: Atomic Fencing and Reversible Takeover

Concurrent deliberation and actuation introduce a fundamental race condition: while the Brain analyzes an earlier snapshot to revise a grasp, the Cerebellum may finish placing the object and a Watcher trigger may advance the session to the next step ([Figure 4(b)](#figure-4) and [Figure 7(a)](#figure-7)). Applying that delayed edit would corrupt an already progressed plan. Let $K = (r, p, s, \rho, e, c)$ denote the execution context, where $r$ identifies the run, $p$ is the *plan revision* (incremented on queue changes and step transitions), $s$ identifies the active step, $\rho$ is the *runtime revision*, $e$ is the *authority epoch* (incremented at each control handoff), and $c$ identifies the active *correction episode*, if any. For an AI-initiated plan edit $u$, $K_{u}$ is the snapshot used for deliberation and $K_{t}$ is the live context read under lock at commit time. The runtime admits the edit only if the AI still holds control and the two contexts match:

$$
\operatorname{apply} ( u ) \Rightarrow K_{u} = K_{t} . \tag{4}
$$

Under the runtime and cross-process plan locks, completed steps and active correction overlays remain immutable; any revoked authority, terminated phase, or mismatch between $K_{u}$ and $K_{t}$ atomically rejects the edit with the live context snapshot, ensuring stale actors from an earlier step or superseded epoch can never mutate state or advance execution while motion continues uninterrupted. Valid edits that pass the fence hot-swap the active instruction or pending step queue cleanly at the next motion-cycle boundary without restarting the controller.

This atomic causal fence directly unlocks the resource-rational **Trigger Router** on the Brain entry path ([Figure 7(a)](#figure-7)). Rather than forcing every user command through a multi-second deliberative turn before motion begins, a lightweight single-shot multimodal router inspects fresh state and camera views to dispatch clear, routine requests immediately (slashing Time-to-First-Action; [Section 4.4](#eval-router-fence)). Concurrently, the deliberative Brain audits task preconditions in parallel and—governed by [Equation (4)](#arch-revision)—can answer, revise, or hot-patch downstream steps in flight without risking causal inconsistency or sacrificing safety.

The exact same coordinator and monotonic *authority epoch* govern **reversible human takeover**, unifying autonomous and manual control on a single RAP-backed motion writer and shared Watcher reducer ([Figure 7(b)](#figure-7)). Under mutually exclusive control authority (*autonomous* or *human*), an operator intervention—triggered explicitly, by an error-to-takeover rule, or by the first teleoperation command—atomically transfers authority to the human, advances the authority epoch, and requests an immediate safe stop on the active motion chunk while keeping the session alive. Any in-flight AI action, delayed Watcher verdict, or concurrent Brain edit carrying an older epoch fails [Equation (4)](#arch-revision) or the epoch fence and is logged as a stale event rather than mutating physical state. Once the operator releases takeover or confirms a step outcome, the epoch advances again and autonomous execution resumes in the same session without restart.

<a id="figure-7"></a>

![Figure 7(a): Fast routing and live plan edits](images/fig7a.png)

*(a) Fast routing and live plan edits*

![Figure 7(b): Reversible human takeover](images/fig7b.png)

*(b) Reversible human takeover*

**Figure 7.** Fast routing, live plan edits, and reversible human takeover.

<a id="arch-experience"></a>

### 3.4 Unified Omni-Modal Physical-Timeline Data Pipeline for Next-Generation Physical Foundation Models

Beyond reliable online deployment, XR-Harness serves as a *unified data pipeline for next-generation physical foundation models* ([Figure 8](#figure-8)). Existing embodied data pipelines remain split by model family: VLM workflows log discrete text-and-keyframe turns detached from real-time dynamics, whereas VLA collection rigs record flat teleoperation observation–action bags ([28](#bib-rt1), [12](#bib-droid), [29](#bib-pi0), [30](#bib-rlds)) that discard high-level intent, continuous scene monitoring, fast trigger judgments, and online plan recovery. XR-Harness closes this split by anchoring every cognitive cadence and physical stream onto a single epoch-aligned *physical timeline* within each session. Closing a step commits an immutable receipt binding execution outcomes, adjudicator provenance, causal revision metadata, and temporal observations (tagged with explicit historical notices whenever projected back into working memory). Across the complete rollout, XR-Harness unifies multi-view video, RAP-verified proprioception and high-rate visuomotor actions, Monitor chronicles, Watcher triggers, Brain replanning traces, ECP envelopes, and exact reversible human takeover intervals ([13](#bib-hg-dagger), [14](#bib-hil-serl), [15](#bib-recap)) by normalizing each subsystem's native timestamps onto one shared epoch clock under deterministic cross-source ordering that prioritizes human input and authority transitions at identical timestamps.

<a id="figure-8"></a>

![Figure 8: One physical timeline connects observation, replanning, and execution.](images/fig8.png)

**Figure 8.** One physical timeline connects observation, replanning, and execution. The four tracks align overhead camera frames, Brain logs from DeepSeek-V4.1-Flash-1017, Watcher decisions and plan revisions, and measured x- and z-axis displacement of both arm end effectors. The first step is dispatched before the Brain's first turn. After the robot uncovers the instruction to place the apple in the basket, the runtime rejects a stale edit and accepts a revision against the current context while motion continues. A fresh RAP camera read verifies placement before the Brain writes to long-term memory.

Critically, because Brain, Watcher, Monitor, and Cerebellum interact with hardware exclusively through RAP ([Section 2](#rap)), *simulation (RoboDojo ([16](#bib-robodojo)), X2Real ([31](#bib-x2real))) and real robots execute through the exact same harness and emit structurally identical, time-aligned omni-modal training data*. Unlike digital harnesses driven by turn counters or paused-clock simulators that freeze physics during inference, XR-Harness aligns asynchronous multi-model latencies with live control frequencies on physical robots while preserving the exact same trajectory substrate in simulation. By uniting sim-to-real data collection with multi-timescale reasoning, compression, triggering, actuation, and human intervention on one physical timeline, XR-Harness establishes the scalable omni-modal data foundation required to train future physical foundation models.

<a id="evaluation"></a>

## 4 Evaluation

We use the same upper-layer agent code on **RoboDojo**, **X2Real** ([31](#bib-x2real)) and a **desktop leader-follower robot**. We measure task performance and outcome hallucinations ([Section 4.1](#eval-end-to-end)), RAP cold-start costs ([Section 4.2](#eval-rap)) and Monitor accuracy and cost ([Section 4.3](#eval-cognitive-cost)). Production logs and live Brain sessions complement tests of fast–slow routing, concurrency fencing under [Equation (4)](#arch-revision) and human takeover ([Section 4.4](#eval-router-fence)).

<a id="eval-end-to-end"></a>

### 4.1 End-to-End Task Performance and Outcome Hallucination on RoboDojo

**End-to-end results on RoboDojo.** RoboDojo ([16](#bib-robodojo), [17](#bib-unexpected-policy)) covers 42 bimanual tabletop tasks across five dimensions. Following the official Agent Track rules, XR-Harness uses only calibrated RGB frames, proprioception, and action receipts—with no task-specific skills, depth, or oracle poses ([Table 4](#table-4)). With **GPT-6-Astra**, XR-Harness achieves a four-dimension average score of **75.5** (**69.3%** success), leading every prior Agent-track entry—including the RoboDojo official agent (27.6 / 20.4%), uni-robot-agent ([18](#bib-uni)) (49.2 / 43.2%), and starred systems such as SenseNova-RoboRSI\* (57.1 / 49.2%)—with the widest margins in *Precision* (69.9), *Long-Horizon* (72.3), and *Memory* (97.2), where unverified physical errors compound across stages. Upgrading the frontier backbone to **GPT-6.3-Astra** on the same harness lifts performance further to **93.9** across four dimensions (**92.2%** success) and **93.6** across five (**90.8%** success), reaching **100.0** in *Memory* (36/36), **95.8** in *Long-Horizon* (44/48), **93.6** in *Generalization* (66/72), **92.5** in *Open* (41/48), and **86.0** in *Precision* (41/48). On the open-weight **DeepSeek-V4.1-Flash-1017** release, XR-Harness scores **29.8** across four dimensions (22.0% success; **33.4** five-dimension average), outperforming uni-robot-agent on the same release (22.4 / 15.8%). Upgrading the backbone to **DeepSeek-V4.1-Flash-1214** lifts XR-Harness further to **45.9** (37.7% success; **45.6** five-dimension average), with the largest gain in *Memory* (55.6 to 83.3) while *Open* remains slightly higher on the earlier release (47.9 vs. 44.3).

<a id="table-4"></a>

**Table 4.** RoboDojo score (0–100) / success rate (%). The four-dimension average excludes Open. XR-Harness ran 252 episodes per model version across 42 tasks on public layouts. The official agent's exact DeepSeek-V4.1-Flash release is unknown. Asterisks mark *Rules differ* on the December 2, 2026 leaderboard.

| Entry & Model | 4-Dim Avg ↑ | 5-Dim Avg ↑ | Gen. ↑ | Prec. ↑ | Long-Hor. ↑ | Memory ↑ | Open ↑ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RoboDojo official agent (*GPT-6-Astra*) | 27.6/20.4 | 29.0/22.5 | 33.4/30.5 | 12.7/4.0 | 21.5/8.3 | 43.0/38.7 | 34.4/31.0 |
| WorldScape-R²SI (*GPT-6-Astra + world-action model*) | 45.9/37.3 | 46.6/39.4 | 43.0/35.8 | 23.5/15.5 | 51.5/34.3 | 65.8/63.7 | 49.2/47.5 |
| uni-robot-agent ([18](#bib-uni)) (*GPT-6-Astra*) | 49.2/43.2 | 51.9/46.7 | 37.2/31.9 | 28.8/20.8 | 50.3/39.6 | 80.6/80.6 | 62.7/60.4 |
| HexaShell-Preview\* (*GPT-6-Astra*) | 52.0/44.8 | 53.2/46.9 | 39.2/34.5 | 41.3/32.0 | 42.9/31.5 | 84.5/81.0 | 58.0/55.3 |
| PyRUA-Lean\* ([32](#bib-pyrua)) (*GPT-6-Astra*) | 53.9/48.4 | 55.3/50.4 | 48.3/43.2 | 44.8/38.3 | 54.3/43.8 | 68.4/68.3 | 60.6/58.3 |
| SenseNova-RoboRSI\* (*GPT-6-Astra + VLA*) | 57.1/49.2 | 57.4/50.4 | 54.9/48.8 | 40.2/32.0 | 66.4/52.5 | 67.0/63.3 | 58.6/55.5 |
| **XR-Harness** (*GPT-6-Astra*) | 75.5/69.3 | 74.1/68.3 | 62.5/56.9 | 69.9/64.6 | 72.3/58.3 | 97.2/97.2 | 68.4/64.6 |
| **XR-Harness** (*GPT-6.3-Astra*) | **93.9/92.2** | **93.6/90.8** | **93.6/91.7** | **86.0/85.4** | **95.8/91.7** | **100.0/100.0** | **92.5/85.4** |
| RoboDojo official agent (*DeepSeek-V4.1-Flash*) | 2.1/0.8 | 3.0/1.9 | 2.4/1.7 | 1.8/0.0 | 2.1/0.0 | 2.2/1.7 | 6.5/6.3 |
| uni-robot-agent ([18](#bib-uni)) (*DeepSeek-V4.1-Flash-1017*) | 22.4/15.8 | 27.1/21.4 | 20.4/16.7 | 16.3/6.3 | 14.8/4.2 | 38.3/36.1 | 45.8/**43.8** |
| **XR-Harness** (*DeepSeek-V4.1-Flash-1017*) | 29.8/22.0 | 33.4/26.4 | 19.7/16.7 | 18.1/8.3 | 25.8/10.4 | 55.6/52.8 | **47.9/43.8** |
| **XR-Harness** (*DeepSeek-V4.1-Flash-1214*) | **45.9/37.7** | **45.6/38.1** | **27.9/23.6** | **31.8/20.8** | **40.5/22.9** | **83.3/83.3** | 44.3/39.6 |

**Stronger Models Shift, Rather Than Eliminate, Physical Outcome Hallucinations.** Auditing 2,291 decision windows across RoboDojo trajectories ([Table 5](#table-5)) shows that *outcome hallucinations*—acting on a physical state unsupported or contradicted by observations—persist in both model tiers and drive episode failure. Stronger reasoning shifts *where* failure occurs rather than removing it: DeepSeek-V4.1-Flash-1017 fails predominantly on coarse geometry (*Estimate as fact*), whereas **61.8%** of frontier GPT-6-Astra's irreversible errors stem from premature completion—treating an attempted interaction as an observed event (32.0%) or overriding contradictory feedback (29.8%). Because unchecked per-stage errors decay $K$-stage success geometrically as $(1 - \varepsilon)^{K}$, and verification with detection rate $d$ and repair rate $\rho$ restores it to $(1 - \varepsilon(1 - d\rho))^{K}$, independent outcome verification is indispensable across model tiers—directly motivating XR-Harness's evidence-grounded Watcher verdicts, temporal frame provenance, and bounded visual context.

<a id="table-5"></a>

**Table 5.** Outcome hallucinations in 500 annotated RoboDojo trajectories (2,291 decision windows) from GPT-6-Astra and DeepSeek-V4.1-Flash-1017. The audit predates the 1214 and GPT-6.3-Astra evaluations. Percentages refer to all flagged decisions / those with irreversible outcomes. Each distribution is normalized within model and outcome subset.

| Failure type | Unsupported premise | GPT-6-Astra | DeepSeek 1017 |
| --- | --- | :---: | :---: |
| Execution as effect | Equates arm arrival or call return with the intended physical effect | 32.8 / 22.7 | 24.7 / 25.4 |
| Past as present | Treats a pre-motion observation as current workspace state | 7.8 / 2.8 | 12.1 / 6.8 |
| Estimate as fact | Treats a coarse geometric estimate as exact measurement | 21.5 / 12.7 | 38.8 / 28.0 |
| Attempt as event | Assumes a grasp or placement succeeded without checking the object | 19.8 / 32.0 | 6.6 / 12.7 |
| Ignored contradiction | Proceeds despite numeric or state feedback contradicting premise | 18.1 / 29.8 | 17.9 / 27.1 |

<a id="eval-rap"></a>

### 4.2 RAP Accelerates Cold-Start Discovery

<a id="table-6"></a>

**Table 6.** Cold-start first-action discovery on a desktop leader-follower robot. We ran ten trials per condition using `DeepSeek-V4.1-Flash-1017` in DeepSeek Harness, with a 30-minute limit per trial.

| Metric | Without RAP | With RAP | Change vs. baseline |
| --- | :---: | :---: | --- |
| First-action success ↑ | 9/10 (90%) | **10/10 (100%)** | +10 pp |
| Tokens (millions) ↓ | 3.09 ± 1.65 | **1.13 ± 0.48** | −63.5% (2.7× fewer) |
| LLM turns ↓ | 59.6 ± 14.9 | **29.9 ± 7.6** | −49.8% (2.0× fewer) |
| Time to first action (s) ↓ | 513.3 ± 260.8 | **154.7 ± 70.5** | −69.9% (3.3× faster) |
| – Model inference (s) ↓ | 327.6 ± 170.0 | **120.6 ± 39.6** | −63.2% |
| – Tool execution (s) ↓ | 185.8 ± 107.8 | **31.4 ± 39.2** | −83.1% |

*Note:* The baseline receives only the host address. A trial succeeds when the controller accepts a nonzero motion command. We report time, tokens and turns from agent start to that command as mean ± SD over successful trials.

**RAP Cuts Cold-Start Discovery Cost by Over 3×.** Real deployments hand an agent a robot it has never seen and, typically, nothing else: no capability list, no schema, no coordinate frames, no example call—only a network address. We call this the **cold-start setting** and measure its **time to first action (TTFA)**: the wall-clock time, token budget, and LLM interaction the agent spends before its first controller-accepted non-zero motion command. Both regimes use `DeepSeek-V4.1-Flash-1017` under `DeepSeek Harness` on the same desktop leader-follower robot, with ten 30-minute trials per regime. Both receive the same one-sentence prompt without parameter names. Only container access changes. The **w/o RAP baseline** exposes only the host address. The **w/ RAP** condition exposes the RAP endpoint. As reported in [Table 6](#table-6), on hardware RAP reduces mean TTFA from **513.3 s to 154.7 s (3.3× faster, −69.9%)**, token usage from **3.09 M to 1.13 M (2.7× fewer, −63.5%)**, and LLM turns from **59.6 to 29.9 (2.0× fewer, −49.8%)**, while first-action success rises from **9/10 to 10/10**; the saving concentrates in tool execution (**−83.1%**) rather than model inference (**−63.2%**), consistent with discovery being a search over interfaces rather than over reasoning.

**Mechanism: Eliminating Interface Reconstruction.** Without RAP, the agent must probe the host from scratch—enumerating open ports, locating the ROS bridge and vendor SDK, reading interface definitions, and assembling a valid command sequence—spending turns and tokens on environment reverse-engineering whose cost varies with which endpoints answer and which conventions are guessed correctly. A single RAP `Describe` call replaces this search with an explicit device tree, capability schemas, units, and coordinate frames, letting the agent begin with verified knowledge of what the robot can sense and actuate.

<a id="eval-cognitive-cost"></a>

### 4.3 Visual Compression: Verification Accuracy–Token Cost Pareto Frontier

**Pairing Stateless Monitor Chronicles with One Fresh Visual Read Hits the Verification Fidelity–Cost Pareto Frontier.** Compressing continuous video only pays off if outcome verification remains accurate. Across **20 visually audited dual-arm runs** evaluated blind with DeepSeek-V4.1-Flash-1017 and GPT-6-Astra (0.0% FPR across all regimes; [Table 7](#table-7), [Figure 9(b)](#figure-12)), we benchmark against a **monolithic Brain polling raw frames every 5 s** (**23,138 tok/min**, **78.8% F1**). Three tradeoffs emerge. First, *Proprioception-Only* (329 tok/min) collapses to **0.0% F1**, confirming that joint motion alone cannot verify physical effects. Second, *Monitor Chronicles Only* (832 Brain / 4,438 Total tok/min) under-recalls at **46.2% F1** because task-agnostic summaries conservatively report ambiguity. Third, adding **one fresh visual observation** (*XR-Harness*) raises F1 to **71.0% (+24.8 pp)**—approaching dense polling while reducing **Brain tokens by 95.3%** (23,138 → 1,080 tok/min, 21.4×) and, even after accounting for all **3,606 tok/min** spent by the Monitor, reducing **total system tokens by 79.7%** (23,138 → 4,686 tok/min, 4.9×). Unlike *Start+End Keyframes* (1,396 tok/min), which discard mid-run dynamics, XR-Harness preserves continuous episode history at constant per-window cost—corroborated by our live X2Real VLA+Watcher rollout, where Brain tokens dropped from **104,365 to 2,111 tok/min (−98.0%)** relative to 5 s three-camera polling.

<a id="table-7"></a>

**Table 7.** Stateless Monitor compression fidelity–cost Pareto comparison across 20 visually audited physical dual-arm runs (10 complete / 10 incomplete × 5 observation regimes × 2 models; $N = 200$ trials; 0.0% FPR across all regimes). Cost reductions are measured against the **Dense 5 s Video Polling baseline (23,138 tok/min)**; Total Sys Cost = Brain Cost + Stateless Monitor compression cost (3,606 tok/min). Paired values list DeepSeek-V4.1-Flash-1017 first and GPT-6-Astra second. In both cases, the former generates the Monitor summaries when enabled.

| Observation Regime | Acc ↑ | F1 ↑ | Brain Cost (tok/min) ↓ | Total Sys Cost (tok/min) ↓ | Key Tradeoff |
| --- | :---: | :---: | :---: | :---: | --- |
| Dense 5 s Video Polling (*Monolithic Brain polls 1 frame / 5 s*) | 82.5% | **78.8%** (75.0 / 82.4) | 23,138 (Baseline, 1.0×) | 23,138 (Baseline, 1.0×) | Quadratic context growth |
| Start+End Keyframes (*No Monitor*) | 80.0% | 75.0% (75.0 / 75.0) | 1,396 (−94.0%, 16.6×) | 1,396 (−94.0%, 16.6×) | Drops all mid-run dynamics |
| **XR-Harness** (*Monitor + 1 Fresh Read*) | **77.5%** | **71.0%** (66.7 / 75.0) | **1,080** (−95.3%, 21.4×) | **4,686** (Incl. 3,606 Mon · −79.7%) | **0% FPR · full episode history** |
| Monitor Chronicles Only (*No fresh visual frame*) | 65.0% | 46.2% (46.2 / 46.2) | 832 (−96.4%, 27.8×) | 4,438 (Incl. 3,606 Mon · −80.8%) | −24.8 pp F1 vs. +1 fresh frame |
| Proprioception-Only (*No vision input*) | 50.0% | **0.0%** (0.0 / 0.0) | 329 (−98.6%, 70.3×) | 329 (−98.6%, 70.3×) | Joints cannot verify effect |

<a id="eval-router-fence"></a>

### 4.4 Closed-Loop Safety Under Concurrency and Shared Autonomy

**Fast Routing Requires Concurrent Slow-Brain Hot-Patching to Stay Safe on Blocked Scenes.** Evaluating Time-to-First-Action (TTFA) without plan correctness obscures the fast–slow tradeoff. Across **16 visually verified tabletop scenes** (8 unobstructed *Routine* vs. 8 *Tricky* scenes with occluded sketches, tipped containers, missing targets, or already-completed goals; [Table 8](#table-8), [Figure 9(c)](#figure-12)), the **Pure Slow Deliberative Brain** baseline achieves **100% accuracy** on both splits but delays Routine launches to **4.02 s** (**5.30 s** all-scene mean). Conversely, *Pure Fast Router* starts Routine runs in **2.13 s** but drops to **62.5%** accuracy on Tricky scenes. Running both concurrently under [Algorithm 1](#algo-1) lets **XR-Harness** cut Routine TTFA from **4.02 s to 2.13 s** (**1.88×**) and all-scene TTFA from **5.30 to 3.50 s**. Routine TTFA falls from **3.11 to 1.15 s (2.71×)** with DeepSeek-V4.1-Flash-1017 and from **4.92 to 3.12 s (1.58×)** with GPT-6-Astra. The slow Brain repairs **every Fast Router mis-dispatch (5/5)** via atomic [Equation (4)](#arch-revision) hot-patching to maintain **100% accuracy**. Production logs from **110 live Brain sessions** ([Table 9](#table-9)) confirm this behavior in deployment: **29.7%** of fast-dispatched runs received in-flight plan revisions, and **15.1%** of live edits hit genuine step or write-lease races that were atomically rejected by the context fence with zero physical motion stalls.

<a id="algo-1"></a>

**Algorithm 1.** Asynchronous Fast–Slow Trigger Router, [Eq. (4)](#arch-revision) Atomic Hot-Patch & Reversible Takeover Loop

> **Require:** User goal $g$, fresh observation $o_{0}$, active run $r$, and a cross-process plan lock.
> **Context:** $K = (r, p, s, \rho, e, c)$ ([Section 3.3](#arch-revision)). $K_{u}$ is the snapshot for edit $u$ and $K_{t}$ is the live context at commit time.
> **Routing:** On each path (fast or slow), $d$ denotes the routing decision and $\pi$ the proposed sequence of steps.

| # | Procedure | Comment |
| ---: | --- | --- |
| 1 | $(d_{\mathrm{fast}}, \pi_{\mathrm{fast}}) \leftarrow \mathsf{TriggerRouter}(g, o_{0}; \text{fast mode})$ | *// Low-latency Routine dispatch (~1–3 s)* |
| 2 | **if** $d_{\mathrm{fast}} = \text{direct}$ **then** $\mathsf{Cerebellum.Start}(\pi_{\mathrm{fast}})$ | *// Launch VLA immediately* |
| 3 | $K_{u} \leftarrow \mathsf{ReadContext}(r)$ | |
| 4 | **async** $(d_{\mathrm{slow}}, \pi_{\mathrm{slow}}) \leftarrow \mathsf{DeliberativeBrain}(g, o_{0}, K_{u}; \text{deliberative mode})$ | *// Concurrent precondition audit* |
| 5 | **if** $d_{\mathrm{slow}} \neq d_{\mathrm{fast}}$ **then atomic**($\text{lock}$): | *// Atomic check under Eq. (4)* |
| 6 | $\quad K_{t} \leftarrow \mathsf{ReadContext}(r)$ | |
| 7 | $\quad$ **if** $\mathsf{AIHasControl}(r)$ **and** $K_{u} = K_{t}$ **then** $\mathsf{HotSwapOrStop}(\pi_{\mathrm{slow}})$; $p \leftarrow p + 1$; **return Accepted** | *// 71.7% live edits* |
| 8 | $\quad$ **else return FenceReject**($K_{t}$) $\rightarrow \mathsf{Brain.ReInspectAndRetry}()$ | *// 15.1% live races fenced* |
| 9 | **on** $\mathsf{HumanTakeover}(\text{source} \in \{\text{button}, \text{teleop}, \text{web}\})$: | *// In-session shared autonomy* |
| 10 | $\quad e \leftarrow e + 1$; $\mathsf{YieldModel}()$; $\mathsf{RecordHumanDemo}(\text{same } r)$ | *// Med 691 ms yield; 0 restarts* |
| 11 | $\quad$ **on** $\mathsf{OperatorRelease}()$: $e \leftarrow e + 1$; $\mathsf{ResumeModel}(r, e)$ | *// 8/8 (100%) zero-restart resumptions* |

<a id="table-8"></a>

**Table 8.** Trigger Router closed-loop dispatch accuracy, Routine TTFA, and Equation (4) hot-patch recovery across 16 visually verified tabletop scenes (8 Routine + 8 Tricky × 2 models; $N = 32$ trials; zero truncations). Speedups are measured against the **Pure Slow Deliberative Brain baseline (4.02 s Routine TTFA; 5.30 s all-scene mean)**. Paired values list DeepSeek-V4.1-Flash-1017 first and GPT-6-Astra second.

| Routing Policy | Routine Acc ↑ | Tricky Acc ↑ | Routine TTFA ↓ | Speedup vs. Base ↑ | All-scene TTFA ↓ / recovery |
| --- | :---: | :---: | :---: | :---: | --- |
| Pure Slow Deliberative Brain (*Full audit before every start*) | 100% | **100.0%** (100 / 100) | 4.02 s (3.11 / 4.92 s) | 1.00× (Baseline, −0%) | 5.30 s all-scene mean (Stalls every Routine launch) |
| Pure Fast Trigger Router (*Ablation: no Slow-Brain audit*) | 100% | **62.5%** (37.5 / 87.5) | **2.13 s** (1.15 / 3.12 s) | 1.88× (2.71× / 1.58×) | 2.31 s all-scene mean (5 Tricky mis-dispatches) |
| **XR-Harness** (*Fast + Eq. (4) Hot-Patch*) | **100%** | **100.0%** (100 / 100) | **2.13 s** (1.15 / 3.12 s) | **1.88×** (−47.0% · 2.71× / 1.58×) | **5/5 (100%) repaired** (3.50 s all-scene, −34.0%) |

<a id="figure-12"></a>

![Figure 9(a): Time and cost to first motion](images/fig9a.png)

*(a) Time and cost to first motion*

![Figure 9(b): Verification F1 and inference cost](images/fig9b.png)

*(b) Verification F1 and inference cost*

![Figure 9(c): Routing and online plan revision](images/fig9c.png)

*(c) Routing and online plan revision*

![Figure 9(d): Sensor timing and human takeover](images/fig9d.png)

*(d) Sensor timing and human takeover*

**Figure 9.** Controlled experiments and real-robot telemetry ([Tables 6](#table-6)–[9](#table-9)). Panels (a)–(c) use DeepSeek-V4.1-Flash-1017. In (a), bars are scaled separately for each metric. In (c), bar heights show dispatch accuracy on difficult scenes and labels in seconds give time to first action on routine scenes.

**Reversible Physical Human Takeover.** Across **33 live takeover sessions** (24 runs) on the desktop leader-follower robot ([Figure 9(d)](#figure-12), [Table 9](#table-9)), all **8/8 (100%)** recorded resumptions return control to the AI policy within the same execution session with zero controller restarts. Model-to-human yield latency has a median of **690.5 ms**, with a **p95 tail of 5.52 s** caused by physical-button presses landing mid-flight during remote VLA inference chunks—pointing directly to preemptive local chunk cancellation as the next systems optimization.

**Deterministic Conformance and $O(M + N)$ SDK Isolation.** Deterministic engineering checks verify end-to-end runtime contracts across all three testbeds: **30/30** live [Equation (4)](#arch-revision) fence assertions pass on active X2Real VLA runs, **95.22%** of **203,691** sensor reads meet the 100 ms cross-stream skew bound ([Figure 9(d)](#figure-12)), and **18/18** RAP v3 conformance checks pass across RoboDojo, X2Real, and the desktop leader-follower robot. Finally, static dependency checks confirm strict $O(M + N)$ isolation: the entire **109.4k-LoC** shared upper stack contains **zero vendor or simulator SDK imports**, and integrating a new robot model within an existing SDK family requires only tens to a couple hundred lines of configuration.

<a id="table-9"></a>

**Table 9.** Read-only production log audit on the desktop leader-follower robot (live concurrent plan revision and reversible physical human takeover telemetry).

| Production Mechanism | Corpus Scale | Safety & Continuity | Observed Rate / Latency | Systems Findings |
| --- | --- | --- | --- | --- |
| **Live Concurrency** (*In-flight plan revision*) | 110 Brain sessions (53 live plan edits) | **71.7% (38/53)** accepted (15.1% / 8/53 races fenced) | **29.7% (11/37)** fast-path runs hot-patched | 7 contract guards · 391 prunes (zero physical motion stalls) |
| **Human Takeover** (*Reversible handoff*) | 24 runs · 33 sessions (20 btn · 11 teleop · 2 web) | **8/8 (100%)** same-session zero-restart resume | Yield med **690.5 ms** (p95 5.52 s · active med 4.46 s) | Tail = remote VLA chunk (motivates local cancellation) |

<a id="related-work"></a>

## 5 Related Work

**Embodiment representations and hardware interfaces.** Model-side work grounds robot actions in scenes through affordances, executable primitive programs, 3D value maps, and video motion traces ([33](#bib-saycan), [9](#bib-cap), [34](#bib-voxposer), [35](#bib-magma)), while large-scale datasets ([12](#bib-droid), [10](#bib-oxe)) and cross-embodiment policies ([36](#bib-crossformer), [37](#bib-hpt), [38](#bib-gemini-robotics-15)) pursue transfer across platforms. X-Tokenizer ([39](#bib-x-tokenizer)) learns a shared action representation across robot arms, encoding coarse motion intent and fine movement details at different quantization levels. At the systems layer, ROS 2 Actions and tf2 manage goals and coordinate transforms ([40](#bib-ros2), [41](#bib-ros-actions), [42](#bib-tf2)), MCP bridges expose ROS interfaces to language models ([43](#bib-mcp), [44](#bib-ros-mcp-server)), SkiROS2 and LeRobot declare skill or hardware features ([45](#bib-skiros2), [46](#bib-lerobot-robots)), and uni-robot-agent standardizes sensor descriptions and motion units ([18](#bib-uni)). RAP targets the complementary interface boundary: a single discoverable physical contract shared by *both* deliberative VLMs (for dynamic tool discovery) and visuomotor VLAs (for declaration-level compatibility matching, [Section 2.4](#rap-matching)), while strictly separating provenance-tagged observations from command lifecycle status.

**From digital agent harnesses to physical execution harnesses.** Digital agent systems established reasoning–acting loops ([47](#bib-react)), standardized benchmarks ([2](#bib-osworld)), agent–computer interfaces ([1](#bib-swe-agent)), and reinforcement learning over software evolution or live retrieval ([3](#bib-swe-rl), [48](#bib-search-r1)). Production coding harnesses ([22](#bib-claude-code), [23](#bib-openai-codex), [24](#bib-antigravity), [25](#bib-deepseek-harness), [26](#bib-kimi-code), [49](#bib-pi-mono)) and harness-engineering studies ([50](#bib-harness-engineering), [51](#bib-anthropic-harness)) further codified progressive context management, background execution, and sandboxed verification—demonstrating that harness choice alone can reverse model rankings ([52](#bib-model-harness-fit)). Recent embodied harnesses adapt parts of this paradigm along distinct axes: symbolic state exposure ([53](#bib-thea)), programmatic control ([54](#bib-openrua), [32](#bib-pyrua), [55](#bib-roboharness-code)), large-scale harness design studies ([56](#bib-x-harness)), cross-rollout skill or harness self-improvement ([57](#bib-regenharness), [58](#bib-dynaharness)), multi-policy orchestration ([59](#bib-roboharness-mem), [60](#bib-robobridge-mod)), asynchronous tool pipelining ([18](#bib-uni)), runtime governance and formal verification ([61](#bib-harness-governance), [62](#bib-leap)), and failure explanation or recovery ([11](#bib-inner-monologue), [20](#bib-reflect), [21](#bib-doremi)). Rather than optimizing a single layer—such as code compression, policy routing, or offline harness evolution—XR-Harness provides a unified cross-timescale runtime that combines discoverable embodiment primitives, bounded-context asynchronous coordination, atomic causal fencing, and reversible human takeover in continuous physical time.

**Embodied foundation models and hierarchical control.** Learned physical models advance along complementary axes: visuomotor diffusion and chunking policies ([63](#bib-diffusion-policy), [64](#bib-act)), trajectory-pretrained generalist policies ([28](#bib-rt1), [65](#bib-octo), [66](#bib-rdt1b)), multimodal-backbone VLAs ([4](#bib-rt2), [6](#bib-openvla), [29](#bib-pi0), [5](#bib-pi05), [67](#bib-groot), [68](#bib-gemini-robotics), [69](#bib-wall-oss)), embodied reasoning models ([70](#bib-ecot), [71](#bib-molmoact), [72](#bib-robobrain-25)), and predictive world-action models ([73](#bib-worldvla)). Semantic events can link planning to continuous control. WALL-WM ([74](#bib-wall-wm)) uses events as the unit of supervision for video and action prediction, while X-Planner ([75](#bib-x-planner)) represents plans as discrete or latent event states that guide a downstream world-action model. Hierarchical and real-time control frameworks further bridge timescales across System-2 reasoning, high-rate System-1 action generation, and low-level control ([76](#bib-hirt), [77](#bib-rtc), [78](#bib-helix), [79](#bib-helix-02), [80](#bib-hi-robot), [81](#bib-hi-vla)). Instead of binding functional roles to specific model architectures, XR-Harness decouples architectural responsibilities (Brain, Watcher, Monitor, Cerebellum) from model weights—enabling deliberative VLMs, compatible VLAs, and native controllers to interoperate today while remaining extensible to future world-action models.

**Physical experience and continual learning.** Complementing RL post-training in digital agents ([3](#bib-swe-rl), [48](#bib-search-r1)), physical robot learning spans interactive imitation ([13](#bib-hg-dagger)), human-in-the-loop and experience-driven RL ([14](#bib-hil-serl), [15](#bib-recap)), online VLA RL ([82](#bib-rl4vla), [83](#bib-simplevla-rl)), planner optimization ([32](#bib-pyrua)), semantic–physical data pipelines ([84](#bib-autort), [70](#bib-ecot), [85](#bib-robovqa)), and standardized trajectory formats ([30](#bib-rlds)). HOST ([86](#bib-host)) tracks progress through a single human demonstration and infers actions from predicted future robot observations. WALL-SS ([87](#bib-wall-ss)) predicts future observations conditioned on robot actions, enabling closed-loop policy evaluation in simulation. XR-Harness unifies online deployment and experience collection inside one runtime: every autonomous decision, monitoring summary, outcome verdict, motor cycle, and human takeover is linked on a provenance-tracked physical timeline across simulation and real hardware, providing structured multi-timescale experience for VLM post-training, VLA improvement, and physical reward modeling.

<a id="discussion"></a>

## 6 Conclusion and Discussion

We argue that advancing general-purpose physical intelligence calls for the co-evolution of foundation models and their interaction substrates. Through discoverable embodiment primitives (RAP) and cross-timescale coordination (XR-Harness), the same framework that unlocks existing models across diverse embodiments also structures live problem solving into learning-ready experience for future physical foundation models.

**Design implications.** Our findings highlight three principles for physical foundation models. First, reliability reflects *model–substrate co-design* ([52](#bib-model-harness-fit)). Across [Table 4](#table-4), both the harness and the underlying model drive large gains: holding the model fixed, XR-Harness substantially outperforms prior Agent-track harnesses under both GPT-6-Astra (75.5 vs. 27.6–49.2 on conforming entries) and DeepSeek-V4.1-Flash-1017 (29.8 vs. 22.4 for uni-robot-agent); conversely, holding XR-Harness fixed while upgrading the backbone delivers substantial gains across both tiers—from DeepSeek-V4.1-Flash-1017 to DeepSeek-V4.1-Flash-1214 (+16.1 points, +15.7 percentage points in success rate) and from GPT-6-Astra to GPT-6.3-Astra (+18.4 points, +22.9 percentage points in success rate, reaching 93.9 / 92.2% and 100.0 on *Memory*; while the official agent's unspecified DeepSeek release precludes a direct harness-only comparison there). Second, *runtime embodiment grounding* reduces the cost of discovering and exercising physical capabilities ([Section 4.2](#eval-rap)). Third, *evidence-grounded verification and adaptation* remain important even for frontier models, given persistent outcome hallucinations ([Section 4.1](#eval-end-to-end)) and the need to balance perceptual fidelity, inference cost ([Section 4.3](#eval-cognitive-cost)), and timely intervention during ongoing execution ([Section 4.4](#eval-router-fence)). Discoverable RAP contracts further reduce hardware coupling, allowing one upper-stack harness to span compatible RAP-enabled platforms, compose VLMs with VLAs ([5](#bib-pi05), [69](#bib-wall-oss)), and extend toward future world-action models ([73](#bib-worldvla)).

**From execution to learning.** The embodiment primitives governing online interaction also provide a shared semantic structure for learning experience. Whereas robot trajectories primarily encode observations and actions ([12](#bib-droid)), XR-Harness makes cross-representation and cross-timescale relationships explicit: across RoboDojo ([16](#bib-robodojo)) and physical robots, a shared execution context links observations, explicit plans, Monitor chronicles, Watcher verdicts, executed actions, and human corrections with preserved timing and provenance ([Section 3.4](#arch-experience)). This structure captures when a model actively seeks information, how it revises decisions as new evidence emerges, and how physical actions relate to observed changes in the world—providing structured trajectories for VLM/VLA post-training, reward modeling, and online reinforcement learning ([14](#bib-hil-serl), [15](#bib-recap), [82](#bib-rl4vla), [83](#bib-simplevla-rl)). Evaluating downstream training gains from these traces is an immediate next step.

**Future work.** These results point to three research directions: *persistent embodied memory* for reusing physical experience across tasks and sessions; *long-lived physical agents* moving beyond single-command episodes toward continuous autonomous operation; and *learning from physical experience* to study continual model improvement from autonomous rollouts, failure recovery, and human corrections across broader model families and embodiments. We will continue releasing the open-source RAP specification, harness, adapters, and evaluation tools to accelerate reproducible research toward physical foundation models.

<a id="contributors"></a>

## 7 Contributors

> XR-Harness was built side by side by the X Square Robot Team
> *— so intelligence may know the world, know itself, and act in between.*

Heiro Lin\*, Vincent Chen\*†, Haolin Zhuang\*, Alan Song\*, Niko Huang\*, Ebbo Xue\*, Tim Ma\*, Leon Pan\*, Adam Lee\*, Banghong Liang, Cris Wu, Hea, Ruiyang Xu, Harrison Huang, Lumen Zhang, Lily Li, Howard Chen, Sloan Han, Kevin Cheung, Aden Zhou, Alex Li, Regis Cheng, Ryan Yu, Pushi Zhang, Wynton Wang, Enzo Yu, Porter Pan, Ingrid Yu, Howard Lu, Lian Ruan, Cloud Yan, Lane Jin, Shalfun Li, Roy Gan, Hao Wang‡

\* Core contributor · † Project leader · ‡ Corresponding author

## References

1. <a id="bib-swe-agent"></a>John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. [SWE-agent: Agent-computer interfaces enable automated software engineering](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html). In *Advances in Neural Information Processing Systems*, volume 37, pages 50528–50652, 2024.
2. <a id="bib-osworld"></a>Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Toh Jing Hua, Zhoujun Cheng, Dongchan Shin, Fangyu Lei, et al. [OSWorld: Benchmarking multimodal agents for open-ended tasks in real computer environments](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5d413e48f84dc61244b6be550f1cd8f5-Abstract-Datasets_and_Benchmarks_Track.html). In *Advances in Neural Information Processing Systems*, volume 37, pages 52040–52094, 2024.
3. <a id="bib-swe-rl"></a>Yuxiang Wei, Olivier Duchenne, Jade Copet, Quentin Carbonneaux, Lingming Zhang, Daniel Fried, Gabriel Synnaeve, Rishabh Singh, and Sida I. Wang. [SWE-RL: Advancing LLM reasoning via reinforcement learning on open software evolution](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7107d4d2e837bde2171c6b71b5bde954-Abstract-Conference.html). In *Advances in Neural Information Processing Systems*, volume 38, pages 78500–78525, 2025.
4. <a id="bib-rt2"></a>Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. [RT-2: Vision-language-action models transfer web knowledge to robotic control](https://arxiv.org/abs/2307.15818). *arXiv preprint arXiv:2307.15818*, 2023.
5. <a id="bib-pi05"></a>Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. [$\pi_{0.5}$: A vision-language-action model with open-world generalization](https://arxiv.org/abs/2504.16054). *arXiv preprint arXiv:2504.16054*, 2025a.
6. <a id="bib-openvla"></a>Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. [OpenVLA: An open-source vision-language-action model](https://arxiv.org/abs/2406.09246). *arXiv preprint arXiv:2406.09246*, 2024.
7. <a id="bib-wall-oss-05"></a>Ryan Yu, Pushi Zhang, Starrick Liu, Brae Liu, Miracle Kang, Shalfun Li, Lights Shi, Ellie Ma, Ping Yang, Chris Pan, et al. [Wall-OSS-0.5 technical report](https://arxiv.org/abs/2605.30877). *arXiv preprint arXiv:2605.30877*, 2026.
8. <a id="bib-wall-oss-10"></a>X Square Robot Team. WALL-OSS-1.0: Understand more, act better. [https://x2robot.com/en/blog/wall-oss-1/](https://x2robot.com/en/blog/wall-oss-1/), 2026.
9. <a id="bib-cap"></a>Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. [Code as policies: Language model programs for embodied control](https://doi.org/10.1109/ICRA48891.2023.10160591). In *IEEE International Conference on Robotics and Automation (ICRA)*, pages 9493–9500. IEEE, 2023.
10. <a id="bib-oxe"></a>Open X-Embodiment Collaboration, Abby O'Neill, Abdul Rehman, Abhinav Gupta, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, et al. [Open X-Embodiment: Robotic learning datasets and RT-X models](https://arxiv.org/abs/2310.08864). *arXiv preprint arXiv:2310.08864*, 2023.
11. <a id="bib-inner-monologue"></a>Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. [Inner monologue: Embodied reasoning through planning with language models](https://proceedings.mlr.press/v205/huang23c.html). In *Proceedings of the 6th Conference on Robot Learning*, volume 205, pages 1769–1782. PMLR, 2023a.
12. <a id="bib-droid"></a>Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. [DROID: A large-scale in-the-wild robot manipulation dataset](https://www.roboticsproceedings.org/rss20/p120.html). In *Robotics: Science and Systems XX*, 2024.
13. <a id="bib-hg-dagger"></a>Michael Kelly, Chelsea Sidrane, Katherine Driggs-Campbell, and Mykel J. Kochenderfer. [HG-DAgger: Interactive imitation learning with human experts](https://doi.org/10.1109/ICRA.2019.8793698). In *IEEE International Conference on Robotics and Automation (ICRA)*, pages 8077–8083. IEEE, 2019.
14. <a id="bib-hil-serl"></a>Jianlan Luo, Charles Xu, Jeffrey Wu, and Sergey Levine. [Precise and dexterous robotic manipulation via human-in-the-loop reinforcement learning](https://doi.org/10.1126/scirobotics.ads5033). *Science Robotics*, 10 (105): eads5033, 2025.
15. <a id="bib-recap"></a>Physical Intelligence, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Kevin Black, Ken Conley, Grace Connors, James Darpinian, Karan Dhabalia, Jared DiCarlo, et al. [$\pi^{*}_{0.6}$: A VLA that learns from experience](https://arxiv.org/abs/2511.14759). *arXiv preprint arXiv:2511.14759*, 2025b.
16. <a id="bib-robodojo"></a>Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, Kailun Su, Haoran Lu, Weijie Wan, Baijun Chen, Songling Liu, Haowen Yan, et al. [RoboDojo: A unified sim-and-real benchmark for comprehensive evaluation of generalist robot manipulation policies](https://arxiv.org/abs/2607.04434). *arXiv preprint arXiv:2607.04434*, 2026a.
17. <a id="bib-unexpected-policy"></a>Wenbo Zhang, Kaixuan Wang, Yutao Ouyang, Xiaoyu Huang, Liyang Li, Kailun Su, Weiyang Jin, Wenhao Chai, Haotian Liang, Zhiyang Dou, et al. [An unexpected robot policy: Early evaluations of GPT-6 Astra on RoboDojo and beyond](https://arxiv.org/abs/2609.24170). *arXiv preprint arXiv:2609.24170*, 2026a.
18. <a id="bib-uni"></a>Jiarui Yuan, Yuxin Zuo, Xiaoyu Huang, Wenbo Zhang, Kwanyoung Park, Junlin Yang, Tianxiang Zhang, Ruoqu Chen, Yutao Ouyang, Bingxiang He, et al. [Democratizing robot-use agents: A unified harness with open models](https://arxiv.org/abs/2611.01560). *arXiv preprint arXiv:2611.01560*, 2026.
19. <a id="bib-body"></a>Lucilla Cardinali, Francesca Frassinetti, Claudio Brozzoli, Christian Urquizar, Alice C. Roy, and Alessandro Farnè. [Tool-use induces morphological updating of the body schema](https://doi.org/10.1016/j.cub.2009.05.009). *Current Biology*, 19 (12): R478–R479, 2009.
20. <a id="bib-reflect"></a>Zeyi Liu, Arpit Bahety, and Shuran Song. [REFLECT: Summarizing robot experiences for failure explanation and correction](https://proceedings.mlr.press/v229/liu23g.html). In *Proceedings of the 7th Conference on Robot Learning*, volume 229, pages 3468–3484. PMLR, 2023.
21. <a id="bib-doremi"></a>Yanjiang Guo, Yen-Jen Wang, Lihan Zha, and Jianyu Chen. [DoReMi: Grounding language model by detecting and recovering from plan-execution misalignment](https://arxiv.org/abs/2307.00329). *arXiv preprint arXiv:2307.00329*, 2023.
22. <a id="bib-claude-code"></a>Anthropic. Best practices for Claude Code. [https://code.claude.com/docs/en/best-practices](https://code.claude.com/docs/en/best-practices). Accessed December 16, 2026.
23. <a id="bib-openai-codex"></a>Celia Chen. Unlocking the Codex harness: How we built the App Server. [https://openai.com/index/unlocking-the-codex-harness](https://openai.com/index/unlocking-the-codex-harness), 2026.
24. <a id="bib-antigravity"></a>The Antigravity Team. Introducing Google Antigravity, a new era in AI-assisted software development. [https://antigravity.google/blog/introducing-google-antigravity](https://antigravity.google/blog/introducing-google-antigravity), 2025.
25. <a id="bib-deepseek-harness"></a>DeepSeek AI. DeepSeek Harness: Everything is a plugin. [https://github.com/deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness), 2026.
26. <a id="bib-kimi-code"></a>Moonshot AI. Kimi Code CLI. [https://github.com/MoonshotAI/kimi-code](https://github.com/MoonshotAI/kimi-code), 2026.
27. <a id="bib-a2a"></a>A2A Project. Agent2Agent (A2A) protocol specification. [https://a2a-protocol.org/latest/specification/](https://a2a-protocol.org/latest/specification/). Accessed December 16, 2026.
28. <a id="bib-rt1"></a>Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. [RT-1: Robotics transformer for real-world control at scale](https://arxiv.org/abs/2212.06817). *arXiv preprint arXiv:2212.06817*, 2022.
29. <a id="bib-pi0"></a>Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. [$\pi_0$: A vision-language-action flow model for general robot control](https://arxiv.org/abs/2410.24164). *arXiv preprint arXiv:2410.24164*, 2024.
30. <a id="bib-rlds"></a>Sabela Ramos, Sertan Girgin, Léonard Hussenot, Damien Vincent, Hanna Yakubovich, Daniel Toyama, Anita Gergely, Piotr Stanczyk, Raphael Marinier, Jeremiah Harmsen, et al. [RLDS: An ecosystem to generate, share and use datasets in reinforcement learning](https://arxiv.org/abs/2111.02767). *arXiv preprint arXiv:2111.02767*, 2021.
31. <a id="bib-x2real"></a>Lian Ruan, Jade Yang, Sherphylan Gao, Felix Gao, Kyson Liang, Galen Liu, Ligo Wu, Lane Jin, Guu Gu, Bevan Xie, et al. [X2Real: An eXtensive simulation benchmark for real-world generalist policies](https://arxiv.org/abs/2609.27449). *arXiv preprint arXiv:2609.27449*, 2026.
32. <a id="bib-pyrua"></a>Ruiyang Si, Jianxin Bi, Shunyu Yang, Rui Ni, Wenbo Huang, Qiang Wang, Shulong Jiang, Yintianrun Zhang, Feixiang Ruan, Kewei Zhang, et al. [Fewer tokens, better action: GPT-6 Astra robot agents with 14% higher success rate but 65% fewer tokens](https://arxiv.org/abs/2610.01939). *arXiv preprint arXiv:2610.01939*, 2026.
33. <a id="bib-saycan"></a>Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, et al. [Do as I can, not as I say: Grounding language in robotic affordances](https://arxiv.org/abs/2204.01691). *arXiv preprint arXiv:2204.01691*, 2022.
34. <a id="bib-voxposer"></a>Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. [VoxPoser: Composable 3D value maps for robotic manipulation with language models](https://proceedings.mlr.press/v229/huang23b.html). In *Proceedings of the 7th Conference on Robot Learning*, volume 229, pages 540–562. PMLR, 2023b.
35. <a id="bib-magma"></a>Jianwei Yang, Reuben Tan, Qianhui Wu, Ruijie Zheng, Baolin Peng, Yongyuan Liang, Yu Gu, Mu Cai, Seonghyeon Ye, Joel Jang, et al. [Magma: A foundation model for multimodal AI agents](https://doi.org/10.1109/CVPR52734.2025.01325). In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14203–14214, 2025.
36. <a id="bib-crossformer"></a>Ria Doshi, Homer Walke, Oier Mees, Sudeep Dasari, and Sergey Levine. [Scaling cross-embodied learning: One policy for manipulation, navigation, locomotion and aviation](https://arxiv.org/abs/2408.11812). *arXiv preprint arXiv:2408.11812*, 2024.
37. <a id="bib-hpt"></a>Lirui Wang, Xinlei Chen, Jialiang Zhao, and Kaiming He. [Scaling proprioceptive-visual learning with heterogeneous pre-trained transformers](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e0f393e7980a24fd12fa6f15adfa25fb-Abstract-Conference.html). In *Advances in Neural Information Processing Systems*, volume 37, pages 124420–124450, 2024.
38. <a id="bib-gemini-robotics-15"></a>Gemini Robotics Team, Abbas Abdolmaleki, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Ashwin Balakrishna, Nathan Batchelor, Alex Bewley, Jeff Bingham, et al. [Gemini Robotics 1.5: Pushing the frontier of generalist robots with advanced embodied reasoning, thinking, and motion transfer](https://arxiv.org/abs/2510.03342). *arXiv preprint arXiv:2510.03342*, 2025a.
39. <a id="bib-x-tokenizer"></a>Miracle Kang, Lights Shi, Lucy Liang, Roy Gan, Dongxiu Liu, Pushi Zhang, Sylas Chen, Shawn Qin, Yinan Zheng, Jinliang Zheng, et al. [X-Tokenizer: A multimodal action tokenizer for vision-language-action pretraining](https://arxiv.org/abs/2606.14752). *arXiv preprint arXiv:2606.14752*, 2026.
40. <a id="bib-ros2"></a>Steven Macenski, Tully Foote, Brian Gerkey, Chris Lalancette, and William Woodall. [Robot Operating System 2: Design, architecture, and uses in the wild](https://doi.org/10.1126/scirobotics.abm6074). *Science Robotics*, 7 (66): eabm6074, 2022.
41. <a id="bib-ros-actions"></a>Geoffrey Biggs, Jacob Perron, and Shane Loretz. Actions. [https://design.ros2.org/articles/actions.html](https://design.ros2.org/articles/actions.html), 2019.
42. <a id="bib-tf2"></a>ROS Project. tf2: ROS package overview. [https://index.ros.org/p/tf2/](https://index.ros.org/p/tf2/). Accessed December 16, 2026.
43. <a id="bib-mcp"></a>Model Context Protocol. Model Context Protocol specification. [https://modelcontextprotocol.io/specification/2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25), 2025.
44. <a id="bib-ros-mcp-server"></a>Robot MCP. ROS MCP Server. [https://github.com/robotmcp/ros-mcp-server](https://github.com/robotmcp/ros-mcp-server). Accessed December 16, 2026.
45. <a id="bib-skiros2"></a>Matthias Mayr, Francesco Rovida, and Volker Krueger. [SkiROS2: A skill-based robot control platform for ROS](https://doi.org/10.1109/IROS55552.2023.10342216). In *IEEE/RSJ International Conference on Intelligent Robots and Systems*, pages 6273–6280. IEEE, 2023.
46. <a id="bib-lerobot-robots"></a>Hugging Face. LeRobot documentation: Robots. [https://huggingface.co/docs/lerobot/en/api/robots](https://huggingface.co/docs/lerobot/en/api/robots). Accessed December 16, 2026.
47. <a id="bib-react"></a>Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. [ReAct: Synergizing reasoning and acting in language models](https://openreview.net/forum?id=WE_vluYUL-X). In *International Conference on Learning Representations*, 2023.
48. <a id="bib-search-r1"></a>Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, and Jiawei Han. [Search-R1: Training LLMs to reason and leverage search engines with reinforcement learning](https://proceedings.colm.cc/paper_files/paper/2025/hash/1377f76686d56439a2bd7a91859972f5-Abstract-Conference.html). In *Conference on Language Modeling*, 2025.
49. <a id="bib-pi-mono"></a>Mario Zechner. Pi: AI agent toolkit. [https://github.com/earendil-works/pi](https://github.com/earendil-works/pi), 2026.
50. <a id="bib-harness-engineering"></a>Ryan Lopopolo. Harness engineering: Leveraging Codex in an agent-first world. [https://openai.com/index/harness-engineering](https://openai.com/index/harness-engineering), 2026.
51. <a id="bib-anthropic-harness"></a>Prithvi Rajasekaran. Harness design for long-running application development. [https://www.anthropic.com/research/harness-design-long-running-apps](https://www.anthropic.com/research/harness-design-long-running-apps), 2026.
52. <a id="bib-model-harness-fit"></a>Yixuan Li, Yiyun Zhou, Yao Long Teng, Fuchao Yang, Yanchen Deng, Zhiyi Lyu, Xuyu Dong, Feng Chen, and Bo An. [Finding the right fit: Model-harness interactions across agent tasks](https://arxiv.org/abs/2610.00917). *arXiv preprint arXiv:2610.00917*, 2026a.
53. <a id="bib-thea"></a>Qi Wang, Tianyi Wang, Chengyang Li, Shikun Ban, Yurun Chen, Yizhong Ge, Jason Qin, Chengtai Li, and Wentao Zhu. [Towards the harness of embodied agents](https://arxiv.org/abs/2608.11246). *arXiv preprint arXiv:2608.11246*, 2026a.
54. <a id="bib-openrua"></a>Zhaoyang Chu, Earl T. Barr, Claire Le Goues, Peter O'Hearn, Mark Harman, Federica Sarro, and He Ye. [OpenRUA: Robot-use agents are zero-shot visuomotor policies](https://arxiv.org/abs/2610.02459). *arXiv preprint arXiv:2610.02459*, 2026.
55. <a id="bib-roboharness-code"></a>Bince Qu, Xiyan Jiang, Zheng Liu, Wei Chen, and Bo Zhang. [RoboHarness: Minimal coding harness, general robot agents](https://arxiv.org/abs/2610.14018). *arXiv preprint arXiv:2610.14018*, 2026.
56. <a id="bib-x-harness"></a>Yuxiang Lai, Jike Zhong, Yu-Jhe Li, Lan Wang, Chengzhi Liu, Youbao Tang, Ming Li, Xi Xiao, Wei-Lun Chao, Konstantinos Psounis, et al. [Toward agentic robotics: A large-scale study of harness design for robot-use agents](https://arxiv.org/abs/2611.34778). *arXiv preprint arXiv:2611.34778*, 2026.
57. <a id="bib-regenharness"></a>Kailin Wang, Haoxiang Jie, Yaoyuan Yan, Zhiyou Heng, and Zhaosong Li. [RegenHarness: A robot agent harness with evidence-gated recursive self-improvement](https://arxiv.org/abs/2609.27612). *arXiv preprint arXiv:2609.27612*, 2026b.
58. <a id="bib-dynaharness"></a>Haoyuan Deng, Jiebin Liu, Tengxiao Zhang, Langning Yan, Hongye Cao, and Ziwei Wang. [DynaHarness: A dynamic physical harness for self-evolving robot agents](https://arxiv.org/abs/2609.40306). *arXiv preprint arXiv:2609.40306*, 2026.
59. <a id="bib-roboharness-mem"></a>Jinbang Huang, Zhiyuan Li, Yuanzhao Hu, Ran Qi, Yixin Xiao, Mark Coates, Tongtong Cao, Zhanguang Zhang, and Yingxue Zhang. [RoboHarness: Memory-driven orchestration of heterogeneous robot policies for long-horizon planning](https://arxiv.org/abs/2607.18060). *arXiv preprint arXiv:2607.18060*, 2026.
60. <a id="bib-robobridge-mod"></a>Sihyung Yoon, Minjong Yoo, Sanghyun Ahn, Seojeong Choi, and Honguk Woo. [RoboBRIDGE: A modular framework for bridging policies to robust real-world robotic agents](https://arxiv.org/abs/2607.27881). *arXiv preprint arXiv:2607.27881*, 2026.
61. <a id="bib-harness-governance"></a>Xue Qin, Simin Luan, John See, Zeyd Boukhers, Cong Yang, and Zhijun Li. [Harnessing embodied agents: Runtime governance for policy-constrained execution](https://arxiv.org/abs/2604.07833). *arXiv preprint arXiv:2604.07833*, 2026.
62. <a id="bib-leap"></a>Weichen Fan, Kairui Hu, Haiwen Diao, Siyuan Hu, Ziyi Wang, Ziqi Huang, and Ziwei Liu. [LEAP: Lean as policy for verifiable robot control](https://arxiv.org/abs/2611.36564). *arXiv preprint arXiv:2611.36564*, 2026.
63. <a id="bib-diffusion-policy"></a>Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. [Diffusion Policy: Visuomotor policy learning via action diffusion](https://arxiv.org/abs/2303.04137). *arXiv preprint arXiv:2303.04137*, 2023.
64. <a id="bib-act"></a>Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. [Learning fine-grained bimanual manipulation with low-cost hardware](https://arxiv.org/abs/2304.13705). *arXiv preprint arXiv:2304.13705*, 2023.
65. <a id="bib-octo"></a>Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, et al. [Octo: An open-source generalist robot policy](https://arxiv.org/abs/2405.12213). *arXiv preprint arXiv:2405.12213*, 2024.
66. <a id="bib-rdt1b"></a>Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. [RDT-1B: A diffusion foundation model for bimanual manipulation](https://arxiv.org/abs/2410.07864). *arXiv preprint arXiv:2410.07864*, 2024.
67. <a id="bib-groot"></a>NVIDIA, Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi "Jim" Fan, Yu Fang, Dieter Fox, Fengyuan Hu, et al. [GR00T N1: An open foundation model for generalist humanoid robots](https://arxiv.org/abs/2503.14734). *arXiv preprint arXiv:2503.14734*, 2025.
68. <a id="bib-gemini-robotics"></a>Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. [Gemini Robotics: Bringing AI into the physical world](https://arxiv.org/abs/2503.20020). *arXiv preprint arXiv:2503.20020*, 2025b.
69. <a id="bib-wall-oss"></a>Andy Zhai, Brae Liu, Bruno Fang, Chalse Cai, Ellie Ma, Ethan Yin, Hao Wang, Hugo Zhou, James Wang, Lights Shi, et al. [Igniting VLMs toward the embodied space](https://arxiv.org/abs/2509.11766). *arXiv preprint arXiv:2509.11766*, 2025.
70. <a id="bib-ecot"></a>Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. [Robotic control via embodied chain-of-thought reasoning](https://arxiv.org/abs/2407.08693). *arXiv preprint arXiv:2407.08693*, 2024.
71. <a id="bib-molmoact"></a>Jason Lee, Jiafei Duan, Haoquan Fang, Yuquan Deng, Shuo Liu, Boyang Li, Bohan Fang, Jieyu Zhang, Yi Ru Wang, Sangho Lee, et al. [MolmoAct: Action reasoning models that can reason in space](https://arxiv.org/abs/2508.07917). *arXiv preprint arXiv:2508.07917*, 2025.
72. <a id="bib-robobrain-25"></a>Huajie Tan, Enshen Zhou, Zhiyu Li, Yijie Xu, Yuheng Ji, Xiansheng Chen, Cheng Chi, Pengwei Wang, Huizhu Jia, Yulong Ao, et al. [RoboBrain 2.5: Depth in sight, time in mind](https://arxiv.org/abs/2601.14352). *arXiv preprint arXiv:2601.14352*, 2026.
73. <a id="bib-worldvla"></a>Jun Cen, Chaohui Yu, Hangjie Yuan, Yuming Jiang, Siteng Huang, Jiayan Guo, Xin Li, Yibing Song, Hao Luo, Fan Wang, et al. [WorldVLA: Towards autoregressive action world model](https://arxiv.org/abs/2506.21539). *arXiv preprint arXiv:2506.21539*, 2025.
74. <a id="bib-wall-wm"></a>Shalfun Li, Victor Yao, Charles Yang, Truth Qu, Regis Cheng, Ryan Yu, Howard Lu, Newton Von, Vincent Chen, Yohann Tang, et al. [WALL-WM: Carving world action modeling at the event joints](https://arxiv.org/abs/2606.01955). *arXiv preprint arXiv:2606.01955*, 2026b.
75. <a id="bib-x-planner"></a>Howard Lu, Shalfun Li, Porter Pan, Cris, Lumen, Cyril, Eric Hu, Lily Li, Maeve Zhang, Rain Sun, et al. [X-Planner: Event-structured task planning for embodied intelligence](https://arxiv.org/abs/2609.25187). *arXiv preprint arXiv:2609.25187*, 2026.
76. <a id="bib-hirt"></a>Jianke Zhang, Yanjiang Guo, Xiaoyu Chen, Yen-Jen Wang, Yucheng Hu, Chengming Shi, and Jianyu Chen. [HiRT: Enhancing robotic control with hierarchical robot transformers](https://arxiv.org/abs/2410.05273). *arXiv preprint arXiv:2410.05273*, 2024.
77. <a id="bib-rtc"></a>Kevin Black, Manuel Y. Galliker, and Sergey Levine. [Real-time execution of action chunking flow policies](https://arxiv.org/abs/2506.07339). *arXiv preprint arXiv:2506.07339*, 2025.
78. <a id="bib-helix"></a>Figure AI. Helix: A vision-language-action model for generalist humanoid control. [https://www.figure.ai/news/helix](https://www.figure.ai/news/helix), 2025.
79. <a id="bib-helix-02"></a>Figure AI. Introducing Helix 02: Full-body autonomy. [https://www.figure.ai/news/helix-02](https://www.figure.ai/news/helix-02), 2026.
80. <a id="bib-hi-robot"></a>Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. [Hi Robot: Open-ended instruction following with hierarchical vision-language-action models](https://arxiv.org/abs/2502.19417). *arXiv preprint arXiv:2502.19417*, 2025.
81. <a id="bib-hi-vla"></a>Jiaheng Hu, Mohit Shridhar, Caden Lu, Dhruv Shah, Hao-Tien Lewis Chiang, Jie Tan, and Annie Xie. [What matters in orchestrating robot policies: A systematic study of hierarchical VLA agents](https://arxiv.org/abs/2606.10267). *arXiv preprint arXiv:2606.10267*, 2026.
82. <a id="bib-rl4vla"></a>Jijia Liu, Feng Gao, Bingwen Wei, Xinlei Chen, Qingmin Liao, Yi Wu, Chao Yu, and Yu Wang. [What can RL bring to VLA generalization? An empirical study](https://arxiv.org/abs/2505.19789). *arXiv preprint arXiv:2505.19789*, 2025.
83. <a id="bib-simplevla-rl"></a>Haozhan Li, Yuxin Zuo, Jiale Yu, Yuhao Zhang, Zhaohui Yang, Kaiyan Zhang, Xuekai Zhu, Yuchen Zhang, Tianxing Chen, Ganqu Cui, et al. [SimpleVLA-RL: Scaling VLA training via reinforcement learning](https://arxiv.org/abs/2509.09674). *arXiv preprint arXiv:2509.09674*, 2025.
84. <a id="bib-autort"></a>Michael Ahn, Debidatta Dwibedi, Chelsea Finn, Montse Gonzalez Arenas, Keerthana Gopalakrishnan, Karol Hausman, Brian Ichter, Alex Irpan, Nikhil Joshi, Ryan Julian, et al. [AutoRT: Embodied foundation models for large scale orchestration of robotic agents](https://arxiv.org/abs/2401.12963). *arXiv preprint arXiv:2401.12963*, 2024.
85. <a id="bib-robovqa"></a>Pierre Sermanet, Tianli Ding, Jeffrey Zhao, Fei Xia, Debidatta Dwibedi, Keerthana Gopalakrishnan, Christine Chan, Gabriel Dulac-Arnold, Sharath Maddineni, Nikhil J Joshi, et al. [RoboVQA: Multimodal long-horizon reasoning for robotics](https://doi.org/10.1109/ICRA57147.2024.10610216). In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 645–652. IEEE, 2024.
86. <a id="bib-host"></a>Guangyan Chen, Meiling Wang, Te Cui, Zichen Zhou, Qi Shao, Shalfun Li, Hang Su, Roy Gan, Hao Wang, Mengyin Fu, et al. [HOST: Robots acquire manipulation skills in seconds from a single human video](https://arxiv.org/abs/2607.20033). *arXiv preprint arXiv:2607.20033*, 2026b.
87. <a id="bib-wall-ss"></a>Maeve Zhang, Rain Sun, Xiang Wang, Cyril Zhang, Shalfun Li, Meng Cao, Howard Lu, Ethan Chen, Harry Jhou, KZ Zheng, et al. [WALL-SS: Scaling long-horizon world models via next-scale autoregression](https://arxiv.org/abs/2608.26239). *arXiv preprint arXiv:2608.26239*, 2026b.
