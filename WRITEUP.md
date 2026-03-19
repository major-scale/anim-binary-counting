# A World Model That Learned Perfect Binary Arithmetic

## What We Did and Why

DreamerV3 is a world model. It watches what happens, builds an internal model of the world, and uses that model to predict what comes next. At its core is an RSSM (Recurrent State-Space Model) -- a 512-dimensional GRU that maintains a compressed belief about the state of the world, updated each timestep by new observations.

We wanted to know: if a world model watches a simple, deterministic mathematical process, does it learn the actual algorithm -- or just a statistical approximation?

To find out, we built a binary counting environment. A bot walks along a row of 4 columns, and each complete lap increments a 4-bit binary counter by 1. Each column is either occupied (1) or empty (0), representing one bit. As the counter increments, carry propagation ripples visibly through the columns -- the same ripple carry used in the simplest digital circuits. The number 3 (0011) becomes 4 (0100) through a cascade: bit 0 clears, bit 1 clears, bit 2 sets, one per timestep. The "carry depth" is the number of bits that must change -- depth 2 for 3->4 (two bits clear, then one sets), depth 3 for 7->8 (three bits clear, then one sets).

The key design choice: carries propagate *visibly*, one bit per timestep. If all bits flipped simultaneously, the model could memorize "3 becomes 4." Because the carries ripple across multiple frames, the model has to predict every intermediate step -- which forces it to learn the actual carry propagation algorithm rather than a lookup table.

The model was a passive observer. We disabled the DreamerV3 policy entirely -- the model received a fixed null action at every step, making it a pure observer with no reward signal, just next-frame prediction. The observation is a 72-dimensional vector encoding the visual state of the columns and bot position. ~12M parameters watching a 4-bit counter cycle through 16 states (0 through 15). Deliberately simple. The simplicity is the point -- it lets us analyze everything exhaustively.

Training used default DreamerV3 hyperparameters (Adam optimizer) for 500K steps on a single GPU, taking approximately 4 hours. See `code/README.md` for reproduction details.

---

## The Model Learned Perfect Binary Arithmetic

Four orthogonal bit-flip axes emerge in the 512-dimensional hidden state. We found these using linear probes -- simple classifiers trained to predict each bit value from the hidden state. Each axis cleanly encodes one bit position, with a participation ratio of 152:1 (meaning the probe weight is concentrated in ~3 dimensions out of 512, not spread evenly). The mutual information between bit axes is essentially zero (Jaccard overlap of top-contributing dimensions = 0.000). Five PCA components capture 90% of the variance -- close to the theoretical minimum for encoding 4 independent bits plus cascade dynamics.

When we let the model "imagine" forward -- running its learned dynamics from the hidden state without feeding in any observations -- it reproduced correct carry cascades at 1.03-1.07x physical speed across all cascade depths. Not approximately correct -- exactly correct, with every intermediate bit flip in the right order at the right time.

But the real test was ablation. (Note: all results in this writeup survive a random-baseline control detailed in the Validation section below. Metrics that don't survive -- including standard probe R-squared -- are excluded.)

### The ablation result

We removed observations entirely during carry cascades and asked: does the model still compute correctly?

| Condition | 3->4 (depth 2) | 7->8 (depth 3) | 11->12 (depth 2) |
|:----------|:-:|:-:|:-:|
| Full observation | 100% (20/20) | 100% (20/20) | 100% (20/20) |
| Ablated at midpoint | 100% (20/20) | 100% (20/20) | 100% (20/20) |
| Ablated at onset | 100% (20/20) | 100% (20/20) | 100% (20/20) |
| Ablated 3 steps early | 100% (20/20) | 100% (20/20) | 100% (20/20) |
| Ablated during settling | 100% (20/20) | 100% (20/20) | 100% (20/20) |

*Table 1: Cascade completion under observation ablation. All 15 conditions show perfect completion across 20 episodes.*

100%. Every condition. Every episode. Every transition.

The model executes the carry cascade from internal dynamics alone. To confirm this requires *learned* dynamics (not just temporal smoothing), we tested an Echo State Network with the same architecture but random, untrained weights. The ESN achieved excellent probe accuracy (0.988) -- a random GRU preserves enough observation structure for probes to decode current bit states. But the ESN's imagination failed within 2 steps. Probing and predicting are fundamentally different capabilities. Only trained dynamics produce the carry cascade.

**An important caveat on what "perfect" means here.** Binary counting with 4 bits is a trivially simple algorithm -- 16 states, deterministic transitions, no branching or conditionals. The CLRS Algorithmic Reasoning Benchmark (Velickovic et al., 2022) tests 30 algorithms including sorting, shortest paths, and graph search -- problems of incomparably greater complexity where no method achieves 100% OOD accuracy despite explicit step-by-step supervision. We are not claiming our result is comparable. A 4-bit counter is to CLRS what adding single digits is to calculus.

What we think *is* interesting: the model achieves perfect accuracy on this simple task through *observation alone*, without any algorithmic supervision, and continues to execute correctly when observations are removed entirely. The question isn't "can neural networks learn hard algorithms?" (our task doesn't address that).

**The question is: what does the learned computation look like when a world model *does* achieve perfection?**

The mechanistic findings (dual strategies, staging workspace, ENA dynamics) are what we think this work contributes, not the accuracy number itself.

---

## What Others Have Done -- And What's Different Here

Several systems solve harder problems or demonstrate more impressive capabilities than ours. We want to be clear about where this work sits -- and honest that many of these systems tackle far more complex algorithms than a 4-bit counter.

**Cellular automata -- the closest structural analog.** Gilpin (2019) trained CNNs on 2,560 cellular automata rules (including Game of Life) and achieved 100% test accuracy after rounding to binary. But this was single-step prediction only (state_t to state_{t+1}), with no open-loop rollout -- and the task has only 512 possible 3x3 input configurations, so 100% accuracy is structurally expected with sufficient training data rather than evidence of algorithmic learning.

More impressively, a transformer trained on Conway's Game of Life achieved perfect prediction over 100 consecutive autonomous steps on 10,000 random grids -- one million state transitions with zero error. Mechanistic analysis confirmed it learned a 3x3 averaging operation (neighbor counting). This is the closest result to ours: perfect accuracy, open-loop verification, mechanistic confirmation. The key difference: it trains on curated state pairs (ground-truth binary grids as direct input), not on pixel-level observations within a world model loop.

LifeGPT (Berkovich & Buehler, 2024) tested autoregressive rollouts up to 250 steps on Game of Life but found that a single incorrectly predicted cell propagates catastrophically -- it does *not* achieve perfect open-loop execution.

**Algorithmic reasoning -- the supervised pathway.** Grokking on modular arithmetic (Nanda et al., 2023) produced a transformer that learns a clean Fourier-based algorithm for modular addition with 100% accuracy on a finite test set, with complete mechanistic reverse-engineering. But it trains on explicit input-output pairs, not temporal observation -- no world model, no sequential intermediate states.

Zhou et al. (2024, "ABC method") achieved 100% accuracy on addition up to 60 digits with genuine length generalization. But again, supervised I/O pairs with engineered attention biasing.

**Observation-based learning -- the perception pathway.** Othello-GPT (Li et al., 2023) learns from game transcripts -- genuine observation, no reward signal -- and develops an emergent board representation verified by causal intervention. The closest match to our learning modality. But it achieves ~99.99%, not 100%, and deeper analysis (Lin et al., 2024) found it uses a "bag of heuristics" rather than a compact general algorithm.

**Where our work sits.** The systems above solve harder problems than ours. We don't claim to advance the state of the art in algorithmic reasoning -- a 4-bit counter is not a challenging algorithm. What we offer is a specific combination of properties -- visual observation, world model, latent prediction, 100% accuracy, autonomous verification -- that enables a kind of mechanistic analysis not possible in the systems above. The mechanistic findings (dual dynamical strategies, staging workspace, ENA dynamics, architectural decomposition) are the contribution, enabled by the simplicity of the task rather than despite it.

---

## Two Strategies for One Computation

We wanted to understand *how* the model computes carry cascades. The standard tool is the Jacobian -- at each timestep, ask "if I nudge the hidden state slightly, what happens next?" The spectral radius (rho) tells you whether the system is amplifying perturbations (rho > 1) or contracting them (rho < 1).

### Mode A: The eigenvalue spike

For the 3->4 transition (a depth-2 cascade: two bits flip), the Jacobian tells a clear story. At the moment of transition, rho spikes to 1.127 -- the system is actively amplifying in a specific direction. That direction aligns with the next bit to flip (cosine similarity = 0.63). The gates open sequentially, from least significant bit to most significant bit, like a textbook ripple carry adder. You can watch this computation happen through the Jacobian, step by step.

### The mystery

The 7->8 transition should be the most dramatic computation the model performs. All four bits flip in a depth-3 cascade (0111 -> 1000). But the Jacobian says: rho = 1.001. Essentially neutral. Nothing interesting happening. Every step looks calm.

But we *know* the computation happens -- imagination rollouts prove it. The model correctly predicts the full 10-step carry cascade from internal dynamics alone. Something is computing. The standard analysis tool is blind to it.

### The resolution: Mode B -- non-normal transient growth

We borrowed a tool from fluid dynamics, where oceanographers face the same problem: calm-looking water hiding invisible currents. Finite-Time Lyapunov Exponents (FTLEs) measure cumulative amplification: instead of asking "what happens in one step?" we ask "what happens over 10 steps?" Multiply the per-step Jacobians together and measure the total stretching.

Result: sigma = 1.286. Almost as much total amplification as Mode A's 1.383 (measured by the same FTLE method on the simpler 3->4 cascade, where the per-step eigenvalues already told the story). Per-step near-unity, cumulatively amplifying. We call this **Mode B**: a computation strategy that achieves amplification through non-normal transient growth -- successive Jacobians that are each near-neutral but not aligned with each other, so perturbations get stretched across steps even though no individual step amplifies them significantly. The computation is real but invisible to standard per-step eigenvalue analysis.

The table below includes a third transition: 11->12, which we call Mode A' because it's also depth-2 (like 3->4) and uses the same eigenvalue-spike strategy, but occurs later in the counting cycle. It serves as a within-strategy replication.

| | Mode A (3->4) | Mode A' (11->12) | Mode B (7->8) |
|:--|:-:|:-:|:-:|
| Per-step rho | 1.127 +/- 0.034 | 1.103 +/- 0.019 | 1.001 +/- 0.009 |
| Cumulative sigma | 1.383 +/- 0.153 | 1.266 +/- 0.019 | 1.286 +/- 0.037 |
| sigma/rho ratio | 1.226 | 1.147 | **1.284** |

*Table 2: Per-step spectral radius vs. cumulative FTLE across carry cascade windows (20 episodes per transition, mean +/- std). Mode A and A' both show eigenvalue spikes (rho > 1.1); Mode B achieves comparable cumulative amplification from near-unity per-step eigenvalues via non-normal transient growth.*

An analogy may help. Think of each count value (3, 4, 5, ...) as a valley in a landscape, with the hidden state as a ball sitting in one of them. The walls between valleys are what keep the ball in place -- they represent the dynamical stability of each count state. A carry cascade is the ball moving from one valley to the next.

Mode A lowers the wall: rho spikes above 1.0, the current valley becomes unstable, and the ball rolls to the next one. You can see this happening in the eigenvalues -- a visible, dramatic event. Mode B does something subtler: it tilts and warps the landscape slightly at each step, never lowering any wall, but the cumulative effect of many small tilts nudges the ball into the next valley. No single step looks unstable, but the ball moves anyway.

A single trained network uses two qualitatively different computational strategies depending on input complexity. Standard eigenvalue analysis -- the default tool for RNN dynamics -- is completely blind to the harder computation.

---

## The Invisible Workspace

During carry cascades, we tracked what actually changes in the hidden state (delta_h = h_t - h_{t-1}) and projected it onto the four bit-probe directions -- the weight vectors from the linear classifiers trained to decode each bit. Only 20-24% of the state change projects onto these interpretable bit dimensions. The other ~80% happens in directions that no bit-probe can see.

This isn't random noise. PCA on the probe-null component reveals a structured, low-dimensional workspace:

- 6 principal components capture 80% of the probe-null variance -- it's a 6-dimensional workspace, not a 500-dimensional mess
- PC1 (34% of variance) tracks "cascade intensity" -- how active the cascade currently is
- Cross-episode consistency ranges from 0.92 to 0.98 -- the model uses the *same* workspace every time
- Mode A and Mode B use partially different staging dimensions (overlap 0.41-0.47 between modes vs. 0.60 within Mode A variants)
- Phase portraits show stereotyped loop trajectories: a consistent choreography through the workspace

Think of it like a pianist. The output is keys going up and down -- the bit flips, the 20% you can see with probes. But the pianist's hands do enormous intermediate repositioning that never directly presses a key. Linear probes watch the keys. They see the music. They completely miss the mechanism.

This parallels a well-known finding in motor neuroscience. Motor cortex faces the same problem: compute movement plans without causing premature muscle twitching. The solution (Kaufman et al. 2014): compute in "output-null" dimensions invisible to the muscles. The GRU independently discovered the same solution -- compute in "probe-null" dimensions invisible to the bit readout. Not just an analogy. The same functional logic, discovered independently by gradient descent.

For interpretability research, this is a warning. Standard practice is to train probes on task-relevant features -- "where is the count stored?" -- and that finds where answers are *stored*. But it misses where answers are *computed*. If ~80% of computation happens in probe-null space in this system, it raises the question of whether similar blind spots exist in other trained networks -- though we have no evidence yet that this generalizes.

---

## The Model Doesn't Need to Watch

The ablation result in Table 1 is striking enough, but the full picture is more interesting.

### All staging computation is autonomous

Under ablation, the six staging PCs (the principal components of the probe-null workspace described above) show correlations of r > 0.95 with the full-observation condition. The staging-space computation isn't just "approximately the same" without observations -- it's *identical*. All 54 conditions tested (3 transitions x 3 ablation types x 6 PCs) qualify as autonomous (r > 0.7), with most above 0.97.

### The priming window

We pushed the ablation earlier and earlier: remove observations at t-10, t-15, t-20, ... t-50 before the transition. When does the cascade break?

| Offset | 3->4 (Mode A) | 7->8 (Mode B) | 11->12 (Mode A') |
|:-:|:-:|:-:|:-:|
| -50 | 60% | 65% | 45% |
| -40 | 85% | **100%** | 30% |
| -30 | 80% | 100% | 85% |
| -25 | 85% | 100% | **100%** |
| -20 | 90% | 100% | 100% |
| -15 | **100%** | 100% | 100% |
| -10 | 100% | 100% | 100% |

*Table 3: Cascade completion rate when observations are removed at various offsets before the transition. The cascade commits 15-40 steps before the transition observation arrives.*

Mode A commits at ~15 steps before the transition, with a gradual ramp from 60% to 100%. Mode B commits at ~40 steps -- earlier, and sharply, like a step function. Mode A' falls in between at ~25 steps, though with an anomalous dip to 30% at t-40 (lower than Mode A's 85% at the same offset, despite both being depth-2 cascades). We suspect this reflects Mode A's position in the counting cycle -- the 11->12 transition occurs after more accumulated drift, making long-horizon ablation less reliable.

The cascade commits to firing *before the triggering observation arrives*. By the time the bits actually flip, the computation is already done in the staging workspace. The transition observation is confirmatory, not causative.

### Nothing can derail a committed cascade

At the transition step itself, we tried everything:

- Perturbed the hidden state along the transit direction (all amplitudes): **100%**
- Perturbed perpendicular to transit (all amplitudes): **100%**
- Replaced the transition observation entirely with a stale one: **100%**

By the transition step, the cascade is locked in. No perturbation, no observation manipulation, nothing we tried could stop it.

### Ghost points reveal the preparation phase

Before each cascade, the hidden state decelerates -- the norm of delta_h reaches a minimum, as if approaching a fixed point that isn't quite there. In dynamical systems theory, these are called "ghost points": remnants of destroyed fixed points that still create slow-flow regions in state space. The trajectory slows down, pauses briefly, then accelerates into the cascade. These ghost points reveal how the two modes prepare differently:

| Transition | Mode | Ghost Timing | Slowdown | Dwell |
|:-:|:-:|:-:|:-:|:-:|
| 3->4 | A | t = -10 | 57% | 19 steps |
| 7->8 | B | t = -8 | 12% | 15 steps |
| 11->12 | A' | t = -10 | 55% | 19 steps |

*Table 4: Ghost point characteristics. Mode A passes through a deep ghost point (near-fixed-point remnant, 57% slowdown) consistent with its eigenvalue-based mechanism. Mode B's shallow ghost (12% slowdown) is consistent with non-normal growth -- no spectral bottleneck needed.*

The depth-speed anti-correlation across all 14 transitions is r = -0.808 (p < 0.0001): deeper cascades have smoother speed profiles. And 93-97% of the motion during cascades happens in the staging (probe-null) dimensions, confirming that the invisible workspace carries the dynamics.

This fits the framework of an **excitable network attractor** (ENA): count states are stable attractors, and the cascade is a committed, all-or-nothing trajectory between them -- like a neuron firing. Once the system enters the trajectory groove, it runs to completion autonomously. Ashwin & Postlethwaite (2016, 2018) proved that ENAs can embed arbitrary finite-state machines, making this a computationally universal architecture class.

There's a paradox here. The model can execute a perfect 10-step carry cascade without any observations. But without observations for ~50 steps, it drifts off the counting manifold (the region of hidden-state space where count values are represented) entirely, converging to a metastable trapping region -- a state the model gets stuck in, approximately 6.4-6.5 Euclidean distance units from any count-state centroid. Short-term autonomy coexists with long-term fragility. The model invested more dynamical precision in transitions than in states -- which makes sense from a prediction-loss perspective, since getting a transition wrong produces a burst of error across multiple frames.

---

## The Architecture Provides, Training Sculpts

We ran the full FTLE pipeline on randomly initialized (untrained) GRUs. Same architecture, same observations, same analysis. No training at all.

The surprise: the sigma/rho ratio at transitions was statistically **indistinguishable** between trained and untrained models (Mann-Whitney U = 554, p = 1.0, Cohen's d = -0.74).

Non-normal transient amplification -- the mechanism that makes Mode B work -- is architectural. The GRU provides it for free. Any GRU, regardless of training, will show this kind of amplification because of the mathematical structure of gated recurrent units.

What *is* learned:

| Property | Trained | Untrained | Learned? |
|:---------|:-:|:-:|:-:|
| sigma/rho at transitions | 1.219 | 1.281 | No (architectural) |
| Mode A eigenvalue spike (rho) | 1.127 | 0.989 | **Yes** |
| Non-transition sigma/rho | 1.47 | 1.29 | **Yes** (spring-loading) |
| A-vs-B mode gap | 0.248 | 0.013 | **Yes** (two modes) |
| Bit axes, cascades, accuracy | Yes | No | **Yes** (everything functional) |

*Table 5: Trained vs. untrained RSSM dynamics (20 trained episodes, 12 untrained episodes). sigma/rho at transitions is the mean across all three carry transitions (3->4, 7->8, 11->12); Mode A eigenvalue spike is from the 3->4 transition. Non-normal amplification capacity is architectural; training adds eigenvalue spikes, anticipatory preparation, and mode differentiation.*

The analogy: the GRU architecture is the instrument. Training learns to play it. The GRU provides a rich dynamical substrate -- controllable non-normal amplification in 512 dimensions. Training sculpts this into specific computations: eigenvalue bursts where needed (Mode A), leveraging free architectural amplification where sufficient (Mode B), aligning amplification directions with task-relevant axes, and building attractor landscapes for count states.

There's an information-theoretic twist here. Mode B -- the complex, depth-3 cascade -- uses the *free* architectural amplification at zero parameter cost. Mode A -- the simpler, depth-2 cascade -- *adds* learned eigenvalue bursts, spending parameter budget. The hard computation gets the cheap solution; the easy computation gets the expensive one. Counterintuitive, but it makes sense: Mode B doesn't need to modify the eigenvalue spectrum because the architectural non-normal growth is already sufficient for its computation. Mode A's simpler cascade can be handled by a more direct (and more expensive) eigenvalue-based strategy.

For interpretability, this is a methodological caution. Any study attributing non-normal dynamics to training needs an untrained baseline -- otherwise you're measuring architecture, not learning. This parallels Adebayo et al. (2018), who showed saliency maps can work on randomly initialized networks. The interesting question isn't "does this network show non-normal dynamics?" (any GRU does). It's "how has training organized the architectural dynamics for task-specific computation?"

---

## Validation: What Survives the Random Baseline

Before claiming any result, we checked: does an untrained RSSM with random weights produce the same measurements?

The answer was sobering. Standard linear probe R-squared was **0.977** for the random model, vs. 1.000 for the trained model. Per-bit probe accuracy: 99-99.9% for random. Carry probe: 98% for random. These metrics are *contaminated* -- a random GRU preserves enough observation structure through temporal smoothing that probes can decode nearly anything.

| Metric | Trained | Random (3 seeds) | Survives? |
|:-------|:-:|:-:|:-:|
| Probe R-squared | 1.000 | 0.977 +/- 0.002 | No |
| Per-bit accuracy | 100% | 99.0-99.9% | No |
| **Exact count accuracy** | **100%** | **58.7 +/- 1.6%** | **Yes (+41pp)** |
| **Hamming RSA** | **0.558** | **0.337 +/- 0.007** | **Yes (+0.22)** |
| **Probe SNR** | **6,347** | **45 +/- 3** | **Yes (140x)** |

*Table 6: Three-tier random baseline. Hamming RSA = representational similarity analysis using Hamming distance (does the geometry of the hidden state reflect the bit-flip distance between count values?). Probe SNR = signal-to-noise ratio of probe weights (how concentrated is the decoding signal?). Only these three metrics differentiate trained from random.*

The lesson: probe R-squared is not evidence of learning. A GRU is a nonlinear temporal filter that preserves observation information regardless of training. Only metrics that require *computation* (exact accuracy, geometric organization, signal concentration) survive the random baseline.

All results in this writeup are reported only if they survive this control.

---

## Why We Think This Works -- And Why It May Have Gone Unnoticed

### Why we think it works

The environment is deterministic. Every count-7-to-8 transition produces the same sequence of intermediate states. The prediction objective demands fidelity to the *process*, not just the outcome -- each intermediate carry step is a separate prediction target that contributes to the loss. Given a deterministic process, sufficient model capacity, and enough training, we believe the model is strongly pushed toward converging to the generating algorithm: the shortest description of the data is the algorithm itself.

The physical structure of the environment imprints the algorithmic structure onto the learned dynamics. The carries are physically visible. The timing is deterministic. The model is strongly pushed toward learning the carry cascade, because that's what minimizes prediction error.

One thing we find interesting: the model couldn't learn a lookup table because the environment showed the carry cascade unfolding over multiple frames. Every intermediate step was a separate prediction target. This meant the model had to predict not just *what* happens (7 becomes 8) but *how* it happens (which bit flips first, which flips next, when the carry stops). We wonder whether this is a general principle -- that physically instantiating an algorithm creates richer training signal than presenting it as a static input-output mapping. If so, it suggests a design principle for future experiments: build environments where the mathematical process unfolds visibly over time, and the prediction objective will naturally push the model toward learning the algorithm rather than memorizing the mapping. We're calling this intuition "algorithmic surface area" -- how much an algorithm reveals about itself when it runs. We don't know yet whether this is a useful concept or just a restatement of things the field already knows in different language. We'd welcome feedback on whether this framing resonates or whether we're reinventing the wheel.

### Why this may have gone unnoticed

This question sits in the gap between research communities -- or possibly someone has done similar work that we haven't found:

- The RL community typically studies benchmark performance rather than algorithmic fidelity of world models
- The mechanistic interpretability community focuses mostly on transformers -- RSSMs are understudied
- Building a bespoke environment for a 4-bit counter doesn't serve standard RL research goals
- "Did this world model learn the actual algorithm?" isn't a question either field typically asks

### The Anima thesis

This experiment is part of a broader research program: build physically realistic environments for mathematical concepts, train world models to observe them, investigate what the models learn. The binary counter is the first and simplest test case.

The result is consistent with a core design principle: *physical structure of the environment shapes mathematical structure of the learned representation.* If the environment makes carries visible, the model learns carries. If you hide them (instantaneous transitions), the model presumably learns a lookup table instead (see Open Question #1).

If this works for counting, it should work for addition, comparison, place value, and beyond. Each new environment tests whether the principle generalizes.

---

## Limitations -- What We Don't Know Yet

**Single seed.** All results come from one trained model. Multi-seed replication is needed before any of these findings should be considered robust.

**Single task.** Binary counting is the simplest nontrivial arithmetic. We don't know if the mechanistic findings (dual modes, staging workspace, ENA structure) generalize to other mathematical operations.

**Small state space.** 16 states. A skeptic can reasonably argue sophisticated memorization -- and with only 16 states, this concern is hard to dismiss on mechanistic grounds alone. The 5-bit experiment (32 states, deeper cascades) is the most important near-term test. We acknowledge that "learning the algorithm" and "memorizing all 16 transitions with correct intermediate dynamics" may be indistinguishable at this scale.

**One architecture.** GRU-based RSSM only. Would a transformer world model learn different computational strategies? Would an SSM? We genuinely don't know.

**The staging workspace needs deeper investigation.** We know it's 6-dimensional and cross-episodically consistent. We don't fully understand what PCs 2-6 encode or the exact computational role of each staging dimension inside Mode B.

**Literature search risk.** Our literature reviews are AI-assisted and may miss unpublished work, rejected submissions, or papers using different terminology. We assign ~20-25% probability that closely related work exists but wasn't found.

**Model overcapacity.** A 512-d GRU for a 16-state task has enormous overcapacity. Would a smaller model still learn perfectly? The 152:1 participation ratio suggests most dimensions are unused -- the model may only need ~50 dimensions for this task. Whether smaller models learn the same algorithm or degrade gracefully is unknown.

---

## Open Questions -- We Want Your Help

**1. What happens without visible carries?**
Train on instantaneous state transitions (skip visible carry propagation). Does the model learn a lookup table instead of an algorithm? This directly tests the Anima thesis -- that physical structure drives algorithmic structure. **If you only run one experiment from this list, run this one.**
*Requires: basic DreamerV3 training. Difficulty: low. Highest value for the research program.*

**2. Does the 5-bit counter show the same dual-mode dynamics?**
Does Mode B generalize to depth-4 cascades? Do new strategies emerge? This directly tests whether our findings are specific to 4 bits or reflect general properties of learned carry propagation.
*Requires: GPU access, DreamerV3 training experience. Difficulty: moderate. Estimated time: 1-2 weeks.*

**3. Does a transformer-based world model learn the same algorithm differently?**
Would attention-based computation (e.g., IRIS) show a staging workspace? Would carries propagate in parallel rather than sequentially? The architectural comparison would reveal what's specific to GRUs vs. general to world models.
*Requires: IRIS implementation experience. Difficulty: moderate-high.*

**4. Does the staging workspace appear in other trained networks?**
Do transformers doing arithmetic also compute in probe-null dimensions? Is the ~80% off-axis ratio a general property of neural computation or specific to this system?
*Requires: MI experience, access to trained models. Difficulty: moderate.*

**5. Can stability-optimized circuits predict the computational strategy?**
The per-step contractivity with cumulative amplification is exactly what stability-optimized circuits (Hennequin et al. 2014) produce. Can we derive Mode B's dynamics from control theory, predicting when the system will use eigenvalue vs. non-normal strategies?
*Requires: dynamical systems / control theory background. Difficulty: high.*

**6. Can we extract the learned ENA as a low-dimensional dynamical system?**
The staging space is 6-dimensional with stereotyped trajectories. Can we fit a simple ODE or map that reproduces the cascade dynamics? This would connect the learned computation to the mathematical ENA literature.
*Requires: dynamical systems, numerical methods. Difficulty: high but tractable.*

**7. Does the sigma/rho-compactness relationship hold theoretically?**
We observe that higher sigma/rho ratios correlate with smoother cascade trajectories (r = -0.808). No published theorem connects the FTLE-to-eigenvalue ratio to trajectory geometry. Can it be proven?
*Requires: functional analysis / operator theory. Difficulty: research-level mathematics.*

**8. Does the same result hold for other deterministic processes?**
A transformer trained on Conway's Game of Life achieves perfect open-loop execution from state-pair supervision. Would a DreamerV3 RSSM observing the Game of Life through pixels -- seeing gliders move, oscillators pulse, still lifes persist -- learn the neighbor-counting rule with the same perfection? This would test whether the world model pathway generalizes beyond sequential arithmetic to spatial-temporal algorithms.
*Requires: environment design, DreamerV3 training. Difficulty: moderate.*

**9. Addition as the next Anima environment.**
Two binary numbers, carry propagation visible across columns. Does the model learn the addition algorithm? Does it reuse carry-cascade machinery from counting?
*Requires: environment design, DreamerV3 training. Difficulty: moderate.*

---

## Epistemic Status

We're reasonably confident in the core results -- 100% cascade completion under ablation, dual-mode dynamics, staging workspace structure. These have been verified across 20 episodes with error bars and multiple independent analysis methods. The untrained baseline establishes what's architectural vs. learned. The random baseline establishes what survives vs. what's contaminated.

We're less confident in some of the theoretical framing -- the ENA interpretation, the connection to Solomonoff induction, the motor cortex parallel. These are our best current understanding, not proven facts. Better framings almost certainly exist, and we'd welcome them.

We have conducted extensive literature review including cross-domain searches across cellular automata, physics simulation, program execution, RL, and game AI. The closest prior results -- particularly transformers trained on Conway's Game of Life -- achieve perfect accuracy with mechanistic confirmation but train on explicit state pairs rather than visual observation within a world model. We assign approximately 80-85% probability that our specific conjunction of claims (visual observation + RL world model + latent prediction + 100% accuracy + autonomous verification + mechanistic analysis) is genuinely novel, with the remaining uncertainty coming from unpublished work, papers using different terminology, or results at robotics and engineering venues we may have missed.

We are an independent researcher without institutional affiliation. We don't have a lab to sanity-check our work. If you spot errors, questionable interpretations, or better framings, please open an issue. We genuinely want to get this right, not just confirm our story.

If you can reproduce any of these findings -- especially on a different model, different task, or different architecture -- that would be enormously valuable. The code is in this repository and the trained checkpoint will be available on HuggingFace (see `checkpoints/README.md`).
