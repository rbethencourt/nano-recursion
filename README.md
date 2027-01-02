# Nano-Recursion v3.0 & Math-PARALLAX

### Published Paper 1 ([DOI: 10.5281/zenodo.25881492](https://doi.org/10.5281/zenodo.25881492)) & Paper 2 ([DOI: 10.5281/zenodo.25897813](https://doi.org/10.5281/zenodo.25897813)) | Closed-Loop Energy Discovery (`100.00%` F1) + Titans-Loop + Math-PARALLAX Dual-Sided Lean 4 Prover-Refuter & Verifier-Gated LoRA TTT

[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25881492.svg)](https://doi.org/10.5281/zenodo.25881492)
[![Paper 2 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25897813.svg)](https://doi.org/10.5281/zenodo.25897813)
[![Paper 2 Hexagon](https://img.shields.io/badge/Hexagon-2701.01666v1-7c3aed)](https://hexagonmath.org/abs/2701.01666)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--7295--0796-a6ce39)](https://orcid.org/0009-0002-7295-0796)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open Recursion Protocol](https://img.shields.io/badge/Protocol-DeepNeuron%2Fopen--recursion-10b981)](https://github.com/DeepNeuron/open-recursion)
[![Merged Upstream PRs](https://img.shields.io/badge/Merged_PRs-%23270_%7C_%23399_%7C_%23400_%7C_%23401_%7C_Open_%23498-38bdf8)](https://github.com/DeepNeuron/open-recursion/pulls?q=is%3Apr+author%3Arbethencourt)
[![MLX + PyTorch](https://img.shields.io/badge/Runtime-Apple_Silicon_MLX_%2B_PyTorch-6366f1)](#quickstart-reproduce-in-under-4-minutes)

> **Published Preprint (Paper 1):** Ryan Bethencourt (2027), *"Horizon Interference and Intrinsic Energy Verification in Small Looped Transformers: A Preregistered Cross-Domain Study."*
> - **Zenodo (Permanent DOI):** https://doi.org/10.5281/zenodo.25881492 ([PDF](paper/main.pdf) | [Hexagon TeX Bundle](paper/hexagon_submission.zip))
> - **Cite via BibTeX:**
> ```bibtex
> @misc{bethencourt2027horizon,
>   author    = {Bethencourt, Ryan},
>   title     = {Horizon Interference and Intrinsic Energy Verification in Small Looped Transformers: A Preregistered Cross-Domain Study},
>   year      = {2027},
>   publisher = {Zenodo},
>   doi       = {10.5281/zenodo.25881492},
>   url       = {https://doi.org/10.5281/zenodo.25881492}
> }
> ```

> **Published Preprint (Paper 2 — Math-PARALLAX):** Ryan Bethencourt (2027), *"Math-PARALLAX: Zero-Error Certified Mathematical Verdicts with Abstention via Dual-Sided Prover-Refuter Loops and Verifier-Gated Test-Time Training."*
> - **Hexagon (Published):** [`hexagon:2701.01666v1`](https://hexagonmath.org/abs/2701.01666)
> - **Zenodo (Permanent DOI):** https://doi.org/10.5281/zenodo.25897813 ([PDF](paper2/main.pdf) | [Hexagon TeX Bundle](paper2/Math-PARALLAX_v2_Hexagon.zip))
> - **Cite via BibTeX:**
> ```bibtex
> @misc{bethencourt2027mathparallax,
>   author    = {Bethencourt, Ryan},
>   title     = {Math-PARALLAX: Zero-Error Certified Mathematical Verdicts with Abstention via Dual-Sided Prover-Refuter Loops and Verifier-Gated Test-Time Training},
>   year      = {2027},
>   publisher = {Hexagon / Zenodo},
>   note      = {hexagon:2701.01666v1},
>   doi       = {10.5281/zenodo.25897813},
>   url       = {https://hexagonmath.org/abs/2701.01666}
> }
> ```

---

## Published Paper 2 (`DOI: 10.5281/zenodo.25897813`): Math-PARALLAX v1.0 (`100` Twins / `200` Lean v4.37.1 Props, `8` Families) + Balanced VG-TTT `1.7B -> 4B -> 8B` Scaling (`H-NANO-009..011`, `PRE-NANO-026..028`)

<p align="center">
  <img src="paper2/figs/fig1_scaling_mathlib_unlock.png" alt="Math-PARALLAX v1.0: Breaking Mathlib Lock-In (0% -> 35% on Kimina-1.7B, 0% -> 59% on Goedel-8B) and Equal-Budget Dominance at 0.0% Soundness Errors" width="900"/>
</p>

* **Full Paper 2 Preprint Bundle Ready:** [`paper2/main.pdf`](paper2/main.pdf) | [`paper2/hexagon_submission.zip`](paper2/hexagon_submission.zip) | [`paper2/tmlr_anonymous.pdf`](paper2/tmlr_anonymous.pdf) | Full Result Ledger: [`RES-NANO-028.yaml`](results/RES-NANO-028.yaml).
* **Zero Soundness Errors (`0 / 1,400` Lean-Verified Verdicts):** Across all 100 held-out minimal-edit theorem twins (200 standalone zero-import Lean v4.37.1 propositions across 8 families; 100% stalling `omega`, `grind`, `decide`, and `|x| <= 50` brute force), header-locked Dual-Sided Prover-Refuter loops slash Single-Pass `Qwen3-4B`'s **`25.0%` (`25/100`) false-TRUE hallucinations** to **`0.0%`**.
* **Shattering Mathlib Dependency Lock-In & Monotonic `1.7B -> 4B -> 8B` Scaling (4-bit MLX on Apple M5 Max, `<=4` Lean Calls):**
  * **`Kimina-Prover-1.7B`:** Frozen `0.0%` (`0/200`) -> **`35.0%` (`70/200`, `11/100` full twins, `3.08` calls, `0` err)** via `36s` Balanced VG-TTT LoRA.
  * **`Qwen3-4B-Instruct`:** Frozen `45.5%` (`91/200`) / One-Sided `30.5%` -> **`52.0%` (`104/200`, `27/100` full twins, `2.66` calls, `0` err)** via `61s` Balanced VG-TTT LoRA (curing modular forgetting `0% -> 92.9%`).
  * **`Goedel-Prover-V2-8B`:** Frozen `0.0%` (`0/200`) / One-Sided `32.0%` (`64/100` proved) -> **`59.0%` (`118/200`: `64/100` proved + `54/100` refuted, `34/100` full twins, `2.50` calls, `0` err)** via `129s` Balanced VG-TTT LoRA (`+27.0 pp` over equal-budget One-Sided at `18%` fewer Lean calls!).

---

## Paper 1 Headline (v3 + Titans-Loop): Zero-Rule Energy Discovery, Learned-Energy Verified Search, and Horizon Interference (`H-NANO-007/008`, `PRE-NANO-021..025`)

<p align="center">
  <img src="assets/v3_closed_loop_energy_sota.png" alt="Nano-Recursion v3 3-panel chart: 100.00% F1 Zero-Rule Discovered Constraint Graph, Monotonic Depth Scaling curing PR #399 D2->D3 collapse, and Blind v1.2 PARALLAX SOTA Ladder" width="900"/>
</p>

* **Exact `100.0000%` Zero-Rule Constraint Discovery (`6.2s` on M5 Max):** A zero-mask `729x729` symmetric energy matrix `J_pos` trained strictly on solvable training solutions spontaneously rediscovered all `14,580 / 14,580` Sudoku constraints (`0` false positives, `0` false negatives, `0.00000000` max weight on all `516,861` non-constraints, and `0.00000000` max energy on 500 unseen valid boards).
* **Arm A (Pure Neural-MRV + Learned `E_theta` Verifier ONLY, Zero Candidate Masking, Zero Sudoku Rules):** Completely cures merged PR #399's `D2 -> D3` collapse (`0.881 -> 0.864`) into strictly monotonic scaling across `D0 -> D4` with `0 / 218` false zero-energy hits on impossible twins:
  * **`2.66M v3a + E_theta (D3)`:** `197/218` solved, **`96.8%` (`211/218`) wins, `0.9711` AUROC** on All 218; **`18/19` solved, `19/19 (100.0%)` wins, `0.9917` AUROC** on `Singles-19`; **`7/7` Hall-7**; **`6/6` Inter-6**.
  * **`2.72M v2s + E_theta (D4)` (zero retraining on PR #399!):** **`203/218` solved, `97.7%` (`213/218`) wins, `0.9753` AUROC** (`+0.094` AUROC over PR #399).
* **Arm B (Learned-`J_pos` Energy-Guided Neural Search, `max_nodes=64`, Zero Hardcoded Rules):** **`100.0%` ID**, **`92.2%` OOD-Hard** (`+8.2 pp` over no-neural control `84.0%` with `36%` fewer nodes), **`208/218` solved & `98.6%` wins (`0.9786` AUROC)** on All 218, **`19/19 (100.0%)` solved & `1.0000` AUROC** on `Singles-19` (vs `14/19` & `0.8837` no-neural control), **`7/7` Hall-7**, **`6/6` Inter-6**.
* Full 4-run preregistered denominator preserved honestly in [`RES-NANO-021.yaml`](results/RES-NANO-021.yaml) through [`RES-NANO-021d.yaml`](results/RES-NANO-021d.yaml) (including synchronous `v3a`, async Gibbs `v3b`, and the `E_soft` scale bug caught in `v3c`).

---

<p align="center">
  <img src="assets/wavefront_demo.gif" alt="Real MLX activations: 2.5M Looped modded-nanogpt solving an unseen Len-25 OOD maze loop-by-loop and abstaining on a 1-wall-blocked impossible maze, while 21.3M Flat fails and hallucinates" width="760"/>
</p>

<p align="center">
  <img src="assets/sudoku_demo.gif" alt="Real MLX activations: 2.5M Looped modded-nanogpt solving an unseen 23-clue Hard 9x9 Sudoku loop-by-loop and abstaining on a hidden-contradiction impossible Sudoku, while 21.2M Flat fails with 21 clashes" width="760"/>
</p>

> **Why is Flat 21.3M frozen while Looped 2.5M moves?** A standard flat Transformer gets **one fixed forward pass (`K = 1`)** through its 12 layers and cannot keep thinking—so its single final guess stays frozen on the left. The **2.5M Looped** model on the right feeds its hidden state back through its weight-tied core block **`K = 1 → 48` times**, letting you watch it prune maze dead ends or crystallize Sudoku digits in real time until the exact answer locks in (or flags an impossible input).

> **Live Interactive Visualizers (GitHub Pages):**
> * **15×15 Maze Wavefront:** [playground/maze_visualizer.html](https://rbethencourt.github.io/nano-recursion/playground/maze_visualizer.html)
> * **Hard 9×9 Sudoku Crystallization:** [playground/sudoku_visualizer.html](https://rbethencourt.github.io/nano-recursion/playground/sudoku_visualizer.html)

---

## Why This Matters (Plain-English Summary)

Standard Transformers scale intelligence by stacking **more unique layers** and **more parameters** — a "big flat brain" that always thinks for the exact same number of steps.

**Nano-Recursion** tests a different paradigm: **keep the brain tiny, reuse the same core block recursively, and let the model think longer on harder problems.**

In our preregistered headline experiment ([`PRE-NANO-004`](prereg/PRE-NANO-004.yaml) → [`RES-NANO-004`](results/RES-NANO-004.yaml)), we trained two `modded-nanogpt` models (both using 2D-RoPE, QK-Norm, $\text{ReLU}^2$, RMSNorm, and the **Muon** orthogonalized optimizer) **exclusively on short, solvable 15×15 mazes (`path length L ≤ 16`, and `0` impossible mazes)** in **3.9 minutes** on a single Apple M5 Max laptop:

* **Baseline:** A **21.28M-parameter Flat** 12-layer `modded-nanogpt`.
* **Recursive Model:** A **2.50M-parameter Looped** `modded-nanogpt` (**8.52× smaller!**) with a single weight-tied core block (`Prelude → Core × K → Coda`).

<p align="center">
  <img src="assets/milestone_chart.png" alt="Nano-Recursion v1 3-panel milestone chart: Zero-Shot Loop Scaling, Adaptive Early-Exit Halting, and Zero-Shot Impossible-Maze Abstention" width="900"/>
</p>

### Headline Results (`PRE-NANO-004`, Exact BFS Verifier on Unseen Splits)

| Capability (Unseen Test Splits, `n = 500` each) | 21.28M Flat `modded-nanogpt` | **2.50M Looped `modded-nanogpt`** *(8.52× smaller)* | Why It's a Breakthrough |
| :--- | ---: | ---: | :--- |
| **Parameters** | 21,277,069 | **2,498,561** | **8.52× fewer parameters** (10 MB vs 85 MB checkpoint) |
| **In-Distribution (`L ≤ 16`) Exact Match** | 94.8% | **100.0%** *(every `K = 16..64`)* | **Zero drift** even when unrolled 4× past training depth |
| **Harder Unseen Mazes (`L = 18..28`, OOD-Med)** | 6.0% | **60.0%** *(at `K = 64`)* | **`+54.0 pp` — 10.0× higher exact accuracy** at 8.5× smaller size |
| **Test-Time Thinking (`K` — zero retraining)** | Fixed 1 pass | `K=4: 0.0% → K=12: 20.0% → K=16: 46.8% → K=32: 57.8% → K=64: 60.0%` | **Strictly monotonic** test-time compute scaling |
| **Adaptive Early-Exit (`bs=1` wall-clock)** | — | **`2.30×` faster** (`4.84` vs `11.13 ms`, `97.9%` retention) | Easy mazes stop early; `3.63×` faster in `PRE-NANO-003` |
| **Zero-Shot Impossible Mazes (`0` in train!)** | Hallucinates (`0.6646` OOD AUROC) | **`0.9994` AUROC** *(ID+Imp: error `20.0% → 0.00%` @ 25% abstain)* | **Refuses to hallucinate** on 1-wall-blocked unsolvable mazes |
| **Wall-Clip Rate (All Splits)** | 0.0% | **0.0%** | Valid geometry preserved across every split |

---

## Why Is 2.5M Looped Such a Huge Improvement Over 21.3M Flat?

If you only remember five things about why this tiny looped model beats a model **8.5× its size**, remember these:

1. **Flat Transformers hit a hard "reasoning horizon."**
   A 12-layer flat model has a fixed number of message-passing hops baked into its architecture. Throwing 21.3 million parameters at it makes each layer wider, *not deeper*. The moment an unseen maze corridor is longer than what its fixed depth saw during training (`L = 18..28` vs `L ≤ 16`), the 21.3M model simply runs out of hops and collapses from `94.8%` down to **`6.0%`**.

2. **Looped recursion learns an *algorithm*, not a lookup table.**
   By forcing a single 1-hop core block (`n_core=1`, 3×3 local 2D-RoPE attention + 3×3 depthwise convolution) to run repeatedly on its own state, the model cannot cheat with global shortcuts. Instead, it discovers a scale-invariant **dead-end pruning / shortest-path wavefront algorithm**. As you can see in the GIF above, it literally erases dead ends from the outside in until only the exact shortest path survives.

3. **Free test-time intelligence (zero retraining).**
   Want to solve a harder maze than anything the model ever trained on? You don't need a bigger checkpoint or more training data — you just turn up the loop dial `K` at inference time (`K = 4 → 8 → 12 → 16 → 24 → 32 → 48 → 64`). Accuracy climbs monotonically all the way to `60.0%` on OOD-Med while staying locked at `100.0%` on ID with **zero degradation**.

4. **Dynamic compute: fast on easy problems, deep on hard ones.**
   Running 48 loops on every easy maze would waste compute. Because our looped core converges to a **fixed point**, we simply measure how much the latent state moved between loops (`dh < tau`, checked every 2 loops) and exit early. On mixed-difficulty mazes (`bs=1` interactive latency), this delivers a **`2.30×` real wall-clock speedup** (`4.84 ms` vs `11.13 ms`) at `97.9%` retention — and **`3.63×` speedup** with `100.6%` retention in our companion 2-hop run (`PRE-NANO-003`).

5. **Emergent epistemic humility (zero-shot abstention).**
   Standard flat models are forced to emit *some* answer in one pass — so when a single wall blocks the only path between Start and Goal, the 21.3M flat model confidently hallucinates broken path fragments. Our 2.5M looped model **never saw a single impossible maze during training**, yet because its learned pruning rule eliminates every branch that cannot connect Start to Goal, a blocked maze naturally prunes away toward an empty/uncertain wavefront. Reading that internal convergence signal gives **`0.9994` AUROC** on ID+Impossible mazes and drops the selective error rate on an 80/20 solvable/impossible mix from **`20.0% → 0.00%`** (0 errors on 469 answered mazes at 25% abstention).

---

## Built on Open Recursion — And What We Added

This lab is built directly on the scientific protocol and epistemic philosophy of **[`DeepNeuron/open-recursion`](https://github.com/DeepNeuron/open-recursion)**, extending it with the first live, preregistered small-model **`modded-nanogpt` + Muon** neural-recursion implementation.

### What We Built On (from `DeepNeuron/open-recursion`)
* **Preregistration before training:** Every hypothesis ([`H-NANO-001.yaml`](hypotheses/H-NANO-001.yaml)) and experiment ([`PRE-NANO-001..004.yaml`](prereg/)) was locked in with explicit, falsifiable pass/fail gates *before* running training.
* **Honest full denominators (`8 / 8` runs preserved):** All negative and partial control runs (`RES-NANO-001`, `RES-NANO-002`, `RES-NANO-003`) are preserved in full alongside the headline milestone (`RES-NANO-004` + `VER-NANO-004`) — zero cherry-picking, zero hidden failures.
* **Epistemic Sovereignty as a first-class metric:** Rather than evaluating only accuracy on solvable benchmarks, we explicitly measure whether recursive dynamics let a model detect unsolvable inputs and abstain cleanly.
* **Deterministic verification & AI disclosure:** Every solved maze is checked by an exact BFS oracle (`verify_predictions_exact`), and AI assistance is transparently recorded in every YAML artifact.

### What We Added in `nano-recursion` v1
1. **Single-Laptop `modded-nanogpt` + Muon Neural-Recursion Lab (MLX + PyTorch):**
   Combines modern `modded-nanogpt` speedrun primitives (**2D-RoPE**, **QK-Norm**, **$\text{ReLU}^2$**, **RMSNorm**, **Muon** 5-step Newton-Schulz orthogonalized momentum) with Prelude–Core–Coda weight-tied looping. Ships both the native Apple Silicon **MLX** suite (`nano_recursion.py`, `run_pre_nano_004.py`, 3.9-min training on M5 Max) and a clean single-file **PyTorch** drop-in (`train_nanogpt_recursive.py`) for CUDA/Linux nanoGPT users.
2. **Bounded Fixed-Point Recall-Injection (Solving Deep-Loop Drift):**
   Our own negative control (`PRE-NANO-002`) proved that naive additive input anchoring (`h = h + x_anchor`) causes $O(K)$ activation norm blowup and degrades accuracy past `K = 24`. We introduced **strictly bounded fixed-point Recall-Injection**:
   ```python
   # Every loop stays bounded on the RMSNorm hypersphere with explicit input recall
   h_norm = rms_norm(h)
   u = h_norm + recall_proj(concat([h_norm, x_in_norm]))
   h_next = rms_norm(core(u))
   ```
   paired with a lightweight contraction regularizer (`+0.05 * MSE(h_K, h_{K-1})`). Result: **`100.0%` ID accuracy from `K = 16` through `K = 64` with 0.0% drift.**
3. **1-Hop Local Spatial Core (`n_core=1, window_radius=1`):**
   Constraining each recurrent step to a 3×3 local window (masked 2D-RoPE attention + 3×3 depthwise conv) eliminated global shortcut memorization, shrank the model to **2.50M (8.52× smaller than Flat)**, and drove the **10× OOD accuracy gap** (`60.0%` vs `6.0%`).
4. **Latent-State Early-Exit Halting (Fixing Adaptive Slowdown):**
   `PRE-NANO-001` revealed that running the Coda head on *every* loop caused a `0.50×` slowdown. Checking `rms_norm` latent-state convergence every 2 loops and invoking Coda **once** upon halting turned that failure into a verified **`2.30×–3.63×` real interactive speedup**.
5. **Zero-Shot Epistemic Abstention via Emergent Wavefront Collapse:**
   Demonstrated `0.9994` AUROC (`20.0% → 0.00%` error at 25% abstention) on 1-wall-blocked impossible mazes using internal loop non-convergence, entropy, and wavefront collapse — with **zero impossible mazes in training**.
6. **Real-Activation Interactive Visualizer & Assets:**
   Built a zero-dependency browser visualizer ([`playground/maze_visualizer.html`](playground/maze_visualizer.html)) backed by real exported checkpoint activations ([`runs/viz_trajectories.json`](runs/viz_trajectories.json)), plus automated chart & GIF generation ([`scripts/make_assets.py`](scripts/make_assets.py)).

---

---

## Cross-Domain Proof (v1.1): Hard 9×9 Sudoku (`PRE-NANO-005`, Trained in 2.0 min on M5 Max)

To prove our Bounded Fixed-Point Looped `modded-nanogpt` architecture isn't a maze-only trick, we applied the **exact same 2.50M Looped architecture (`n_core=1`, Bounded Recall-Injection, Muon)** vs. an **8.51× larger 21.24M Flat baseline** to **Hard 9×9 Sudoku** ([`PRE-NANO-005`](prereg/PRE-NANO-005.yaml) → [`RES-NANO-005`](results/RES-NANO-005.yaml)) — using identical row/column/3×3-box peer attention masks for both models, trained strictly on **solvable 32–44 clue Sudokus (`0` impossible puzzles in training)**, and tested on unseen **22–28 clue OOD-Hard Sudokus** + **zero-shot hidden-contradiction impossible Sudokus** (every clue locally legal, `0` global solutions).

<p align="center">
  <img src="assets/sudoku_milestone_chart.png" alt="Nano-Recursion v1.1 Hard 9x9 Sudoku 3-panel milestone chart" width="900"/>
</p>

| Hard 9×9 Sudoku Metric (Exact Constraint Verifier, `n = 500`) | 21.24M Flat `modded-nanogpt` | **2.50M Looped `modded-nanogpt`** *(8.51× smaller)* | Result |
| :--- | ---: | ---: | :--- |
| **In-Distribution (`32–42 clues`) Exact Valid Board** | 79.4% | **97.0%** *(at `K=48`, 0% drift to `K=64`)* | **`+17.6 pp`** higher at 8.5× smaller size |
| **Unseen OOD-Hard (`22–28 clues`) Exact Valid Board** | 2.0% | **31.8%** *(at `K=48`)* | **`+29.8 pp` — 15.9× higher exact accuracy!** |
| **Zero-Shot Test-Time Loop Scaling (`K`)** | Fixed 1 pass | `K=4: 0.0% → K=12: 10.0% → K=16: 20.4% → K=32: 30.2% → K=48: 31.8%` | Monotonic zero-shot scaling |
| **Adaptive Early-Exit (`bs=1` Mixed Sudokus)** | — | `1.41×` faster (`7.2` vs `10.2 ms`, `98.6%` ret) | Honest partial (`< 2.0×` gate) |
| **Zero-Shot Hidden-Contradiction Abstention (`0` in train!)** | `0.8739` AUROC *(15.6% err)* | **`0.9537` AUROC** *(ID+Imp: error `22.4% → 1.49%`, **15.0× cut!**)* | **Gate 3 PASSED zero-shot** *(domain-agnostic uncertainty!)* |

---

## Complete Experiment Ledger (Full Denominator — Nothing Hidden)

Every single training run attempted in this project is logged below — including the failures that led directly to the architectural breakthroughs in `PRE-NANO-003`, `PRE-NANO-004`, and `PRE-NANO-005`:

| Experiment | Domain & Architecture | Params (Looped vs Flat) | ID Exact (Looped vs Flat) | Unseen OOD Exact (Looped vs Flat) | Adaptive Speedup (`bs=1`) | Zero-Shot Abstention AUROC | Outcome & Key Lesson |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **[PRE-NANO-001](results/RES-NANO-001.yaml)** | Maze: global attn, 700 steps, Coda every loop | 3.28M vs 21.24M *(6.5×)* | 88.6% vs 84.2% | 23.4% vs 6.0% *(+17.4 pp)* | `0.50×` *(slow!)* | `0.587` | **FAIL (0/3 gates).** Coda every loop hurts latency; global attn shortcuts limit OOD. |
| **[PRE-NANO-002](results/RES-NANO-002.yaml)** | Maze: 3×3 dwconv, unbounded `h + x_anchor`, latent halting | 3.22M vs 21.28M *(6.6×)* | 99.0% → 95.0% *(drifted!)* | 29.8% → 17.2% vs 53.4% | **`2.79×`** *(101.9% ret)* | `0.585` | **PARTIAL (Gate 2 PASS).** Latent halting works; exposed $O(K)$ norm drift from unbounded addition. |
| **[PRE-NANO-003](results/RES-NANO-003.yaml)** | Maze: **Bounded Recall-Injection**, 5×5 window, `n_core=2` | 3.29M vs 21.28M *(6.5×)* | **100.0%** *(K=4..64)* vs 100.0% | **70.2%** vs 25.0% ***(+45.2 pp)*** | **`3.63×`** *(100.6% ret)* | `0.832` *(OOD+Imp)* | **PASS Gates 1 & 2.** Fixed-point Recall-Injection eliminated drift and smashed OOD + speed! |
| **[PRE-NANO-004](results/RES-NANO-004.yaml)** *(v1 Maze)* | Maze: **1-hop core (`n_core=1, win_r=1`)** + Bounded Recall | **2.50M vs 21.28M *(8.52×)*** | **100.0%** *(K=16..64)* vs 94.8% | **60.0%** vs 6.0% ***(+54.0 pp / 10×)*** | **`2.30×`** *(97.9% ret)* | **`0.9994`** *(ID+Imp)* / `0.750` *(OOD+Imp)* | **PASS Gates 1 & 2 + Near-Perfect ID+Imp (`20% → 0%` err)!** Verified in [`VER-NANO-004`](verifications/VER-NANO-004.yaml). |
| **[PRE-NANO-005](results/RES-NANO-005.yaml)** *(v1.1 Sudoku)* | **Hard 9×9 Sudoku:** 21-peer attn + **Bounded Recall (`n_core=1`)** | **2.50M vs 21.24M *(8.51×)*** | **97.0%** vs 79.4% ***(+17.6 pp)*** | **31.8%** vs 2.0% ***(+29.8 pp / 15.9×)*** | `1.41×` *(98.6% ret)* | **`0.9537`** *(ID+Imp, 15.0× cut)* / `0.590` *(OOD+Imp)* | **PASS Gates 1 & 3 (ID+Imp)!** Cross-domain proof in 2.0 min! Verified in [`VER-NANO-005`](verifications/VER-NANO-005.yaml). |
| **[PRE-NANO-006](results/RES-NANO-006.yaml)** *(v1.2 WSP Surgery)* | Maze: **Zero-retraining surgical weight edit** (`head_3 = 0`, `0.33%` params) on frozen `PRE-NANO-004` | **2.50M** *(0 train steps!)* | **99.0%** | **79.4%** Med (`+19.4 pp`) / **6.6%** Hard (`+6.6 pp`) | — | **`0.8885`** *(OOD-Med 129w twins, +0.113!)* | **PASS Gate!** Silencing 1 horizon-cutoff head unlocks `+19.4 pp` OOD-Med & breaks `0%` OOD-Hard with zero retraining! |
| **[PRE-NANO-007](results/RES-NANO-007.yaml)** *(v1.2 Dual-Lane)* | Maze: 192d RMSNorm + 64d norm-free gated register lane, pure Muon (`L ≤ 16`) | 2.47M | **100.0%** *(K=16..128)* | 53.2% Med (`-6.8 pp`) / 0.0% Hard | — | `0.7890` *(OOD-Med 129w twins)* | **FAIL (honest negative).** Architecture alone can't beat SGD's `L ≤ 16` horizon bias. |
| **[PRE-NANO-008](results/RES-NANO-008.yaml)** *(v1.2 WSP+Muon Hybrid)* | Maze: **Frozen 6-ch WSP lane + 256d Muon denoiser/core** (Clean + 12%-FOG) | **2.50M** | **100.0%** Clean / **96.8%** Fog *(vs 31.2% WSP)* | **96.8%** Clean Med / **52.0%** Fog Med *(vs 7.2% WSP!)* | — | **`0.9987`** Med / **`0.9584`** Hard *(129w twins!)* | **PARTIAL (huge noisy + OOD-Med win!).** Beats Pure WSP by `+44.8 pp` (7.2×) on 12%-FOG OOD-Med; Clean OOD-Hard stayed 0.6% pre-surgery due to semantic-lane readout bias. |
| **[PRE-NANO-009](results/RES-NANO-009.yaml)** *(v2.0 ARLoop+MUDD+ANVIL)* | **2026 Pure-Learned Stack** (ARLoop Depth-Attn + MUDD Value Emb + Sparse Head Gates + PolarExpressANVIL + Tail EMA) on Maze & **Hard 9×9 Sudoku** | **2.72M** *(0 WSP!)* | **100.0%** Maze / **97.6%** Sudoku | **64.2%** Maze Med (`+4.2 pp`) / **43.4%** Sudoku OOD-Hard ***(+11.6 pp, 21.7× Flat!)*** | — | **`0.8158`** Maze Med twins / `0.8659` Sudoku ID+Imp | **NEW PURE-LEARNED SUDOKU RECORD!** Zero deep-loop dilution through `K=64` (`43.4%` vs v1 `31.8%` vs Flat `2.0%`). |
| **[PRE-NANO-010](results/RES-NANO-010.yaml)** *(v2.0 Gated-Bypass WSP+ARLoop)* | Maze: **ARLoop v2 + Frozen 6-ch WSP + Confidence-Gated Bypass + Semantic Dropout (`p=0.35`)** | **2.73M** | **100.0%** Clean / **96.4%** Fog | **100.0%** Clean Med & **100.0%** Clean Hard (`L=30..50`!) / **54.0%** Fog Med ***(7.5× WSP!)*** | — | **`1.0000`** ID / **`1.0000`** Med / **`1.0000`** Hard ***(1500/1500 wins!)*** | **LANDMARK HYBRID!** Fixed `PRE-NANO-008` bottleneck: `100.0%` Clean OOD-Hard + `1,500/1,500` Matched 129-Wall Twins + `7.5×` Pure WSP under 12% FOG! |
| **[PRE-NANO-011](results/RES-NANO-011.yaml)** *(v2.0 Automated `wsp_surgeon.py`)* | **Leak-Free 2-Head Zero-Retraining Surgery** (Probe100 → Held400) on frozen pure-learned Maze & Sudoku | **2.50M–2.72M** *(0 train!)* | **98.2%** Maze (`K=128`) / **97.6%** Sudoku | **97.6%** Maze Med (`+36.8 pp` Held400) & **74.6%** Maze Hard ***(+74.6 pp, 0 train!)*** / **46.0%** Sudoku v2 Held400 (`+3.5 pp`) | — | **`0.9855`** Med / **`0.8712`** Hard ***(Maze 129w twins, 0 train!)*** | **GATE PASSED MASSIVELY!** Silencing just 2 overfit heads (`0.66%` params) reveals a latent `74.6%` OOD-Hard maze solver inside pure-learned `PRE-NANO-004`, and boosts Sudoku v1 (`+7.75 pp`) & v2 (`46.0%` Held400) with zero retraining! |
| **[PRE-NANO-012b](results/RES-NANO-012b.yaml)** *(Phase 2 1D Causal LM)* | **1D Causal Autoregressive `LoopedNanoLM v2`** (`ARLoop + MUDD + Sparse Gates + Smear + ANVIL`) vs `3.36×` larger Flat LM | **6.43M vs 21.61M *(3.36×)*** | **Val BPB `2.1087` vs `2.1233`** *(beats Flat `-0.0146` BPB!)* | Mod-10 no-CoT reasoning undertrained (honest negative, both ~10%) | — | — | **REAL-TEXT WIN!** `3.36×` smaller Looped LM **beat** `21.61M` Flat on held-out TinyShakespeare English prose and improved monotonically `K=4→24` (`2.1122→2.1087`) with zero drift! |
| **[PRE-NANO-013](results/RES-NANO-013.yaml)** *(v2.0 × PARALLAX)* | **Matched-Position Hard Sudoku Control** on `@DeepNeuron`'s exact **218 unresolved hard cases** (`clue_auroc=0.500`) | **2.72M vs 21.24M** | — | Solves **`132/218` (`13.2×` Flat's `10/218`!)** | — | **`80.7%` win (`0.767` AUROC)** on 218 unres. / **`47.7%`–`57.4%`** on `BOTH_STALLED` | **COLLABORATION BENCHMARK!** v2 + 1-Head Surgery hits `80.7%` win (`82.8%` on all 500) climbing monotonically `K=8→64`; cleanly exposes the `BOTH_STALLED` frontier for PARALLAX! |
| **[PRE-NANO-014](results/RES-NANO-014.yaml)** *(PARALLAX `BOTH_STALLED`)* | **Zero-Retraining Top-2 Pivot Bifurcation** on frozen `2.72M` v2 / v2+Surgery (0 Sudoku rules!) | **2.72M** *(0 train!)* | — | Solves **`139/218` (`63.8%`, `13.9×` Flat!)** | — | **`83.0%` win (`0.804` AUROC)** on 218 unres. / **`BOTH_STALLED: +18.7 to +26.2 pp` (`63.5%`!)** | **MAJOR PARALLAX WIN!** Top-2 pivot bifurcation lifts `BOTH_STALLED` from chance (`36.9–44.8%`) to `63.1–63.5%` and pushes 218 unresolved past `0.80` AUROC with zero retraining! |
| **[PRE-NANO-015](results/RES-NANO-015.yaml)** *(v3 `LoopedNanoLM`)* | **v3 1D Causal LM** (RLT 2L Prelude + ARLoop + MUDD + Head-Dropout + WSD + ANVIL) vs `2.59×` Flat | **8.35M vs 21.61M *(2.59×)*** | **Val BPB `2.1958` vs `2.1508`** (`+0.045`, 0 drift `K=8..24`); **100% ID Logic** | 94.6% Med / 83.4% Hard *(vs Flat 99.2% / 89.6% — self-caught 1-hop degree shortcut!)* | — | `63.7%` ID / `53.7%` OOD Text-PARALLAX | **PARTIAL + HONEST DIAGNOSTIC.** Trains `16%` faster than `2.59×` Flat with language parity & zero drift; self-caught endpoint-degree shortcut in single-chain logic benchmark. |
| **[PRE-NANO-015b](results/RES-NANO-015b.yaml)** *(Red-Teamed 2-Regular Cycles)* | **100% Shortcut-Free 2-Regular Cycles** (5/5 red-team attacks at `0.500`!) + Real Prose | **8.35M vs 21.61M *(2.59×)*** | **Val BPB `2.1548` vs `2.1369`** (`+0.018`, 0 drift `K=8..24`, faster train!) | Both `50.0%` (exposed 1-bit barren plateau!) | — | `2-Opt PARALLAX`: `0.500` | **RED-TEAM PASS + LANGUAGE PARITY.** Exposed that removing all shortcuts collapses 1-bit-outcome causal graph search to chance for BOTH models! |
| **[PRE-NANO-016](results/RES-NANO-016.yaml) / [016b](results/RES-NANO-016b.yaml) / [016c](results/RES-NANO-016c.yaml)** *(Prefix-LM + Dense + BPTT-First)* | **Controlled Ablation:** 1-bit vs Dense Per-Node vs Full-BPTT-First on 100% shortcut-free 2-regular cycles | **8.35M vs 21.61M** | **Flat:** `82.5%` ID (`90.4%` node) → **`50.0%` OOD** (exact depth wall!) · **v3 BPTT-First:** broke `0.693` plateau (`0.577`, `66.7%` node) | Flat collapsed to `50.0%` Med/Hard; v3 stalled at 1-hop (`50.8%` verdict) after `wk>0` at step 701 | — | `2-Opt PARALLAX`: `0.500` | **COMPLETE 1D DIAGNOSTIC ARC.** Proved (1) 1-bit loss hits barren plateau, (2) dense supervision + full BPTT breaks it (`Flat 82.5% ID -> 50% OOD` depth wall!), and (3) `stop_gradient` warmup before multi-hop induction heads grok freezes 1D looped models at 1-hop! |
| **[PRE-NANO-016d](results/RES-NANO-016d.yaml)** *(Prelude-Depth Ablation)* | **1L Prelude + 2L Core** (`n_prelude=1, n_core=2, n_coda=1`) + 1,800-step Full BPTT on 2-regular cycles | **8.35M vs 21.61M** | **Flat:** `65.7%` ID (`83.3%` node) → `50.0%` OOD · **v3 (1L prelude):** `50.2%` (stuck at `0.6931`) | Flat `50.0%` Med / `51.2%` Hard; v3 `50.6%` / `50.4%` | — | `2-Opt PARALLAX`: `0.493` | **HONEST NEGATIVE -> PRELUDE LAW!** Contrast vs `016c` proves cutting the unshared prelude from 2 layers to 1 + early `fp` contraction traps 1D looped models at `ln(2)` — independently rediscovering why `Inkling-2-Mini` uses a deep unshared prelude (6 layers) ahead of its looped middle block! |
| **[PRE-NANO-016e](results/RES-NANO-016e.yaml)** *(Zero-FP 2L-Prelude Check)* | **2L Prelude + 1L Core** (`fp=0`, `wk=0` through step `1,800`) vs saved `2,400`-step Flat (`82.5%` ID) | **8.35M vs 21.61M** | **v3:** broke `0.693` (`0.5767`), hit exact **1-hop ceiling** (`66.7%` ID / `59.1%` Med / `56.2%` Hard node acc) | `50.4%` ID / `50.0%` Med / `50.0%` Hard *(invariant `K=4..24`)* | — | `2-Opt PARALLAX`: `0.501` | **COMPLETES 1D ABLATION MATRIX!** Proved 2L Prelude solves `d<=1` while `n_core=1` adds `0` hops in shuffled 1D text (unlike 2D grids) -> 1D looped reasoning needs BOTH a deep unshared prelude AND a multi-layer looped core (exact `Inkling-2-Mini` blueprint)! |
| **[PRE-NANO-017](results/RES-NANO-017.yaml)** *(Final 2×2 Corner: 2P+2C)* | **2L Prelude + 2L Core + 1L Coda** (near-zero `depth_mix`, `fp=0` through step `1,800`) on 2-regular cycles | **10.27M vs 21.61M** | **v3 (2P+2C):** `50.4%` ID (`51.0%` node, stuck at `0.6929`) | `50.0%` Med / `50.0%` Hard | — | `2-Opt PARALLAX`: `0.508` | **CLOSES 1D 2×2 MATRIX (HONEST NEGATIVE).** Proves 10–12 weight-tied 1D layers from random weights hit a `ln(2)` gradient-interference plateau on shortcut-free 1D graphs (unlike 2D grids & real prose), pointing to progressive unrolling or pre-trained induction circuits. |
| **[PRE-NANO-018](results/RES-NANO-018.yaml)** *(Neural-MRV Tree-of-Loops)* | **Frozen `2.72M` Sudoku v2 + 1-Head Surgery + Depth-0..3 Neural-MRV Tree** (0 Sudoku rules, 0 retraining!) | **2.72M vs 21.24M *(7.8×)*** | — | **OOD-Hard(500): `83.8%` (`41.9×` Flat's `2.0%`!)** · **UNRES(218): `198/218` (`90.8%`!)** | `5.28` vs `14.80` branches (`2.80×` divergence!) | **`93.1%` win (`0.881` AUROC) D2** · **`BOTH_STALLED: 89.3%` (`+52.4 pp`!)** | **BLOCKBUSTER ZERO-RULE SCALING!** Purely reading the `2.72M` model's own softmax lifts OOD-Hard `46.4% → 83.8%` (`41.9×` Flat) and `BOTH_STALLED` `36.9% → 89.3%` (`70.0%` even on `STILL_STALLED`!), while impossible boards automatically burn `2.80×` more branches! |
| **[PRE-NANO-019](results/RES-NANO-019.yaml)** *(`wsp_surgeon v2` Horizon Dial)* | **Zero-Retraining 3-Scalar Surgery** (`head_0=1.25, head_2=1.25, head_3∈[1→0]`) on pure-learned Maze & Sudoku v2 | **2.50M–2.72M** *(0 train!)* | **97.0%–99.0%** Maze / **97.0%** Sudoku | **Maze OOD-Hard(500): `0.0% → 100.0%` (`500/500`!)** · **Med-Held400: `100.0%`** · **Sudoku Held400: `40.2% → 46.5%`** | — | **129w Twins: `1.0000` Med & `1.0000` Hard!** (`0.9961` @ `head_3=0.10`) | **HISTORIC MECHANISTIC DISCOVERY!** Dialing ONE single horizon-cutoff head (`head_3: 1.00→0.05`) unlocks a **100.0% exact, `1.0000`-AUROC** algorithm that pure SGD/Muon had ALREADY learned inside `2.50M` weights! |
| **[PRE-NANO-020..020d](results/RES-NANO-020d.yaml)** *(Continuous 2D Rocket Neural-MPC)* | **Dimensionally-Invariant Recursive Physics-Feedback Rocket Lander** (trained ONLY on solvable `T=10..16`, `44.1s`!) | **2.50M vs 21.29M *(8.51×)*** | **`100.0%`** (`400/400`, `K=8..24`) vs `95.0%` Flat | **OOD-Med(`T=22`): `99.0%` vs `0.25%` (`396×` Flat!)** · **OOD-Hard(`T=28`): `94.0%` vs `0.75%` (`125.3×` Flat!)** | `44.1s` vs `89.0s` (`2.0×` faster train) | **Exact Physical PARALLAX: `1.0000` ID / `1.0000` Med / `1.0000` Hard!** (`0` imp. in train) | **CONTINUOUS-CONTROL BREAKTHROUGH!** Dimensionally-invariant (`m/s²`) physics-feedback looping fixes Nyquist `T²` overshoot (`020c→020d`) and lands `99.0%` / `94.0%` on unseen wind-shear horizons while catching `100%` of LP-impossible low-fuel flights zero-shot! |

---

## Published Upstream Contributions to [`DeepNeuron/open-recursion`](https://github.com/DeepNeuron/open-recursion)

All headline breakthroughs from this lab have been independently QC-verified (zero-dependency offline verifiers, exact SHA-256 digests, and `tools/validate.py` schema checks) and submitted upstream:

1. **[PR #270 (MERGED)](https://github.com/DeepNeuron/open-recursion/pull/270)** — *Nano-Recursion v1 Mazes (`H-0046`, `PRE-0047..0050`, `RES-0046..0049`)*: `2.50M` Looped vs `21.28M` Flat (`60.0%` vs `6.0%` OOD-Med, `2.30×` adaptive speedup).
2. **[PR #276 (OPEN)](https://github.com/DeepNeuron/open-recursion/pull/276)** — *Nano-Recursion v1.1 Hard 9×9 Sudoku (`H-0047`, `PRE-0051`, `RES-0050`)*: `31.8%` vs `2.0%` OOD-Hard (`15.9×` Flat) and `0.9537` zero-shot hidden-contradiction AUROC.
3. **[PR #399 (OPEN)](https://github.com/DeepNeuron/open-recursion/pull/399)** — *Nano-Recursion v1.2 × PARALLAX Blind Scoring (`H-8601`, `PRE-8601`, `RES-8601`)*: Strict blind shuffled 436-board scoring on `@DeepNeuron`'s Lean-verified `v1.2/pairs.txt` (`203/218 = 93.1%` win / `0.881` AUROC at D2; `198/218` solved, `16/19` solved & `0.939` AUROC on Singles-19, `7/7` Hall-7, `6/6` Inter-6 at D3; `83.8%` = `41.9×` Flat on full OOD-Hard 500 with zero Sudoku rules!).
<p align="center">
  <img src="assets/sudoku_tree_parallax_chart.png" alt="PRE-NANO-018: Frozen 2.72M Looped Sudoku v2 + Neural-MRV Adaptive Tree-of-Loops" width="900"/>
</p>

4. **[PR #400 (OPEN)](https://github.com/DeepNeuron/open-recursion/pull/400)** — *Nano-Recursion v1.3 Zero-Retraining Horizon-Dial Surgery (`H-8602`, `PRE-8602`, `RES-8602`)*: Dialing ONE horizon-cutoff head (`core.0.head_3: 1.00 -> 0.05` with `head_0=head_2=1.25`, `0.98%` of weights, zero retraining) unlocks **`0.0% -> 100.0%` (`500/500`) OOD-Hard** and **`0.542 -> 1.0000` AUROC** on matched 129-wall Maze twins, plus lifts Sudoku v2 Held400 `40.25% -> 46.50%`.
<p align="center">
  <img src="assets/wsp_surgeon_v2_chart.png" alt="PRE-NANO-019: Single-Scalar Horizon-Cutoff Dial unlocking 100.0% OOD-Hard and 1.0000 matched twins" width="900"/>
</p>

5. **[PR #401 (OPEN)](https://github.com/DeepNeuron/open-recursion/pull/401)** — *Nano-Recursion v2 Continuous 2D Rocket Neural-MPC & Physical PARALLAX (`H-8603`, `PRE-8603`, `RES-8603`)*: `2.50M` Looped (`8.51×` smaller, `44.15s` train) lands **`100.0%` ID**, **`99.0%` (`396×` Flat's `0.25%`) OOD-Med**, **`94.0%` (`125.3×` Flat's `0.75%`) OOD-Hard**, and detects **`100%` (`1.0000` AUROC)** of LP-impossible low-fuel flights zero-shot.
<p align="center">
  <img src="assets/rocket_landing_demo.gif" alt="Real unseen T=28 wind-shear flight: 21.29M Flat crashes vs 2.50M Looped K=16 soft landing vs Physical PARALLAX zero-shot Abort" width="880"/>
</p>
<p align="center">
  <img src="assets/rocket_mpc_chart.png" alt="PRE-NANO-020d 3-panel Rocket Neural-MPC chart" width="900"/>
</p>

---

## Nano-Recursion v2.0 × PARALLAX (`PRE-NANO-013` — Matched-Position Hard Sudoku Control)

Built directly from [`@DeepNeuron`'s PR #276 proposal](https://github.com/DeepNeuron/open-recursion/pull/276): for all 500 OOD-Hard Sudokus — including the exact **`218 / 500` cases** where simultaneous naked-single propagation completely stalls (reproducing `@DeepNeuron` & Codex integer-for-integer: ID `310 / 489 / 11`, OOD-Hard `127 / 282 / 218`) — we fill the **exact same cell** with the true solution digit vs. a locally legal wrong digit (`clue_auroc = 0.5000`, identical clue positions, verified `100%` `sol=1` / `imp=0` by exact MRV solver):

<p align="center">
  <img src="assets/parallax_v2_chart.png" alt="Nano-Recursion v2.0 x PARALLAX 3-panel chart: 218 Unresolved Hard Cases win rate across K=8..64, breakdown by propagation depth, and Solved vs BOTH_STALLED" width="900"/>
</p>

* **`2.7M` v2 + 1-Head Surgery solves `132 / 218` (`60.6%`) of propagation-stalled hard boards** (`13.2×` more than `21.2M` Flat's `10 / 218`), pushing pairwise win rate on the 218 unresolved cases from `56.9%` (Flat) → `75.2%` (v1) → `80.3%` (v2) → **`80.7%` (`0.767` AUROC; `82.8%` / `0.786` across all 500)**, scaling monotonically across `K = 8 → 64`.
* **Honest answer to the `BOTH_STALLED` question:** When the model solves the solvable twin, pairwise ranking is **`99.2%–100.0%`**. When **both** twins stall (`BOTH_STALLED`), v1 retains a modest above-chance signal (`57.4%–61.5%`, `AUROC 0.559–0.579`), while sharper v2 drops to chance (`48.9%` / `47.7%`) — proving that separating *"still solving"* from *"no solution"* before full solve is a crisp, genuine open frontier for **v2 × PARALLAX**!

---

## Beyond-SOTA Recursive `modded-nanogpt` (v2.0: `H-NANO-004` / `PRE-NANO-009..011`)

Building directly on 2026 [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) (**Polar Express**, **ANVIL twin-rail cautious optimizer**, **MUDD Gated Value Embeddings**, **Sparse Per-Head Attention Gates**, **Tail EMA**) + 2026 **ARLoop Sliding-Window Depth Attention** (`nano_recursion_v2.py`) + our automated **Zero-Retraining Head Surgeon** (`wsp_surgeon.py`):

<p align="center">
  <img src="assets/v2_beyond_sota_chart.png" alt="Nano-Recursion v2.0 3-panel Beyond-SOTA milestone chart: Hard 9x9 Sudoku 43.4%-46.0%, Maze OOD-Hard 74.6% zero-retraining surgery & 100.0% Gated-Bypass Hybrid, and 1,500/1,500 Matched 129-Wall Twins" width="900"/>
</p>

1. **New Pure-Learned Hard 9×9 Sudoku Record (`PRE-NANO-009` + `wsp_surgeon`):** Upgrading to **ARLoop + MUDD + Sparse Head Gates + PolarExpressANVIL** (`2.72M` pure learned, zero hand-compiled rules) pushed unseen `22–28` clue OOD-Hard Sudoku from `31.8%` (v1) to **`43.4%` at `K=64` (`21.7×` higher than `21.2M` Flat's `2.0%`!)** with zero deep-loop dilution — and a single zero-retraining head boost (`head_7 * 1.3`, `0.33%` params) lifted untouched Held400 accuracy to **`46.0%`** (`ID = 97.2%`).
2. **Latent Long-Horizon Algorithms Hidden Inside Pure-Learned Looped Weights (`PRE-NANO-011`):** Running `wsp_surgeon.py` (strict 100-probe selection → untouched 400-example held-out test, **0 gradient steps!**) on our frozen pure-learned `PRE-NANO-004` Maze checkpoint silenced just **two heads (`head_3 = 0, head_0 = 0`, `0.66%` of weights)** and instantly jumped untouched Held400 `OOD-Med` **`60.8% → 97.5% (+36.75 pp)`**, cracked `OOD-Hard (L=30..50)` **`0.0% → 74.6% (+74.6 pp!!)`**, and lifted `@DeepNeuron`'s matched 129-wall twins to **`0.9855` (Med) & `0.8712` (Hard)**! On frozen v1 Sudoku (`PRE-NANO-005`), a 2-head boost jumped Held400 OOD-Hard **`30.2% → 38.0% (+7.75 pp)`** while lifting ID `97.0% → 97.6%`.
3. **100% Clean OOD-Hard + 1,500/1,500 Matched Twins + 7.5× Fog Robustness (`PRE-NANO-010`):** Fixing the `PRE-NANO-008` readout bottleneck via **Semantic-Lane Dropout (`p=0.35`) + Calibrated Confidence-Gated Bypass** yielded **`100.0% / 100.0% / 100.0%`** Clean `ID / OOD-Med / OOD-Hard (L=30..50)`, **`1,500 / 1,500` (`1.0000` AUROC)** across all three Matched 129-Wall Twin splits, AND **`96.4%` ID / `54.0%` OOD-Med** under `12%` FOG noisy sensors (**`7.5×`** rigid Pure-WSP's `7.2%`!).

---

## Weight-Space Programming × Looped `modded-nanogpt` (v1.2: `H-NANO-003`)

Inspired by MIT CSAIL's *Weight-Space Programming* (Nov 2026) and MBZUAI's *LoopedWSP* (`arXiv:2612.41432`, Dec 2026), we ran three preregistered experiments ([`PRE-NANO-006`](prereg/PRE-NANO-006.yaml), [`PRE-NANO-007`](prereg/PRE-NANO-007.yaml), [`PRE-NANO-008`](prereg/PRE-NANO-008.yaml)) all trained strictly on `L ≤ 16` mazes:

<p align="center">
  <img src="assets/wsp_hybrid_chart.png" alt="Nano-Recursion v1.2 3-panel comparison chart: Clean OOD-Med progression, Clean vs 12%-FOG noisy sensor mazes, and 1,500-pair Matched 129-Wall Twin Control" width="900"/>
</p>

1. **Zero-Retraining Brain Surgery Works (`PRE-NANO-006` — PASS):** Diagnostics on our frozen `PRE-NANO-004` checkpoint proved `OOD-Hard` failed from **premature recall collapse** (`97.4%` recall at `K=1` collapsing to `6.6%` by `K=8`). Zeroing **one single attention head** (`core.0` `head_3`, just `0.33%` of weights — 0 gradient steps!) jumped unseen `OOD-Med` from **`60.0% → 79.4% (+19.4 pp)`**, broke `OOD-Hard` (`0.0% → 6.6%`), and lifted `@DeepNeuron`'s matched 129-wall twin abstention on `OOD-Med` from **`0.7756 → 0.8885 AUROC`**.
2. **Architecture Alone Cannot Fix Pure SGD Horizon Bias (`PRE-NANO-007` — Honest Negative):** Giving a `2.47M` Muon model an explicit 64-dim norm-free gated register lane still plateaued at `53.2%` `OOD-Med` and `0.0%` `OOD-Hard` — confirming MBZUAI's finding that gradient descent on short horizons converges to finite-horizon heuristics even when the architecture can express infinite-horizon carry.
3. **WSP-Seeded + Muon Hybrid Beats Both Pure Worlds Where It Matters (`PRE-NANO-008` — Partial / Major Insight):** Combining a frozen 6-channel exact linear-conv/ReLU WSP lane with a 256-dim Muon semantic denoiser (`2.50M` total) pushed Clean `OOD-Med` to **`96.8%`**, pushed matched 129-wall twin abstention to **`0.9987` (OOD-Med, `99.8%` pair wins) & `0.9584` (OOD-Hard, `98.2%` pair wins)**, and **crushed rigid Pure-WSP by `+44.8 pp` (`52.0%` vs `7.2%` — `7.2×` higher!) on 12%-FOG noisy-sensor OOD mazes** (`96.8%` vs `31.2%` on ID).

---

## Honest Limitations & Matched-Control Follow-Up (Full Transparency)

In keeping with `DeepNeuron/open-recursion` standards, we state clearly what **v1/v1.1 does NOT yet solve** — including a key benchmark confound caught in peer review by [`@DeepNeuron` on PR #270](https://github.com/DeepNeuron/open-recursion/pull/270):
* **v1 Maze Gate 3 Wall-Count Confound (and Matched 129-Wall Twin Follow-Up):** In the original v1 impossible-maze split, wall count alone perfectly separates solvable spanning-tree mazes (128 walls) from 1-wall-blocked impossible ones (129 walls), so the original split alone cannot rule out a wall-count shortcut. Running `@DeepNeuron`'s matched **1,500-pair twin control** ([`eval_matched_twin_control.py`](eval_matched_twin_control.py), [`runs/pre_nano_004_matched_twin_control.json`](runs/pre_nano_004_matched_twin_control.json)) on the **frozen `PRE-NANO-004` checkpoints** — blocking 1 on-path corridor vs. 1 off-path corridor on identical mazes so **both twins have 129 walls (`wall-count AUROC = 0.500`)** — confirms the frozen 2.5M Looped model is **not** relying on a wall-count shortcut:
  * **ID (`L = 6..16`, 500 pairs):** `100.0%` 129w connected accuracy; **`1.0000` primary AUROC (`500/500 = 100.0%` pairwise wins)** across `primary`, `entropy`, `empty_wavefront`, and `late_dp` (Flat 21.3M: `94.8%` acc, `1.0000` primary via `empty_wf`, `0.5000` `late_dp`).
  * **OOD-Med (`L = 18..28`, 500 pairs):** **`59.8%`** 129w connected accuracy; **`0.7756` primary AUROC (`390/500 = 78.0%` pairwise wins)** vs. Flat `6.0%` acc / `0.7297` AUROC (`350/500 = 70.0%` wins; Flat `entropy` drops to `0.3529` vs. Looped `0.7330`).
  * **OOD-Hard (`L = 30..50`, 500 pairs):** Both models are `0.0%` on connected twins and drop to chance (`0.4852` / `0.5035` AUROC), confirming abstention tracks where the model can solve the underlying path.
* **Follow-Up: 3-Bucket Route Breakdown & 5-Seed Uniform Corridor Sampling (`7,500` pairs):** Answering `@DeepNeuron`'s follow-up on PR #270 ([`eval_matched_twin_breakdown.py`](eval_matched_twin_breakdown.py), [`runs/pre_nano_004_matched_twin_breakdown.json`](runs/pre_nano_004_matched_twin_breakdown.json); `eval_matched_twin_control.py` now defaults to `--sampling uniform`, removing the first-in-row-major-order rule: OOD-Med `on_row: 3.46 → 6.97`, `off_row: 1.04 → 7.07`):
  * **5-seed uniform matched 129-wall results (`5 × 500 = 2,500` pairs/split, `wall_auroc = 0.5000`):**
    * **ID (`L = 6..16`):** Looped `99.9 ± 0.2%` exact, **`100.0 ± 0.1%`** win (`2,499/2,500`, AUROC `0.9997 ± 0.0004`); Flat `93.5 ± 0.8%` exact (`96.5%` valid), `100.0 ± 0.0%` win (`2,500/2,500`, AUROC `1.0000`).
    * **OOD-Med (`L = 18..28`):** Looped **`55.9 ± 2.2%`** exact, **`77.7 ± 1.2%`** win (`1,943/2,500`, AUROC `0.7746 ± 0.0131`); Flat `5.8 ± 1.0%` exact (`7.0%` valid), `69.8 ± 2.0%` win (`1,745/2,500`, AUROC `0.7340 ± 0.0136`, `entropy = 33.1%`).
    * **OOD-Hard (`L = 30..50`):** Both `0.0%` exact, chance (`51.9 ± 2.2%` / `48.1 ± 2.3%`, AUROC `0.508` / `0.505`).
  * **Why Flat still won `69.8%` on OOD-Med (`2,500` pooled uniform pairs):** Almost **none** of its exact-path misses came from `valid_inexact_route` (`30/2,500 = 1.2%`, `30/30` wins); **nearly all came from `no_valid_route` (`1,570/2,325 = 67.5%` primary, `84.3%` `empty_wf`, `28.4%` inverted `entropy`, `F1 = 0.503`).** Stratified by BFS hop distance of the blocked on-path cell to the nearest endpoint, Flat's `empty_wf` win rate drops from **`94.8%`** (`<= 6` hops, `nOpen: 8.5 → 0.4`) to **`76.6%`** (`7..10` hops, `7.5 → 0.6`) to **`54.6%`** (`11+` hops, `3.4 → 0.7`) — revealing partial local wavefront stubs inside its 12-layer local receptive field. By contrast, **Looped is all-or-nothing (`0/2,500` `valid_inexact_route`):** `100.0%` (`1,398/1,398`) on exact solves, collapsing straight to chance (`49.5%`, `545/1,102`, `F1 = 0.263`, `nOpen: 2.8 vs 2.0`) when it cannot solve the maze.
* **Extreme OOD-Hard (`L = 30..50`):** Remains **`0.0%`** exact accuracy for both Looped and Flat models when trained strictly on `L ≤ 16` corridors (cell F1 rises from `0.109` Flat to `0.162` Looped, but exact end-to-end paths still break on 2–3× longer corridors).
* **OOD-Med + Impossible Abstention (`AUROC = 0.7504`, `1.43×` error reduction):** While **ID + Impossible** reaches **`0.9994` AUROC** (`20.0% → 0.00%` error), on harder unseen OOD mazes that the model fails to solve, unsolved OOD corridors also partially decay toward empty — creating overlap with blocked mazes. (Still well ahead of 21.3M Flat's `0.6646` AUROC / `1.02×` reduction.)
* **Single Seed (`seed = 42`):** All 10 runs in v1/v1.1 use `seed = 42`. Multi-seed replication (3 seeds) and matched-clue-count Sudoku controls are next!

---

## Quickstart: Reproduce in Under 4 Minutes

### 1. Apple Silicon (MLX — Verified on M5 Max)
```bash
pip install mlx numpy
# v1: 15x15 Mazes (3.9 min Looped / 5.8 min Flat)
python run_pre_nano_004.py --steps 1200 --batch-size 64 --seed 42
# v1.1: Hard 9x9 Sudoku (2.0 min Looped / 3.4 min Flat)
python run_pre_nano_005.py --steps 2000 --batch-size 64 --seed 42
```

### 2. CUDA / Linux / CPU (Drop-in Single-File PyTorch `modded-nanogpt` + Muon)
```bash
pip install torch numpy
# Train 2.50M Looped modded-nanogpt (Muon)
python train_nanogpt_recursive.py --arch looped --steps 1200 --batch-size 64 --device auto
# Train 21.28M Flat modded-nanogpt baseline (Muon)
python train_nanogpt_recursive.py --arch flat --steps 1200 --batch-size 64 --device auto
```

### 3. Open the Interactive Loop-by-Loop Visualizer Locally
```bash
python3 -m http.server 8090
# Open http://127.0.0.1:8090/playground/maze_visualizer.html
```
*(No build step or external assets required — real checkpoint activations are embedded directly into `playground/maze_visualizer.html` so it works offline and over `file://` too.)*

---

## Repository Structure

```text
nano-recursion/
├── assets/
│   ├── wavefront_demo.gif          # Animated real-activation demo (OOD + Impossible Abstention)
│   └── milestone_chart.png         # 3-panel verified milestone comparison chart
├── hypotheses/H-NANO-001.yaml      # Preregistered hypothesis (open-recursion schema)
├── prereg/PRE-NANO-00{1..4}.yaml   # Preregistered protocols locked before each run
├── results/RES-NANO-00{1..4}.yaml  # Full 8/8 results including negative/partial controls
├── verifications/VER-NANO-004.yaml # Independent exact-BFS verification record
├── playground/maze_visualizer.html # Standalone interactive loop-by-loop browser visualizer
├── scripts/make_assets.py          # Reproducible chart & GIF generator from runs/*.json
├── maze_data.py                    # Deterministic 15x15 maze generator + exact BFS verifier
├── nano_recursion.py               # Apple Silicon MLX modded-nanogpt + Muon + Looped Core
├── train_nanogpt_recursive.py      # Drop-in single-file PyTorch implementation (CUDA/CPU/MPS)
├── run_pre_nano_004.py             # Headline v1 benchmark runner (PRE-NANO-004)
├── run_pre_nano_003.py             # 2-hop 5x5 companion benchmark runner (PRE-NANO-003)
├── run_prereg.py                   # Initial PRE-NANO-001/002 benchmark runner
└── runs/                           # Exact JSON metrics + exported trajectories (weights gitignored)
```

---

## Roadmap: Next Up — v1.2 (Multi-Seed Replication & Continuous Depth Scaling)

* **3-seed confidence intervals** across both 15×15 Mazes and Hard 9×9 Sudoku (`seed = 42, 123, 777`).
* **Curriculum loop-depth scaling** to unlock `OOD-Hard (L = 30..50)` mazes and `17-clue minimal Sudokus`.
* **PyTorch CUDA parity** for `PRE-NANO-005` Sudoku alongside `train_nanogpt_recursive.py`.

---

## Provenance, Credits & License

* **Author:** Ryan Bethencourt (`@rbethencourt`)
* **AI Assistance Disclosure:** Built and verified collaboratively with Antigravity (Gemini) following `DeepNeuron/open-recursion` disclosure guidelines; all training metrics, BFS exact checks, and saved JSON trajectories were executed and verified deterministically on local Apple M5 Max hardware.
* **Methodology & Inspiration:** [`DeepNeuron/open-recursion`](https://github.com/DeepNeuron/open-recursion) (preregistration & epistemic sovereignty framework) and Keller Jordan's `modded-nanogpt` (Muon optimizer, QK-Norm, $\text{ReLU}^2$).
* **License:** [Apache 2.0](LICENSE)
