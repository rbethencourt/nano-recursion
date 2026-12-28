# Upstream PR Staging Bundle: Nano-Recursion v2.0 x PARALLAX (Follow-Up to PR #276)

**Status:** Staged and SHA-256 verified. Ready to open against `DeepNeuron/open-recursion` immediately after PR #276 (`Nano-Recursion v1.1: Hard 9x9 Sudoku`) merges (PR #270 is already merged; PR #276 is currently `OPEN` on `fork/feat/nano-recursion-v1.1-sudoku`).

**Do NOT modify** `/Users/ryanbethencourt/open-recursion-lab/open-recursion-upstream` while PR #276 is awaiting merge. Once PR #276 merges, sync `upstream/main`, verify the next free `H-xxxx` / `PRE-xxxx` / `RES-xxxx` IDs, copy the files below into `research/nano-recursion/v2-parallax/`, run `tools/validate.py`, and open the PR.

---

## 1. Proposed PR Title & Description (Ready for `@DeepNeuron`)

**Title:**
`Add Nano-Recursion v2.0 x PARALLAX: Matched-Clue Hard Sudoku Control & Top-2 Pivot Bifurcation`

**Description:**
Following up on `@DeepNeuron`'s review of PR #276, this contribution implements the exact matched-position, matched-clue PARALLAX control on the 218 propagation-unresolved OOD-Hard Sudoku boards and tests both our upgraded `2.72M` **Nano-Recursion v2.0** looped architecture (ARLoop depth attention, MUDD gated value embeddings, sparse per-head gates, PolarExpressANVIL, plus zero-retraining 1-head surgery) and a zero-retraining **PARALLAX Top-2 Pivot Bifurcation** probe on `BOTH_STALLED` pairs.

### Key Results (Zero Retraining on Contradictions; `clue_auroc = 0.5000`)

1. **Exact reproduction of `@DeepNeuron` & Codex's naked-single propagation breakdown:**
   - ID impossible boards (`500`): `310` caught before filling blanks, `489` cumulative after forced naked singles, `11` unresolved.
   - OOD-Hard impossible boards (`500`): `127` caught before filling blanks, `282` cumulative (`66` in rounds 1-2, `89` in rounds 3+), **`218` still unresolved**.
   - Exact MRV solver confirms `500/500` solvable twins have `1` unique solution and `500/500` impossible twins have `0` solutions, with identical clue count and clue positions (`clue_auroc = 0.5000`).

2. **Scaling on the 218 Unresolved Hard Cases (`PRE-NANO-013` / `RES-NANO-013`):**

| Model | Params | Eval K | Solvable Twin Acc (All 500) | UNRES(218) Solved | UNRES(218) Pairwise Win | UNRES(218) AUROC | `BOTH_STALLED` Win (Single Pass) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flat modded-nanogpt | `21.24M` | `1` | `7.6%` | `10 / 218` | `56.9%` | `0.523` | `55.8%` |
| Looped v1 (`PRE-0051`) | `2.50M` | `64` | `48.4%` | `89 / 218` | `75.2%` | `0.694` | `57.4%-61.5%` |
| Looped v2 (ARLoop+MUDD+ANVIL) | `2.72M` | `64` | `59.4%` | `124 / 218` | `80.3%` | `0.747` | `48.9%` (`n=94`) |
| Looped v2 + 1-Head Surgery (`head_7 * 1.3`) | `2.72M` | `64` | `63.2%` | **`132 / 218`** (`13.2x` Flat) | **`80.7%`** | **`0.767`** | `47.7%` (`n=86`) |

- On `Looped v2 + Surgery`, `UNRES(218)` pairwise win climbs monotonically with test-time loops: `K=8: 55.5% -> K=16: 66.1% -> K=24: 76.6% -> K=48: 77.1% -> K=64: 80.7%`.
- **Honest answer on single-pass `BOTH_STALLED`:** Once the v2 loop stalls on a solvable board, single-pass uncertainty drops to chance (`47.7%-48.9%`), whereas v1 retained a modest `57.4%-61.5%` signal.

3. **Cracking `BOTH_STALLED` with Zero-Retraining PARALLAX Top-2 Pivot Bifurcation (`PRE-NANO-014` / `RES-NANO-014`):**
   - Strictly using the model's own `K=24` softmax (zero Sudoku rules), clamping the highest-entropy blank cell to its top-2 candidate digits in 2 parallel branches:
     - **Frozen v2:** `BOTH_STALLED` pairwise win jumps **`44.8% -> 63.5% (+18.7 pp)`** (AUROC `0.484 -> 0.612`); `UNRES(218)` jumps to `82.6%` win / `0.784` AUROC; solves jump **`122/218 -> 139/218` (`63.8%`, `13.9x` Flat)**.
     - **Frozen v2 + Surgery:** `BOTH_STALLED` pairwise win jumps **`36.9% -> 63.1% (+26.2 pp)`** (AUROC `0.463 -> 0.597`); `UNRES(218)` crosses `0.80` AUROC for the first time (**`83.0%` win / `0.804` AUROC**, `138/218` solved).
   - **Controls & honest mechanism:** 4-seed `h_0` noise and trajectory second-difference chatter alone stay near chance (`38%-45%`). Our composite preregistered gate (`win >= 62% AND AUROC >= 0.62`) missed AUROC by `0.008` (`0.6117`). On boards that remain unsolved even after 1 bifurcation (`STILL_STALLED_AFTER_BIF`), win rate is `53.2%-55.0%`, showing most of the `+18.7` to `+26.2 pp` gain comes from structured bifurcation selectively unstalling solvable twins while impossible twins stay conflicted across both branches.

---

## 2. Verified Artifact Manifest & SHA-256 Checksums

All files live in `/Users/ryanbethencourt/open-recursion-lab/nano-recursion/`:

| Artifact | SHA-256 |
| :--- | :--- |
| `eval_parallax_sudoku_v2.py` | `5d8c2409daf13e080c93dcf03e0fff4312e9483799fa33ebc6e3570df6330463` |
| `eval_parallax_both_stalled_probes.py` | `b66ce866997453c4246ec4d928cae15f83268b69cc0bf4dcc01956c4d14af928` |
| `runs/pre_nano_013_parallax_sudoku_v2_results.json` | `7673edf738d9935f0ebe1889c446b1d4d76749434daf8f0cf0021acbd751abf1` |
| `runs/pre_nano_014_parallax_both_stalled_results.json` | `be2d8c647278a3b9ba0ef3ebd5ac9b4ef367880cf107b6c9b92449e753318f51` |
| `assets/parallax_v2_chart.png` | `a773ce700c2413cd1423b4199493113a6ed176ad378459047a88fa4ede58be3f` |
| `nano_recursion_v2.py` | `bba6a1a62eae8804394c59465d62ef9023d0f41ad3234ec1da5ba7fc7ddb476f` |
| `wsp_surgeon.py` | `396b2c4ea49824d45c8f72c08a1abe0a3f07173a78269b68d45403f3d1048472` |
