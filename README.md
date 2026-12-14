# HRF-Res (arXiv 2610.37906): is the 26.6-point sMNIST gap over LIF-Res a property of the neuron, or of the tuning?

**Verdict: FALSIFIED (strong).** With equal tuning, the sMNIST gap is 8.80 points (paired 95% CI [8.38, 9.23]), not 26.6. Decision rule fixed and pushed before the run (commit e5f7b60).

**Paper.** "Beyond Low-Pass Dynamics: Frequency-Selective Spiking Reservoirs with Resonant Neurons" (Micheli, Gallicchio, Tomen; NeurIPS 2026). Code: https://github.com/AuroraMicheli/HRF-Res, commit `a3dfa947110592c3ebdd43c9871034ceafb188dd`.

**Claim (Table 1).** With matched architecture (N = 800) and a final-state logistic readout, HRF-Res reaches 93.64 ± 0.25% on sMNIST, against 67.00 ± 1.04% for an independently tuned LIF reservoir (LIF-Res): a 26.6-point gap.

**Criterion (claim card).** The claim is falsified if a comparably and independently tuned LIF-Res (N = 800, same readout) comes within a few points of HRF-Res (the card's example: a gap under 10 points), or if HRF-Res scores about 90% or below with the reported configuration.

## What I run

Everything that defines the models, the data and the readout is the authors' code, imported unchanged: `HRFRes` / `LIFRes`, `build_model` / `set_seed`, `load_dataset` / `to_sequence`, `fit_readout` (StandardScaler + sklearn `LogisticRegression`, lbfgs, max_iter 2000), and the search sampler `scripts/search.py::sample`. Only the search driver `falsify/hrf_bench.py` is mine.

I give both models the same tuning budget and the same treatment:

- **Stage 0, anchors.** The released Table 1 configs, seeds 42–46.
- **Stage 1, search.** For each model, 300 configs on the authors' own search ranges ("author" space) and 300 on a symmetric widening ("wide" space). Draws come from three search seeds, so no result rests on one random search.
  - Each config is one reservoir, scored on the authors' stratified 10% validation split of the 57,000 training images. The test set is never touched in this stage.
  - The screening readout solves exactly sklearn's objective on the GPU. On synthetic data it matches sklearn's train and validation accuracy to the last digit. On the released configs this agreement is re-measured in the run (`readout_check.json`).
- **Stage 1b, rerank.** The top 12 configs per model are re-scored with the authors' sklearn readout on the same validation split. From here on, only sklearn decides.
- **Stage 2, final.** The top 3 configs per model by sklearn validation accuracy are retrained exactly as `scripts/train.py` does: reservoir seeds 42–51 (10 seeds), all 57,000 training images, the 10,000 test images.
  - Each model's **selected** config is its rank-1 config by validation accuracy, fixed before any test number exists.
  - Ranks 2–3 are reported only.
- **The "wide" spaces.** Identical treatment for both models; continuous ranges with hi/lo ≥ 10 are log-uniform, as in the authors' sampler.
  - Shared ranges: dt [0.01, 0.3], ρ [0.5, 1.2], input scaling [0.1, 10], θ_LIF [0.005, 0.5], C ∈ {1e-3 … 10}.
  - LIF-Res:
    - per-neuron τ bounds drawn directly, τ_lo [0.3, 30] and τ_hi [10, 3000]. Passed as centre/width, so the authors' 1e-3 clamp, which makes 12 of their 100 draws Euler-unstable, is never hit;
    - threshold bounds θ_lo [1e-4, 0.05], θ_hi [1e-3, 1];
    - LIF→reservoir connectivity ∈ {0.1, 0.2, 0.5, 1}, which the authors search for HRF-Res only.
  - HRF-Res: stiffness bounds [0.1, 5] / [1, 20], damping bounds [0.001, 0.3] / [0.01, 2], θ_HRF [1e-4, 0.1], connectivity ∈ {0.1, 0.2, 0.5, 1}.

## Decision rule (fixed before the run)

- **H** = max(93.64, my selected HRF-Res test mean). Using the larger of the paper's number and mine is the HRF-favourable choice.
- **L** = my selected LIF-Res test mean (rank 1 by validation).
- **FALSIFIED** if H − L < 10, or if HRF-Res (the released config or my selected one) scores below 90%.
- **Strength.** The paired-by-seed 95% interval of H − L is reported.
  - **strong** if its upper end is below 10;
  - **weak** if H − L < 10 but the interval crosses 10.
- **NOT FALSIFIED** if H − L ≥ 10. If so, I will say so plainly, and that the gap claim survives equal tuning.
- **Also reported, not deciding:**
  - what a single authors'-protocol search (100 configs, one seed) would have selected, for each search seed;
  - the number of non-finite (Euler-unstable) draws per space;
  - firing rates;
  - the anchors against the paper.
- **INCONCLUSIVE** if the anchors do not reproduce the paper (HRF-Res outside 93.64 ± 1, or LIF-Res outside 67.00 ± 3), because then my setup differs from the authors'. The one exception is HRF-Res below 90%: that falsifies by itself, since it is the card's own second criterion.

Running: see `docs/LOR_PROMPT_R1.txt`.

## Result of run 1: FALSIFIED (strong)

One Lor GPU VM (1x H100 80GB, 8 vCPU visible), all stages finished (`DONE all`). The full output is in
`results/run1/` (`results/SUMMARY.txt`, `final.json`, `stage1.json`, `stage1b.json`, `anchors.json`, logs, smoke).

**Anchors reproduce the paper**, so my setup matches the authors':

| | mine (released config, 5 seeds) | paper |
|---|---|---|
| HRF-Res | 93.52 ± 0.19 | 93.64 ± 0.25 |
| LIF-Res | 66.38 ± 1.85 | 67.00 ± 1.04 |

The GPU screening readout agrees with the authors' sklearn readout on the released configs: HRF-Res 93.51% vs 93.53%,
LIF-Res 68.61% vs 68.58% (validation; `readout_check.json`).

**Selected configs (rank 1 by sklearn validation accuracy, then 10 reservoir seeds on the test set):**

| model | config | space | valid | test (10 seeds) |
|---|---|---|---|---|
| HRF-Res | `hrf_res|author|s2|56` | author | 95.21 | **94.88 ± 0.18** |
| LIF-Res | `lif_res|wide|s1|46` | wide | 86.75 | **86.08 ± 0.54** |

Ranks 2-3 (reported only): HRF-Res 95.05, 95.30; LIF-Res 85.92, 86.30.

**Rule:** H = max(93.64, 94.88) = 94.88; L = 86.08; **H − L = 8.80**, paired 95% CI [8.38, 9.23]. The gap is below 10
and the whole interval is below 10, so the verdict is **FALSIFIED, strong**. HRF-Res is not below 90. I re-computed
H, L and the gap from `final.json` on my machine and got the same numbers. A t-interval instead of the script's
1.96 gives [8.32, 9.29], which is still below 10.

**What this does and does not say.**
- HRF-Res does beat LIF-Res, by about 9 points, under equal tuning. The 26.6-point gap does not hold: most of it
  comes from how LIF-Res was tuned, not from the neuron.
- The deciding LIF-Res config comes from the **wide** space. That space was fixed before the run and given to both
  models; HRF-Res did worse in it (best screening 93.70% vs 95.21% in the author space).
- In the authors' own LIF-Res ranges, the best screening validation per search seed is 81.60 / 82.05 / 79.70%, and
  12-18 of every 100 draws are non-finite (Euler-unstable). These are screening numbers (GPU readout, validation),
  not test numbers. They suggest that the authors' own ranges already allow far more than 67%, but I did not run
  author-space LIF-Res configs on the test set, so I do not claim a test gap for that space.

**Harness fix (one, disclosed).** The smoke hung in the anchors stage: on this VM the authors' `fit_readout`
(sklearn `LogisticRegression(n_jobs=-1)` via joblib/loky) deadlocked inside a worker process, with both fork and
spawn. The fix makes `pool()` return a `ThreadPoolExecutor` instead of a `ProcessPoolExecutor`: same function, same
arguments, same number of parallel fits. Nothing that decides the result changed: search spaces, budgets, seeds,
split, selection rule, readout and summary rule are untouched. The as-run script is
`results/run1/hrf_bench_as_run.py` (sha256 `4ccb1bab…4888de`); its diff against the pre-registered
`falsify/hrf_bench.py` (sha256 `d88356fb…1ed1fb`) is exactly `results/run1/results/harness_fixes.diff`, with the
explanation in `harness_fixes.txt`. Separately, `timeout 11h30m` is not accepted by this VM's `timeout`; the main run
was restarted with the same limit written as `690m` (`logs/main_timeout_error.log`).

## Reproduce

`pip install -r requirements.txt` (versions from the run's `pip_freeze.txt`), clone the authors' repo at
`a3dfa94`, then the commands in `docs/LOR_PROMPT_R1.txt`, or `docker build` with the `Dockerfile` (needs one GPU).
`results.json` holds the headline numbers.

## Agent trace

Raw Claude Code session (personal data removed):
[Foysal348/neurips26-falsification-trace](https://huggingface.co/datasets/Foysal348/neurips26-falsification-trace).
The run itself was executed by Lor on a Lor GPU VM from `docs/LOR_PROMPT_R1.txt`.
