# HRF-Res (arXiv 2610.37906): is the 26.6-point sMNIST gap over LIF-Res a property of the neuron, or of the tuning?

**Status: decision rule fixed and pushed before any run. No result yet.**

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
