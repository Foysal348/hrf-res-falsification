"""HRF-Res (arXiv 2610.37906), SHD, N = 3000, final-state logistic readout: does the 10.5-point SHD gap over LIF-Res
(83.48 vs 72.95, Table 1) survive equal tuning? Companion of hrf_bench.py (sMNIST, run 1), same protocol.

Everything that defines the models, the data and the readout is the AUTHORS' code (HRF-Res repo, commit a3dfa94,
imported unchanged from --repo): hrf_res.models.HRFRes / LIFRes, hrf_res.utils.build_model / set_seed,
hrf_res.data.load_dataset (SHDDataset: 250 bins over 1.4 s, 700 channels), hrf_res.readout.fit_readout
(StandardScaler + sklearn LogisticRegression), and the search sampler scripts/search.py::sample. Only this driver is mine.

Protocol (the authors' Appendix A, applied with the SAME budget to both models):
  stage 0  anchors: the released Table 1 configs (configs/table1/shd_*.yaml: HRF-Res 83.48, LIF-Res 72.95), sklearn
           readout, seeds 42..46.
  stage 1  random search. For each model, two spaces: "author" (configs/search/shd_*.yaml) and "wide" (a symmetric
           widening for both models, below), --n_per_space configs each, drawn from --search_seeds. Each config: one
           reservoir (set_seed(search seed)), features on the 8,156 SHD training samples, scored on a stratified 10%
           validation split of the training set (train_test_split(..., test_size=0.1, stratify=y, random_state=0),
           exactly what scripts/search.py does). The test set is never touched in stages 1 and 1b. Screening readout:
           sklearn's objective solved on the GPU (as in hrf_bench.py); its agreement with sklearn is measured.
  stage 1b the top --n_rerank configs per model re-scored on the same split with the authors' fit_readout (sklearn).
  stage 2  the top --n_final configs per model (by sklearn validation accuracy): reservoir seeds 42..42+n_seeds-1,
           sklearn readout on all 8,156 training samples, accuracy on the 2,264 test samples (scripts/train.py).
           The selected config of each model is its rank-1 config by validation accuracy.

Decision rule (fixed before the run; see README "SHD run"):
  H = max(83.48, my selected HRF-Res test mean); L = my selected LIF-Res test mean.
  FALSIFIED if H - L < 5 (the claim card's "within a few points"; the card's example threshold of 10 is not used on
  SHD because the reported SHD gap, 10.53, is already almost at it). Strong if the paired 95% interval of H - L is
  entirely below 5, weak if it crosses 5. NOT FALSIFIED if H - L >= 5. INCONCLUSIVE if the anchors do not reproduce
  the paper (HRF-Res outside 83.48 +/- 1, LIF-Res outside 72.95 +/- 3). H - L against 10 is reported, not deciding.

The "wide" spaces (identical treatment for both models; continuous ranges with hi/lo >= 10 are log-uniform, as the
authors' sampler does):
  shared:  dt [0.02, 1.0], rho [0.5, 1.5], input_scaling [0.01, 2], theta_lif [0.01, 1], input_density [0.02, 0.3],
           readout_C {1e-3, 1e-2, 1e-1, 1, 10}, encoder->reservoir connectivity {0.1, 0.2, 0.5, 1.0}
           (the authors search input_density and connectivity for HRF-Res only)
  LIF-Res: tau_lo [0.3, 30], tau_hi [10, 3000], theta_lo [1e-4, 0.05], theta_hi [1e-3, 1] (resampled until hi > lo,
           passed as centre = (lo+hi)/2 and width = hi-lo, so the authors' 1e-3 clamp is never hit)
  HRF-Res: gamma_lo [0.005, 0.5], gamma_hi [0.05, 5], epsilon_lo [0.001, 0.1], epsilon_hi [0.01, 1] (same
           treatment), theta_hrf [1e-4, 0.1]

Speed (no effect on any number): --procs_per_gpu search processes share each GPU; anchors and the readout check run
in the main process while the search runs; sklearn fits run in a thread pool (the authors' fit_readout deadlocked in
worker processes on the Lor VM in run 1); in stage 2 each fit starts as soon as its features exist. Inputs are kept
as uint8 spike counts (asserted <= 255) and converted to float32 on the GPU, which gives the same tensors as the
authors' float frames.

Usage: python hrf_bench_shd.py --repo ~/HRF-Res --data_dir data --out results_shd --mode all [--gpus 1]
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True, help="path of the authors' HRF-Res checkout (commit a3dfa94)")
p.add_argument("--out", required=True)
p.add_argument("--data_dir", default="data", help="must contain SHD/shd_train.h5 and SHD/shd_test.h5")
p.add_argument("--mode", required=True, choices=["anchors", "search", "shard", "rerank", "final", "summary", "all",
                                                 "readout_check"])
p.add_argument("--models", default="lif_res,hrf_res")
p.add_argument("--spaces", default="author,wide")
p.add_argument("--search_seeds", default="0,1,2")
p.add_argument("--n_per_space", type=int, default=100, help="configs per (model, space), split over the search seeds")
p.add_argument("--n_rerank", type=int, default=12)
p.add_argument("--n_final", type=int, default=3)
p.add_argument("--n_seeds", type=int, default=10)
p.add_argument("--anchor_seeds", type=int, default=5)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--gpus", type=int, default=1)
p.add_argument("--procs_per_gpu", type=int, default=2)
p.add_argument("--shard", default="0/1")
p.add_argument("--workers", type=int, default=0, help="parallel sklearn fits (0 = all CPUs // 4)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
REPO = os.path.abspath(os.path.expanduser(args.repo))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import yaml  # noqa: E402
from hrf_res.data import load_dataset  # noqa: E402
from hrf_res.readout import fit_readout  # noqa: E402
from hrf_res.utils import build_model, set_seed  # noqa: E402
from search import sample as authors_sample  # noqa: E402  (scripts/search.py; main() is guarded)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATASET = "shd"
PAPER = {"hrf_res": 83.48, "lif_res": 72.95}
THRESH = 5.0
TABLE1 = {m: os.path.join(REPO, "configs", "table1", f"shd_{m}.yaml") for m in PAPER}
SEARCH = {m: os.path.join(REPO, "configs", "search", f"shd_{m}.yaml") for m in PAPER}
C_CHOICE = {"choice": [0.001, 0.01, 0.1, 1.0, 10.0]}
CONN = {"choice": [0.1, 0.2, 0.5, 1.0]}
WIDE_SHARED = {"dt": [0.02, 1.0], "rho": [0.5, 1.5], "input_scaling": [0.01, 2.0], "theta_lif": [0.01, 1.0],
               "input_density": [0.02, 0.3], "readout_C": C_CHOICE}
WIDE_PAIRS = {"lif_res": {"tau_m": ([0.3, 30], [10, 3000]), "theta_res": ([1e-4, 0.05], [1e-3, 1.0])},
              "hrf_res": {"gamma": ([0.005, 0.5], [0.05, 5]), "epsilon": ([0.001, 0.1], [0.01, 1.0])}}
WIDE_EXTRA = {"lif_res": {"connectivity_lif2res": CONN},
              "hrf_res": {"theta_hrf": [1e-4, 0.1], "connectivity_lif2hrf": CONN}}


def jdump(obj, name):
    tmp = os.path.join(args.out, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, os.path.join(args.out, name))


def jload(name, default=None):
    f = os.path.join(args.out, name)
    return json.load(open(f)) if os.path.exists(f) else default


def base_cfg(model):
    return yaml.safe_load(open(TABLE1[model]))


def draw(model, space, rng):
    """One configuration. 'author' = the authors' sampler on their ranges; 'wide' = the symmetric widening."""
    if space == "author":
        return authors_sample(yaml.safe_load(open(SEARCH[model]))["space"], rng)
    cfg = authors_sample({**WIDE_SHARED, **WIDE_EXTRA[model]}, rng)
    for name, (lo_rng, hi_rng) in WIDE_PAIRS[model].items():
        while True:
            lo = authors_sample({"x": lo_rng}, rng)["x"]
            hi = authors_sample({"x": hi_rng}, rng)["x"]
            if hi > lo * 1.0001:
                break
        cfg[name], cfg[f"{name}_range"] = (lo + hi) / 2.0, hi - lo
        cfg[f"{name}_lo"], cfg[f"{name}_hi"] = lo, hi
    return cfg


# ------------------------------------------------------------------------------------------------------------ data
_DATA = {}


def data():
    """All SHD training (8,156) and test (2,264) samples from the authors' SHDDataset (num_steps 250, max_time 1.4),
    in file order (scripts/search.py iterates the training set with shuffle=False). Kept as uint8 counts."""
    if not _DATA:
        b = base_cfg("hrf_res")
        tr_loader, te_loader, info = load_dataset(DATASET, args.data_dir, 256, 256, num_steps=b.get("num_steps"),
                                                  max_time=b.get("max_time", 1.4))
        for name, ld in [("train", tr_loader), ("test", te_loader)]:
            xs, ys = [], []
            for x, y in torch.utils.data.DataLoader(ld.dataset, batch_size=512, shuffle=False):
                assert float(x.max()) <= 255 and float(x.min()) >= 0 and torch.equal(x, x.round())
                xs.append(x.to(torch.uint8))
                ys.append(y.reshape(-1))
            _DATA[name] = (torch.cat(xs), torch.cat(ys).numpy())
        from sklearn.model_selection import train_test_split
        y = _DATA["train"][1]
        _DATA["split"] = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=0)
        _DATA["info"] = info
        print(f"data: train {tuple(_DATA['train'][0].shape)}, test {tuple(_DATA['test'][0].shape)}, "
              f"classes {len(set(y.tolist()))}", flush=True)
    return _DATA


@torch.no_grad()
def features(cfg, seed, which):
    """The authors' model.forward on every sample of `which`, in batches (features do not depend on the batch)."""
    D = data()
    set_seed(seed)
    model = build_model(cfg, D["info"]["n_inp"], cfg.get("readout_mode", "final"), DEV)
    model.eval()
    X, _ = D[which]
    out, rh, rl = [], [], []
    for i in range(0, len(X), args.batch):
        f, r = model(X[i:i + args.batch].to(DEV).float())  # to_sequence('shd', x) is the identity
        out.append(f.float().cpu())
        if r:
            rh.append(float(r["r_hrf"]) * len(f))
            rl.append(float(r["r_lif"]) * len(f))
    F = torch.cat(out).numpy()
    rates = dict(r_res=sum(rh) / len(X), r_enc=sum(rl) / len(X)) if rh else {}
    return F, rates, model


# ----------------------------------------------------------------------------------------------- screening readout
def gpu_logreg_acc(Ftr, ytr, Fva, yva, C, max_iter=500):
    """sklearn's multinomial objective (StandardScaler; C * sum_i logloss + 0.5 ||W||^2; free intercept), L-BFGS."""
    Xtr = torch.tensor(Ftr, dtype=torch.float64, device=DEV)
    Xva = torch.tensor(Fva, dtype=torch.float64, device=DEV)
    mu, sd = Xtr.mean(0), Xtr.std(0, unbiased=False)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    ytr_t = torch.tensor(ytr, device=DEV, dtype=torch.long)
    k = int(max(ytr.max(), yva.max())) + 1
    W = torch.zeros(Xtr.shape[1], k, dtype=torch.float64, device=DEV, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float64, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, tolerance_grad=1e-6, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = C * torch.nn.functional.cross_entropy(Xtr @ W + b, ytr_t, reduction="sum") + 0.5 * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        acc_tr = float(((Xtr @ W + b).argmax(1).cpu().numpy() == ytr).mean() * 100)
        acc_va = float(((Xva @ W + b).argmax(1).cpu().numpy() == yva).mean() * 100)
    return acc_tr, acc_va


def screen_one(model_name, cfg, seed):
    D = data()
    tr, va = D["split"]
    t0 = time.time()
    F, rates, _ = features(cfg, seed, "train")
    y = D["train"][1]
    if not np.isfinite(F).all():
        return dict(valid_acc=0.0, train_acc=0.0, nonfinite=True, rates=rates, sec=time.time() - t0)
    acc_tr, acc_va = gpu_logreg_acc(F[tr], y[tr], F[va], y[va], cfg.get("readout_C", 1.0))
    return dict(valid_acc=acc_va, train_acc=acc_tr, nonfinite=False, rates=rates, sec=time.time() - t0)


def plan():
    """The full, deterministic list of stage-1 trials (model, space, search seed, index, config)."""
    trials = []
    seeds = [int(s) for s in args.search_seeds.split(",")]
    for m in args.models.split(","):
        for space in args.spaces.split(","):
            per = [args.n_per_space // len(seeds) + (1 if i < args.n_per_space % len(seeds) else 0)
                   for i in range(len(seeds))]
            for s, n in zip(seeds, per):
                rng = random.Random(1000 * s + (0 if space == "author" else 1) + (0 if m == "lif_res" else 7) + 50)
                for i in range(n):
                    cfg = {**base_cfg(m), **draw(m, space, rng)}
                    trials.append(dict(id=f"{m}|{space}|s{s}|{i}", model=m, space=space, search_seed=s, cfg=cfg))
    return trials


def shard():
    si, sn = map(int, args.shard.split("/"))
    todo = plan()[si::sn]
    name = f"stage1_shard{si}of{sn}.json"
    done = {r["id"]: r for r in jload(name, [])}
    for k, t in enumerate(todo):
        if t["id"] in done:
            continue
        try:
            r = screen_one(t["model"], t["cfg"], t["search_seed"])
        except Exception as e:  # noqa: BLE001  (record, keep going)
            r = dict(valid_acc=0.0, error=repr(e)[:300])
        done[t["id"]] = {**t, **r, "t_end": time.time()}
        print(f"[{si}/{sn} {k + 1}/{len(todo)}] {t['id']:28s} valid {r['valid_acc']:6.2f}%  {r.get('sec', 0):5.1f}s",
              flush=True)
        jdump(list(done.values()), name)


def search_start():
    n = args.gpus * args.procs_per_gpu
    procs = []
    for k in range(n):
        g = k % args.gpus
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)} if args.gpus > 1 else dict(os.environ)
        cmd = [sys.executable, os.path.abspath(__file__), "--repo", REPO, "--out", args.out, "--data_dir",
               args.data_dir, "--mode", "shard", "--shard", f"{k}/{n}", "--models", args.models, "--spaces",
               args.spaces, "--search_seeds", args.search_seeds, "--n_per_space", str(args.n_per_space), "--batch",
               str(args.batch)]
        procs.append(subprocess.Popen(cmd, env=env))
    return procs, n


def search_finish(procs, n):
    for pr in procs:
        pr.wait()
    rows = []
    for k in range(n):
        rows += jload(f"stage1_shard{k}of{n}.json", [])
    jdump(rows, "stage1.json")
    secs = [r["sec"] for r in rows if "sec" in r]
    ends = [r["t_end"] for r in rows if "t_end" in r]
    wall = (max(ends) - min(ends)) / max(1, len(ends) - 1) if len(ends) > 1 else float("nan")
    print(f"stage 1: {len(rows)} trials; median sec/config per process {np.median(secs) if secs else float('nan'):.2f}; "
          f"wall sec per config (all processes) {wall:.2f}", flush=True)


def search():
    search_finish(*search_start())


# --------------------------------------------------------------------------------------------- sklearn (authors')
def _sk_job(job):
    from threadpoolctl import threadpool_limits
    Ftr, ytr, Fte, yte, C = job
    t0 = time.time()
    with threadpool_limits(4):  # several fits run in parallel; 4 BLAS threads each
        a = fit_readout(Ftr, ytr, Fte, yte, C=C, solver="lbfgs", max_iter=2000)
    print(f"  sklearn fit {time.time() - t0:.1f}s", flush=True)
    return a


def pool():
    from concurrent.futures import ThreadPoolExecutor
    n = args.workers or max(1, (os.cpu_count() or 4) // 4)
    return ThreadPoolExecutor(n)


def rerank():
    rows = jload("stage1.json", [])
    D = data()
    tr, va = D["split"]
    y = D["train"][1]
    out = jload("stage1b.json", [])
    seen = {r["id"] for r in out}
    with pool() as ex:
        futs = []
        for m in args.models.split(","):
            top = sorted([r for r in rows if r["model"] == m and not r.get("nonfinite") and "error" not in r],
                         key=lambda r: -r["valid_acc"])[:args.n_rerank]
            for r in top:
                if r["id"] in seen:
                    continue
                F, _, _ = features(r["cfg"], r["search_seed"], "train")
                futs.append((r, ex.submit(_sk_job, (F[tr], y[tr], F[va], y[va], r["cfg"].get("readout_C", 1.0)))))
        for r, fu in futs:
            a_tr, a_va = fu.result()
            out.append({**r, "sk_train_acc": a_tr, "sk_valid_acc": a_va})
            print(f"rerank {r['id']:28s} gpu-readout valid {r['valid_acc']:6.2f}%  sklearn valid {a_va:6.2f}%",
                  flush=True)
            jdump(out, "stage1b.json")


def evaluate(cfg, seeds, tag, ex):
    """scripts/train.py: reservoir seed s, sklearn readout on all training samples, accuracy on the test samples.
    Returns a function that collects the result (fits run in `ex` while the next features are computed)."""
    D = data()
    futs, rates = [], []
    for s in seeds:
        Ftr, rt, _ = features(cfg, s, "train")
        Fte, _, _ = features(cfg, s, "test")
        futs.append(ex.submit(_sk_job, (Ftr, D["train"][1], Fte, D["test"][1], cfg.get("readout_C", 1.0))))
        rates.append(rt)

    def collect():
        res = [f.result() for f in futs]
        accs = [a for _, a in res]
        out = dict(tag=tag, seeds=list(seeds), test_acc=accs, train_acc=[a for a, _ in res], rates=rates,
                   mean=float(np.mean(accs)), std=float(np.std(accs)), cfg=cfg)
        print(f"{tag:40s} test {out['mean']:.2f} +/- {out['std']:.2f}  ({len(seeds)} seeds)", flush=True)
        return out
    return collect


def anchors():
    out = jload("anchors.json", {})
    with pool() as ex:
        pend = {m: evaluate(base_cfg(m), range(42, 42 + args.anchor_seeds), f"anchor {m} (paper {PAPER[m]})", ex)
                for m in PAPER if m not in out}
        for m, collect in pend.items():
            out[m] = collect()
            jdump(out, "anchors.json")


def final():
    rows = jload("stage1b.json", [])
    out = jload("final.json", {})
    with pool() as ex:
        pend = []
        for m in args.models.split(","):
            ranked = sorted([r for r in rows if r["model"] == m], key=lambda r: -r["sk_valid_acc"])[:args.n_final]
            for rank, r in enumerate(ranked, 1):
                key = f"{m}|rank{rank}"
                if key in out:
                    continue
                collect = evaluate(r["cfg"], range(42, 42 + args.n_seeds), f"{m} rank {rank} ({r['id']})", ex)
                pend.append((key, r, rank, collect))
        for key, r, rank, collect in pend:
            ev = collect()
            out[key] = {**ev, "id": r["id"], "rank": rank, "sk_valid_acc": r["sk_valid_acc"], "space": r["space"]}
            jdump(out, "final.json")


def readout_check():
    """Agreement of the GPU screening readout with sklearn on the anchors (released configs), validation split."""
    if jload("readout_check.json"):
        return
    D = data()
    tr, va = D["split"]
    y = D["train"][1]
    res = {}
    for m in PAPER:
        cfg = base_cfg(m)
        F, _, _ = features(cfg, 0, "train")
        g = gpu_logreg_acc(F[tr], y[tr], F[va], y[va], cfg["readout_C"])
        s = _sk_job((F[tr], y[tr], F[va], y[va], cfg["readout_C"]))
        res[m] = dict(gpu_valid=g[1], sklearn_valid=s[1], gpu_train=g[0], sklearn_train=s[0])
        print(f"readout check {m}: valid gpu {g[1]:.2f}% vs sklearn {s[1]:.2f}%", flush=True)
    jdump(res, "readout_check.json")


def summary():
    """The pre-registered rule (README "SHD run"): H = max(paper HRF-Res 83.48, my selected HRF-Res test mean);
    L = my selected LIF-Res test mean (rank 1 by validation); FALSIFIED if H - L < 5."""
    fin = jload("final.json", {})
    anc = jload("anchors.json", {})
    st1 = jload("stage1.json", [])
    lines = ["SUMMARY (SHD)"]
    for m in PAPER:
        if m in anc:
            a = anc[m]
            lines.append(f"anchor {m}: {a['mean']:.2f} +/- {a['std']:.2f} (paper {PAPER[m]})")
    for key in sorted(fin):
        f = fin[key]
        lines.append(f"{key:16s} {f['id']:28s} space {f['space']:6s} sklearn valid {f['sk_valid_acc']:.2f}  "
                     f"test {f['mean']:.2f} +/- {f['std']:.2f} (n={len(f['test_acc'])})")
    for m in PAPER:
        for space in ("author", "wide"):
            for s in sorted({r["search_seed"] for r in st1}):
                rs = [r for r in st1 if r["model"] == m and r["space"] == space and r["search_seed"] == s]
                if rs:
                    best = max(rs, key=lambda r: r["valid_acc"])
                    nf = sum(1 for r in rs if r.get("nonfinite"))
                    lines.append(f"stage1 {m:8s} {space:6s} seed {s}: {len(rs)} configs, best screening valid "
                                 f"{best['valid_acc']:.2f}% ({best['id']}), non-finite {nf}")
    if "lif_res|rank1" in fin and "hrf_res|rank1" in fin:
        hrf, lif = fin["hrf_res|rank1"], fin["lif_res|rank1"]
        H = max(PAPER["hrf_res"], hrf["mean"])
        L = lif["mean"]
        gap = H - L
        d = np.array(hrf["test_acc"]) - np.array(lif["test_acc"])  # paired by reservoir seed
        se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
        shift = H - hrf["mean"]
        hi95 = float(d.mean() + shift + 1.96 * se)
        lo95 = float(d.mean() + shift - 1.96 * se)
        a_h, a_l = anc.get("hrf_res"), anc.get("lif_res")
        anchors_ok = (a_h is not None and a_l is not None and abs(a_h["mean"] - PAPER["hrf_res"]) <= 1.0
                      and abs(a_l["mean"] - PAPER["lif_res"]) <= 3.0)
        if not anchors_ok:
            v = "INCONCLUSIVE (anchors do not reproduce the paper)"
        elif gap < THRESH:
            v = f"FALSIFIED (strength: {'strong' if hi95 < THRESH else 'weak, CI crosses 5'})"
        else:
            v = "NOT FALSIFIED"
        lines.append(f"RULE: H = max(83.48, {hrf['mean']:.2f}) = {H:.2f}; L = {L:.2f}; H - L = {gap:.2f} "
                     f"(paired 95% CI [{lo95:.2f}, {hi95:.2f}]); threshold {THRESH}; anchors reproduce paper: "
                     f"{anchors_ok}; also reported: H - L < 10: {gap < 10}")
        lines.append(f"VERDICT: {v}")
    print("\n".join(lines), flush=True)
    with open(os.path.join(args.out, "SUMMARY.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def run_all():
    """Stage 1 search processes start first; the readout check and the anchors run in this process meanwhile."""
    print("\n=== search (started) ===", flush=True)
    procs, n = search_start()
    print("\n=== readout_check ===", flush=True)
    readout_check()
    print("\n=== anchors ===", flush=True)
    anchors()
    print("\n=== search (wait) ===", flush=True)
    search_finish(procs, n)
    for fn in (rerank, final, summary):
        print(f"\n=== {fn.__name__} ===", flush=True)
        fn()


if __name__ == "__main__":
    print("ENV", json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, device=DEV,
                                 gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else None,
                                 tf32=torch.backends.cuda.matmul.allow_tf32, cpus=os.cpu_count())), flush=True)
    if args.mode == "all":
        run_all()
    else:
        steps = {"anchors": [anchors], "search": [search], "shard": [shard], "rerank": [rerank], "final": [final],
                 "summary": [summary], "readout_check": [readout_check]}[args.mode]
        for fn in steps:
            print(f"\n=== {fn.__name__} ===", flush=True)
            fn()
    print("DONE", args.mode, flush=True)
