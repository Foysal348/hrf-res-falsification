"""HRF-Res (arXiv 2610.37906), sMNIST, N = 800, final-state logistic readout: is the 26.6-point gap over LIF-Res a
property of the neuron model, or of how much each model was tuned?

Everything that defines the models, the data and the readout is the AUTHORS' code (HRF-Res repo, commit a3dfa94,
imported unchanged from --repo): hrf_res.models.HRFRes / LIFRes, hrf_res.utils.build_model / set_seed,
hrf_res.data.load_dataset / to_sequence, hrf_res.readout.fit_readout (StandardScaler + sklearn LogisticRegression),
and the search sampler scripts/search.py::sample. Only the search driver below is mine.

Protocol (the authors' Appendix A, applied with the SAME budget to both models):
  stage 0  anchors: the released Table 1 configs (HRF-Res 93.64, LIF-Res 67.00), sklearn readout, seeds 42..46.
  stage 1  random search. For each model, two spaces: "author" (the authors' search ranges, configs/search/*.yaml)
           and "wide" (a symmetric widening for both models, below), --n_per_space configs each, drawn from
           --search_seeds (one rng per seed, as scripts/search.py). Each config: one reservoir (set_seed(search seed)),
           features on the 57,000 training images, scored on the authors' stratified 10% validation split
           (train_test_split(..., test_size=0.1, stratify=y, random_state=0)). Screening readout: the same objective as
           sklearn's multinomial L2 logistic regression (StandardScaler, C * sum log-loss + 0.5 ||W||^2, intercept not
           penalised), solved with full-batch L-BFGS on the GPU. Its agreement with sklearn is measured in stage 1b.
  stage 1b fidelity of the screening readout: the top --n_rerank configs per model re-scored on the same validation
           split with the authors' fit_readout (sklearn, max_iter 2000). Selection from here on uses sklearn only.
  stage 2  the top --n_final configs per model (by sklearn validation accuracy) are retrained exactly like
           scripts/train.py: reservoir seeds 42..42+n_seeds-1, sklearn readout on all 57,000 training images,
           accuracy on the 10,000 test images. The selected config of each model is its rank-1 config by validation
           accuracy (decided before any test number exists); the others are reported, never selected.

The "wide" spaces (identical treatment for both models; continuous ranges with hi/lo >= 10 are log-uniform, as the
authors' sampler does):
  shared:  dt [0.01, 0.3], rho [0.5, 1.2], input_scaling [0.1, 10], theta_lif [0.005, 0.5],
           readout_C {1e-3, 1e-2, 1e-1, 1, 10}
  LIF-Res: tau_lo [0.3, 30], tau_hi [10, 3000] (resampled until tau_hi > tau_lo; passed to LIFRes as tau_m = centre,
           tau_m_range = width, so the authors' 1e-3 clamp is never hit), theta_lo [1e-4, 0.05], theta_hi [1e-3, 1]
           (same treatment), connectivity_lif2res {0.1, 0.2, 0.5, 1.0} (the authors search this choice for HRF only)
  HRF-Res: gamma_lo [0.1, 5], gamma_hi [1, 20], epsilon_lo [0.001, 0.3], epsilon_hi [0.01, 2] (same treatment),
           theta_hrf [1e-4, 0.1], connectivity_lif2hrf {0.1, 0.2, 0.5, 1.0}

Usage: python hrf_bench.py --repo ~/HRF-Res --out results --mode all [--gpus 4]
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
p.add_argument("--data_dir", default="data")
p.add_argument("--mode", required=True, choices=["anchors", "search", "shard", "rerank", "final", "summary", "all",
                                                  "readout_check"])
p.add_argument("--models", default="lif_res,hrf_res")
p.add_argument("--spaces", default="author,wide")
p.add_argument("--search_seeds", default="0,1,2")
p.add_argument("--n_per_space", type=int, default=300, help="configs per (model, space), split over the search seeds")
p.add_argument("--n_rerank", type=int, default=12)
p.add_argument("--n_final", type=int, default=3)
p.add_argument("--n_seeds", type=int, default=10)
p.add_argument("--anchor_seeds", type=int, default=5)
p.add_argument("--batch", type=int, default=4096)
p.add_argument("--gpus", type=int, default=1)
p.add_argument("--shard", default="0/1")
p.add_argument("--workers", type=int, default=0, help="parallel sklearn fits (0 = all CPUs // 4)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
REPO = os.path.abspath(os.path.expanduser(args.repo))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import yaml  # noqa: E402
from hrf_res.data import load_dataset, to_sequence  # noqa: E402
from hrf_res.readout import fit_readout  # noqa: E402
from hrf_res.utils import build_model, set_seed  # noqa: E402
from search import sample as authors_sample  # noqa: E402  (scripts/search.py; main() is guarded)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PAPER = {"hrf_res": 93.64, "lif_res": 67.00}
TABLE1 = {m: os.path.join(REPO, "configs", "table1", f"smnist_{m}.yaml") for m in PAPER}
SEARCH = {m: os.path.join(REPO, "configs", "search", f"smnist_{m}.yaml") for m in PAPER}
C_CHOICE = {"choice": [0.001, 0.01, 0.1, 1.0, 10.0]}
WIDE_SHARED = {"dt": [0.01, 0.3], "rho": [0.5, 1.2], "input_scaling": [0.1, 10], "theta_lif": [0.005, 0.5],
               "readout_C": C_CHOICE}
WIDE_PAIRS = {"lif_res": {"tau_m": ([0.3, 30], [10, 3000]), "theta_res": ([1e-4, 0.05], [1e-3, 1.0])},
              "hrf_res": {"gamma": ([0.1, 5], [1, 20]), "epsilon": ([0.001, 0.3], [0.01, 2.0])}}
WIDE_EXTRA = {"lif_res": {"connectivity_lif2res": {"choice": [0.1, 0.2, 0.5, 1.0]}},
              "hrf_res": {"theta_hrf": [1e-4, 0.1], "connectivity_lif2hrf": {"choice": [0.1, 0.2, 0.5, 1.0]}}}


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
    """Training (57,000, the authors' split; the 3,000 held-out images are never used) and test images as GPU
    sequences, in the fixed order scripts/search.py uses (shuffle=False)."""
    if not _DATA:
        tr_loader, te_loader, info = load_dataset("smnist", args.data_dir, 1000, 1000)
        for name, ld in [("train", tr_loader), ("test", te_loader)]:
            xs, ys = [], []
            for x, y in torch.utils.data.DataLoader(ld.dataset, batch_size=2000, shuffle=False):
                xs.append(x)
                ys.append(y.reshape(-1))
            _DATA[name] = (torch.cat(xs), torch.cat(ys).numpy())
        from sklearn.model_selection import train_test_split
        y = _DATA["train"][1]
        _DATA["split"] = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=0)
        _DATA["info"] = info
    return _DATA


@torch.no_grad()
def features(cfg, seed, which):
    """The authors' model.forward on every image of `which`, in batches (features do not depend on the batch)."""
    D = data()
    set_seed(seed)
    model = build_model(cfg, D["info"]["n_inp"], cfg.get("readout_mode", "final"), DEV)
    model.eval()
    X, _ = D[which]
    out, rh, rl = [], [], []
    for i in range(0, len(X), args.batch):
        f, r = model(to_sequence("smnist", X[i:i + args.batch].to(DEV)))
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
    k = int(ytr.max()) + 1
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
                rng = random.Random(1000 * s + (0 if space == "author" else 1) + (0 if m == "lif_res" else 7))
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
        done[t["id"]] = {**t, **r}
        print(f"[{si}/{sn} {k + 1}/{len(todo)}] {t['id']:28s} valid {r['valid_acc']:6.2f}%  {r.get('sec', 0):5.1f}s",
              flush=True)
        jdump(list(done.values()), name)


def search():
    procs = []
    for g in range(args.gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)} if args.gpus > 1 else dict(os.environ)
        cmd = [sys.executable, os.path.abspath(__file__), "--repo", REPO, "--out", args.out, "--data_dir",
               args.data_dir, "--mode", "shard", "--shard", f"{g}/{args.gpus}", "--models", args.models, "--spaces",
               args.spaces, "--search_seeds", args.search_seeds, "--n_per_space", str(args.n_per_space), "--batch",
               str(args.batch)]
        procs.append(subprocess.Popen(cmd, env=env))
    for pr in procs:
        pr.wait()
    rows = []
    for g in range(args.gpus):
        rows += jload(f"stage1_shard{g}of{args.gpus}.json", [])
    jdump(rows, "stage1.json")
    print(f"stage 1: {len(rows)} trials", flush=True)


# --------------------------------------------------------------------------------------------- sklearn (authors')
def _sk_job(job):
    from threadpoolctl import threadpool_limits
    Ftr, ytr, Fte, yte, C = job
    with threadpool_limits(4):  # several fits run in parallel; 4 BLAS threads each
        return fit_readout(Ftr, ytr, Fte, yte, C=C, solver="lbfgs", max_iter=2000)


def pool():
    from concurrent.futures import ThreadPoolExecutor
    n = args.workers or max(1, (os.cpu_count() or 4) // 4)
    # harness fix: threads in the main process instead of worker processes. On this VM the authors' fit_readout
    # (LogisticRegression n_jobs=-1 -> joblib/loky) deadlocks when called inside a pool worker process (fork or
    # spawn); it works in the main process. Same jobs, same function, same number of parallel fits.
    return ThreadPoolExecutor(n)


def rerank():
    rows = jload("stage1.json", [])
    D = data()
    tr, va = D["split"]
    y = D["train"][1]
    out = jload("stage1b.json", [])
    seen = {r["id"] for r in out}
    for m in args.models.split(","):
        top = sorted([r for r in rows if r["model"] == m and not r.get("nonfinite") and "error" not in r],
                     key=lambda r: -r["valid_acc"])[:args.n_rerank]
        jobs, meta = [], []
        for r in top:
            if r["id"] in seen:
                continue
            F, _, _ = features(r["cfg"], r["search_seed"], "train")
            jobs.append((F[tr], y[tr], F[va], y[va], r["cfg"].get("readout_C", 1.0)))
            meta.append(r)
        with pool() as ex:
            for r, (a_tr, a_va) in zip(meta, ex.map(_sk_job, jobs)):
                out.append({**r, "sk_train_acc": a_tr, "sk_valid_acc": a_va})
                print(f"rerank {r['id']:28s} gpu-readout valid {r['valid_acc']:6.2f}%  sklearn valid {a_va:6.2f}%",
                      flush=True)
                jdump(out, "stage1b.json")


def evaluate(cfg, seeds, tag):
    """scripts/train.py: reservoir seed s, sklearn readout on all 57,000 training images, 10,000 test images."""
    D = data()
    jobs, rates = [], []
    for s in seeds:
        Ftr, rt, _ = features(cfg, s, "train")
        Fte, _, _ = features(cfg, s, "test")
        jobs.append((Ftr, D["train"][1], Fte, D["test"][1], cfg.get("readout_C", 1.0)))
        rates.append(rt)
    with pool() as ex:
        res = list(ex.map(_sk_job, jobs))
    accs = [a for _, a in res]
    out = dict(tag=tag, seeds=list(seeds), test_acc=accs, train_acc=[a for a, _ in res], rates=rates,
               mean=float(np.mean(accs)), std=float(np.std(accs)), cfg=cfg)
    print(f"{tag:40s} test {out['mean']:.2f} +/- {out['std']:.2f}  ({len(seeds)} seeds)", flush=True)
    return out


def anchors():
    out = jload("anchors.json", {})
    for m in PAPER:
        if m not in out:
            out[m] = evaluate(base_cfg(m), range(42, 42 + args.anchor_seeds), f"anchor {m} (paper {PAPER[m]})")
            jdump(out, "anchors.json")


def final():
    rows = jload("stage1b.json", [])
    out = jload("final.json", {})
    for m in args.models.split(","):
        ranked = sorted([r for r in rows if r["model"] == m], key=lambda r: -r["sk_valid_acc"])[:args.n_final]
        for rank, r in enumerate(ranked, 1):
            key = f"{m}|rank{rank}"
            if key in out:
                continue
            ev = evaluate(r["cfg"], range(42, 42 + args.n_seeds), f"{m} rank {rank} ({r['id']})")
            out[key] = {**ev, "id": r["id"], "rank": rank, "sk_valid_acc": r["sk_valid_acc"], "space": r["space"]}
            jdump(out, "final.json")


def readout_check():
    """Agreement of the GPU screening readout with sklearn on the anchors (released configs), validation split."""
    D = data()
    tr, va = D["split"]
    y = D["train"][1]
    res = {}
    for m in PAPER:
        cfg = base_cfg(m)
        F, _, _ = features(cfg, 0, "train")
        g = gpu_logreg_acc(F[tr], y[tr], F[va], y[va], cfg["readout_C"])
        s = fit_readout(F[tr], y[tr], F[va], y[va], C=cfg["readout_C"], solver="lbfgs", max_iter=2000)
        res[m] = dict(gpu_valid=g[1], sklearn_valid=s[1], gpu_train=g[0], sklearn_train=s[0])
        print(f"readout check {m}: valid gpu {g[1]:.2f}% vs sklearn {s[1]:.2f}%", flush=True)
    jdump(res, "readout_check.json")


def summary():
    """The pre-registered rule (README): H = max(paper HRF-Res 93.64, my selected HRF-Res test mean);
    L = my selected LIF-Res test mean (rank 1 by validation); FALSIFIED if H - L < 10, or if HRF-Res < 90."""
    fin = jload("final.json", {})
    anc = jload("anchors.json", {})
    st1 = jload("stage1.json", [])
    lines = ["SUMMARY"]
    for m in PAPER:
        if m in anc:
            a = anc[m]
            lines.append(f"anchor {m}: {a['mean']:.2f} +/- {a['std']:.2f} (paper {PAPER[m]})")
    for key in sorted(fin):
        f = fin[key]
        lines.append(f"{key:16s} {f['id']:28s} space {f['space']:6s} sklearn valid {f['sk_valid_acc']:.2f}  "
                     f"test {f['mean']:.2f} +/- {f['std']:.2f} (n={len(f['test_acc'])})")
    # per-search-seed view: what one authors'-protocol search (100 configs, one seed) would have selected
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
        # seed uncertainty of the gap: both arms use reservoir seeds 42.., paired by seed
        d = np.array(hrf["test_acc"]) - np.array(lif["test_acc"])
        se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
        shift = H - hrf["mean"]
        hi95 = float(d.mean() + shift + 1.96 * se)
        lo95 = float(d.mean() + shift - 1.96 * se)
        a_h, a_l = anc.get("hrf_res"), anc.get("lif_res")
        anchors_ok = (a_h is not None and a_l is not None and abs(a_h["mean"] - PAPER["hrf_res"]) <= 1.0
                      and abs(a_l["mean"] - PAPER["lif_res"]) <= 3.0)
        hrf_low = hrf["mean"] < 90 or (a_h is not None and a_h["mean"] < 90)
        if hrf_low or gap < 10:
            v = "FALSIFIED"
        elif not anchors_ok:
            v = "INCONCLUSIVE (anchors do not reproduce the paper)"
        else:
            v = "NOT FALSIFIED"
        if v == "FALSIFIED" and not anchors_ok and not hrf_low:
            v = "INCONCLUSIVE (gap < 10 but anchors do not reproduce the paper)"
        lines.append(f"RULE: H = max(93.64, {hrf['mean']:.2f}) = {H:.2f}; L = {L:.2f}; H - L = {gap:.2f} "
                     f"(paired 95% CI [{lo95:.2f}, {hi95:.2f}]); HRF-Res < 90 (selected or released): {hrf_low}; "
                     f"anchors reproduce paper: {anchors_ok}")
        lines.append(f"VERDICT: {v}" + ("" if v != "FALSIFIED" else
                                        f" (strength: {'strong' if (hi95 < 10 or hrf_low) else 'weak, CI crosses 10'})"))
    print("\n".join(lines), flush=True)
    with open(os.path.join(args.out, "SUMMARY.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    print("ENV", json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, device=DEV,
                                 gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else None,
                                 tf32=torch.backends.cuda.matmul.allow_tf32, cpus=os.cpu_count())), flush=True)
    steps = {"anchors": [anchors], "search": [search], "shard": [shard], "rerank": [rerank], "final": [final],
             "summary": [summary], "readout_check": [readout_check],
             "all": [readout_check, anchors, search, rerank, final, summary]}[args.mode]
    for fn in steps:
        print(f"\n=== {fn.__name__} ===", flush=True)
        fn()
    print("DONE", args.mode, flush=True)
