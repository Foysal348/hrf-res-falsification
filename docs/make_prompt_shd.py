"""Builds docs/LOR_PROMPT_SHD.txt (HRF-Res, SHD run) with the exact harness and its sha256."""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
code = open(os.path.join(ROOT, "falsify", "hrf_bench_shd.py"), encoding="utf-8").read()
sha = hashlib.sha256(code.encode()).hexdigest()

P = f"""HRF-Res job (arXiv 2610.37906), SHD run: an equal-budget tuning test of HRF-Res vs LIF-Res on SHD. Please do exactly this. Cost matters: keep the VM count, size and lifetime to what is written here.

VM: exactly ONE VM with 4x H100 80GB (if not offered: 4x A100 80GB), 64 vCPUs, 192 GiB RAM, 100 GiB disk, nonpreemptible, internet on, expiry 90 minutes. All 4 GPUs are used at once (8 search processes, 2 per GPU), so the run takes well under an hour. Create it once; do not retry or re-issue a create command while one is pending. Report `nproc`, `free -g` and `nvidia-smi` once.
Communication: one short message after the smoke (the numbers asked for in step 2), then nothing until the end. Do not poll or post progress updates. A shell watcher may save the partial artifact (step 3) without you.

STEP 1 - setup:
```
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3.12-venv git wget
python3 -m venv /opt/hrf && source /opt/hrf/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q scikit-learn==1.6.1 threadpoolctl==3.5.0 pyyaml==6.0.2 numpy==2.2.6 scipy==1.15.3 tqdm h5py
git clone -q https://github.com/AuroraMicheli/HRF-Res ~/HRF-Res
cd ~/HRF-Res && git checkout -q a3dfa947110592c3ebdd43c9871034ceafb188dd && git log -1 --format='%H %ad %s'
mkdir -p ~/shd/falsify ~/shd/results ~/shd/logs ~/shd/data/SHD && cd ~/shd
pip freeze > results/pip_freeze.txt; nvidia-smi -q > results/nvidia_smi_q.txt; lscpu > results/lscpu.txt
```
SHD data (the Zenke lab's Spiking Heidelberg Digits, as named in the authors' README): download shd_train.h5.gz and shd_test.h5.gz from https://zenkelab.org/datasets/ (if that base does not serve them, https://compneuro.net/datasets/), check them against the md5sums.txt published in the same place, gunzip them into ~/shd/data/SHD/ (shd_train.h5, shd_test.h5). Record the URLs and md5 results in results/data_source.txt.
Save the file below as ~/shd/falsify/hrf_bench_shd.py EXACTLY as given (do not edit it), then `sha256sum falsify/hrf_bench_shd.py`. Expected:
   {sha}  falsify/hrf_bench_shd.py

STEP 2 - smoke (tiny sizes, separate output dir):
```
cd ~/shd && source /opt/hrf/bin/activate
timeout 20m python falsify/hrf_bench_shd.py --repo ~/HRF-Res --data_dir ~/shd/data --out smoke --mode all --gpus 4 \\
  --n_per_space 4 --n_rerank 2 --n_final 1 --n_seeds 2 --anchor_seeds 1 2>&1 | tee logs/smoke.log
```
It must end with `DONE all` and print a SUMMARY with a VERDICT line (the smoke verdict means nothing; ignore it).
From logs/smoke.log report: W = "wall sec per config (all processes)" and S = "median sec/config per process" (both on the `stage 1:` line), F = the median of the `sklearn fit <x>s` lines, and the readout check lines.
Projection for the main run, in hours: P = (400*W + 200*S + 100*F/max(1, nproc//4)) / 3600.
If P > 0.75, do NOT start step 3: stop, report the numbers to me and delete the VM. Otherwise start step 3 at once (no need to wait for me).
If the smoke fails ONLY because of a bug in my driver (e.g. a wrong attribute name, a shape mismatch, an import path, a dtype or device error, a JSON key error), you may fix that bug in falsify/hrf_bench_shd.py, with these limits:
 - never change anything that decides the result: the search spaces and their ranges, n_per_space / n_rerank / n_final / n_seeds, the seeds, the validation split, the selection rule (rank 1 by sklearn validation), the readout objective, the summary() rule and thresholds;
 - never edit any file of the authors' repo;
 - save the change as `diff -u <original> falsify/hrf_bench_shd.py > results/harness_fixes.diff`, explain each change in results/harness_fixes.txt, and re-run the smoke until it passes.
If the failure is in the authors' code, the data or the environment and you cannot fix it within those limits, stop, report the full traceback to me and delete the VM.

STEP 3 - main run (write the time limit in minutes; `timeout` on these VMs does not accept "2h30m"):
```
cd ~/shd && source /opt/hrf/bin/activate
timeout 60m python falsify/hrf_bench_shd.py --repo ~/HRF-Res --data_dir ~/shd/data --out results --mode all --gpus 4 2>&1 | tee logs/main.log
```
Every ~30 min a shell loop (not you) refreshes the artifact: `tar czf shd_partial.tgz results logs falsify smoke` saved as a Lor artifact (overwrite the previous one). Each stage writes its JSON atomically and re-running the same command resumes from them; if the main run dies, re-run the same command once and report what happened.

STEP 4 - delivery:
```
sha256sum falsify/hrf_bench_shd.py > results/sha256.txt
tar czf shd_final.tgz results logs falsify smoke
```
Save shd_final.tgz as a Lor artifact, paste into the chat the full results/SUMMARY.txt, the lines of logs/main.log that start with `ENV`, `data:`, `anchor`, `readout check`, `stage 1:` or `=== `, and results/harness_fixes.txt if it exists. Then delete the VM at once and report the VM's total cost.

----- falsify/hrf_bench_shd.py -----
{code}
----- end of falsify/hrf_bench_shd.py -----
"""
with open(os.path.join(ROOT, "docs", "LOR_PROMPT_SHD.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(P)
print(sha)
