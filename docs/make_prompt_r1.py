"""Builds docs/LOR_PROMPT_R1.txt (HRF-Res run 1) with the exact harness and its sha256."""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
code = open(os.path.join(ROOT, "falsify", "hrf_bench.py"), encoding="utf-8").read()
sha = hashlib.sha256(code.encode()).hexdigest()

P = f"""HRF-Res job (arXiv 2610.37906), run 1: an equal-budget tuning test of HRF-Res vs LIF-Res on sMNIST. Please do exactly this.

VM: ONE GPU VM with 1x H100 80GB (if not offered: 1x A100 80GB). 16 vCPUs and 64 GiB RAM are enough. Nonpreemptible, internet on, expiry 13 hours. Use --gpus 1 below. Put all steps in ONE run so it finishes and the VM can be deleted without me. Report `nproc`, `free -g` and `nvidia-smi`.

STEP 1 - setup:
```
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3.12-venv git
python3 -m venv /opt/hrf && source /opt/hrf/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q scikit-learn==1.6.1 threadpoolctl==3.5.0 pyyaml==6.0.2 numpy==2.2.6 scipy==1.15.3 tqdm
git clone -q https://github.com/AuroraMicheli/HRF-Res ~/HRF-Res
cd ~/HRF-Res && git checkout -q a3dfa947110592c3ebdd43c9871034ceafb188dd && git log -1 --format='%H %ad %s'
mkdir -p ~/r1/falsify ~/r1/results ~/r1/logs && cd ~/r1
pip freeze > results/pip_freeze.txt; nvidia-smi -q > results/nvidia_smi_q.txt; lscpu > results/lscpu.txt
```
Save the file below as ~/r1/falsify/hrf_bench.py EXACTLY as given (do not edit it), then `sha256sum falsify/hrf_bench.py`. Expected:
   {sha}  falsify/hrf_bench.py

STEP 2 - smoke (tiny sizes, separate output dir, about 10-20 min):
```
timeout 2h python falsify/hrf_bench.py --repo ~/HRF-Res --data_dir ~/r1/data --out smoke --mode all --gpus 1 \\
  --n_per_space 8 --n_rerank 2 --n_final 1 --n_seeds 2 --anchor_seeds 1 2>&1 | tee logs/smoke.log
```
It must end with `DONE all` and print a SUMMARY with a VERDICT line (the smoke verdict means nothing; ignore it).
From logs/smoke.log take the median of the per-config seconds printed in the stage-1 lines (`valid ...%  <sec>s`) and report it. The main run screens 1200 configs, so projected stage-1 hours = 1200 x median / 3600 (+ about 1.5 h for rerank, final and anchors). If that projection exceeds 11 hours, do NOT start step 3: stop, report the numbers to me and delete the VM.
If the smoke fails ONLY because of a bug in my driver (e.g. a wrong attribute name, a shape mismatch, an import path, a dtype or device error, a JSON key error), you may fix that bug in falsify/hrf_bench.py, with these limits:
 - never change anything that decides the result: the search spaces and their ranges, n_per_space / n_rerank / n_final / n_seeds, the seeds, the validation split, the selection rule (rank 1 by sklearn validation), the readout objective, the summary() rule and thresholds;
 - never edit any file of the authors' repo;
 - save the change as `diff -u <original> falsify/hrf_bench.py > results/harness_fixes.diff`, explain each change in results/harness_fixes.txt, and re-run the smoke until it passes.
If the failure is in the authors' code or the environment and you cannot fix it within those limits, stop and report the full traceback to me.

STEP 3 - main run:
```
timeout 11h30m python falsify/hrf_bench.py --repo ~/HRF-Res --data_dir ~/r1/data --out results --mode all --gpus 1 2>&1 | tee logs/main.log
```
While it runs, every ~30 min refresh the artifact: `tar czf r1_partial.tgz results logs falsify smoke` and save it as a Lor artifact (overwrite the previous one), so a hang or expiry never loses finished stages (each stage writes its JSON atomically, and re-running the same command resumes from them).
If the main run dies, re-run the same command once (it resumes); report what happened.

STEP 4 - delivery:
```
sha256sum falsify/hrf_bench.py > results/sha256.txt
tar czf r1_final.tgz results logs falsify smoke
```
Save r1_final.tgz as a Lor artifact, and paste into the chat: the full results/SUMMARY.txt, the lines of logs/main.log that start with `ENV`, `anchor`, `readout_check` or `=== `, and the contents of results/harness_fixes.txt if it exists. Then delete the VM.

----- falsify/hrf_bench.py -----
{code}
----- end of falsify/hrf_bench.py -----
"""
with open(os.path.join(ROOT, "docs", "LOR_PROMPT_R1.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(P)
print(sha)
