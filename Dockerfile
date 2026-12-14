# Environment of run 1 (docs/LOR_PROMPT_R1.txt, results/run1/results/pip_freeze.txt)
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-venv git && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/hrf
ENV PATH=/opt/hrf/bin:$PATH
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir scikit-learn==1.6.1 threadpoolctl==3.5.0 joblib==1.6.0 PyYAML==6.0.2 numpy==2.2.6 scipy==1.15.3 tqdm==4.70.1
RUN git clone https://github.com/AuroraMicheli/HRF-Res /HRF-Res && cd /HRF-Res && git checkout a3dfa947110592c3ebdd43c9871034ceafb188dd
WORKDIR /work
COPY falsify/ falsify/
COPY results/run1/hrf_bench_as_run.py results/run1/hrf_bench_as_run.py
# As run (results/run1/hrf_bench_as_run.py, with the executor fix) for the full run; needs one GPU (about 6 h on one H100 in my run)
CMD ["python", "results/run1/hrf_bench_as_run.py", "--repo", "/HRF-Res", "--data_dir", "/work/data", "--out", "results", "--mode", "all", "--gpus", "1"]
