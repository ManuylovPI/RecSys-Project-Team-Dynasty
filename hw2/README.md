# HW2: FAR-Trans encoder comparison

`encoder_pilot.py --mode full` compares deterministic and Qwen-selected history tags using the same TF-IDF cosine ranker and frozen 100-user FAR-Trans protocol. The published script's SHA-256 is `2fdfe5cedd948a7fd1b1f8b9f2e87ef2c0e96805252bca0cf73b2d449633ca34`, matching the completed run's manifest.

## Reproduce on Apple Silicon

Run these commands from the root of the Dynasty checkout. The run was tested with ARM64 Python 3.11.9 on macOS and PyTorch on Apple MPS in FP16; `requirements-mps.txt` records the tested package versions.

1. Download the official `FAR-Trans.zip` from the [University of Glasgow data record](https://researchdata.gla.ac.uk/1658/) and place it at `../data/FAR-Trans.zip`. Extract it and check out the pinned starter in a separate directory:

   ```sh
   unzip -n ../data/FAR-Trans.zip -d ../data
   git clone https://github.com/dryjins/RecSys-LLMs.git ../RecSys-LLMs
   git -C ../RecSys-LLMs checkout --detach 799e54c0493cf7e2b014152548ae5c18ee24a8f5
   ```

2. Set up the environment and generate the four classical baselines and their frozen protocol. Omit `--exclude-seen` to allow repeat purchases.

   ```sh
   python3.11 -m venv ../far-trans-hw2-encoder-venv
   ../far-trans-hw2-encoder-venv/bin/python -m pip install -r hw2/requirements-mps.txt
   ../far-trans-hw2-encoder-venv/bin/python -B ../RecSys-LLMs/project/far-trans/starter.py run \
     --data-dir ../data/FAR-Trans --output-dir ../far-trans-hw2-baselines \
     --cutoff 2021-06-01 --horizon-days 30 --max-users 100 --cohort warm
   ```

   This writes `protocol.json` with the ordered cohort and source checksums, plus the baseline scores needed for comparison. The expected protocol hash is `50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`; the encoder verifies the hash and the source CSVs before running.

3. Check MPS availability and populate the local cache. Full mode loads only from the cache. Use the same Hugging Face cache for both commands and the full run.

   ```sh
   ../far-trans-hw2-encoder-venv/bin/python -c 'import torch; assert torch.backends.mps.is_available()'
   ../far-trans-hw2-encoder-venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", allow_patterns=["*.json", "*.safetensors", "merges.txt"]))'
   ```

4. Run the full comparison. Use an output directory that does not exist yet:

   ```sh
   ../far-trans-hw2-encoder-venv/bin/python -B hw2/encoder_pilot.py --mode full \
     --course-dir ../RecSys-LLMs --data-dir ../data/FAR-Trans \
     --protocol ../far-trans-hw2-baselines/protocol.json \
     --output-dir ../far-trans-hw2-encoder-full --device mps
   ```

   Start with `metrics.json` for the six-method comparison and `run_manifest.json` for the protocol, model, environment, and timings. `command.txt`, `per_user.jsonl`, `predictions.csv`, `per_user.csv`, and `manual_case.json` are written alongside them. Keep the dataset, model cache, virtual environment, run outputs, and AI session logs outside Git.
