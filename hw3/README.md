# HW3: FAR-Trans profile Encoder

This development experiment compares the HW2 deterministic template with two Qwen profile selectors: require the first **two** available template tags (main method), or require the first **one** (ablation). All three use the same pre-cutoff Buy evidence, `min(3, observed tags)` distinct observed tags, and the HW2 cosine TF-IDF ranker. Invalid responses use the template fallback and are counted before fallback. The full runner alternates which Qwen arm runs first at each protocol position. The stock course Encoder and its original-text control are a separate matched comparison on the same protocol.

## 1. Set up the workspace

Use a new parent directory as the workspace root. Clone this branch **into `work`** and run every command below from the workspace root (the parent of `work`). The scripts resolve this layout relative to their own paths. The measured environment was Apple Silicon, Python 3.11.9, PyTorch 2.9.1, and Transformers 4.57.6. The profile runs require Apple MPS FP16; the course run uses CPU float32.

```sh
git clone --branch hw3/encoder-kuznetsov https://github.com/ManuylovPI/RecSys-Project-Team-Dynasty.git work
git clone https://github.com/dryjins/RecSys-LLMs.git work/hw2/RecSys-LLMs
git -C work/hw2/RecSys-LLMs checkout --detach 799e54c0493cf7e2b014152548ae5c18ee24a8f5
mkdir -p work/data
```

Download `FAR-Trans.zip` from the [official University of Glasgow data record](https://researchdata.gla.ac.uk/1658/) to `work/data/FAR-Trans.zip`, then run:

```sh
unzip -n work/data/FAR-Trans.zip -d work/data
python3.11 -m venv work/far-trans-hw2-encoder-venv
PY=work/far-trans-hw2-encoder-venv/bin/python
DATA=work/data/FAR-Trans
COURSE=work/hw2/RecSys-LLMs
REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
"$PY" -m pip install -r work/hw2/requirements-mps.txt
"$PY" -B -c 'import torch; assert torch.backends.mps.is_available()'
"$PY" -B -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-1.7B", revision=sys.argv[1]))' "$REV"
```

The model download is a one-time network step; keep the Hugging Face cache outside the repository. Subsequent commands can use that pinned cache offline. The data directory must directly contain these four files. Verify their SHA-256 values before running:

| File | Expected SHA-256 |
|---|---|
| `transactions.csv` | `358871fa1311a802799df86e56c3d633513566965b01412d058e0f8fbe6cd54b` |
| `asset_information.csv` | `33f9897b14087068fba53a0bc9e24a0031b096bd3ad3e977e534153f29b7a590` |
| `customer_information.csv` | `c4ad52ebca90e32bf3df5eb64f362b7a3437b77d978b22627cc46927fe7064af` |
| `close_prices.csv` | `6ba1fe8390b31dfb3ab4e3e824910f9e8da4684cb6074cdb82eb6422a323656d` |

```sh
shasum -a 256 "$DATA/transactions.csv" "$DATA/asset_information.csv" \
  "$DATA/customer_information.csv" "$DATA/close_prices.csv"
```

## 2. Rebuild the HW2 inputs

Use fresh output directories. The starter `run` command regenerates the four classical baselines and the frozen protocol. Omit `--exclude-seen` to allow repeat buys.

```sh
PYTHONHASHSEED=0 "$PY" -B "$COURSE/project/far-trans/starter.py" run \
  --data-dir "$DATA" --output-dir work/far-trans-hw2-baselines \
  --cutoff 2021-06-01 --horizon-days 30 --max-users 100 --cohort warm --candidate-count 50

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -B work/hw2/encoder_pilot.py \
  --mode full --course-dir "$COURSE" --data-dir "$DATA" \
  --protocol work/far-trans-hw2-baselines/protocol.json \
  --output-dir work/far-trans-hw2-encoder-full --device mps
```

The canonical protocol hash is `50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`. The protocol uses history strictly before `2021-06-01`, labels in `[2021-06-01, 2021-07-01)`, and 767 eligible assets. It retains all 100 warm users in the frozen order; 11 have eligible future buys, and the remaining 89 contribute zero to the primary binary nDCG@10 mean. The runners verify the clean pinned course checkout, canonical protocol hash, and source checksums. The full profile run verifies the rebuilt tag tables and exact template parity against the regenerated HW2 archive.

## 3. Run the HW3 profile experiment (MPS)

Run the focused tests, regenerate the four-user pilot required by `full.py`, then run the full experiment:

```sh
"$PY" -B -m unittest discover -s work/hw3 -p 'test_*.py' -v
"$PY" -B work/hw3/pilot.py --output-dir work/hw3/pilot-run
"$PY" -B work/hw3/full.py --mode full --output-dir work/hw3/full-run
```

The pilot and full profile runners load the pinned model locally and use greedy decoding, thinking off, and a 256-token limit. Monitor the full run in `work/hw3/full-run/progress.jsonl`. Its output includes the exact command, manifest, per-user outputs, rankings, metrics with paired deltas, and hand-check cases. Existing run directories are protected against overwrite.

## 4. Run the stock course comparison (CPU)

Run the timing probe first: it invokes the stock `encoder.py --prepare-only`, verifies its prompt export, and times 12 unique prompts on CPU. Then use the launcher, which starts a single stock Encoder run, saves the command and process log, and invokes the post-run audit. Both steps use fresh output directories.

```sh
"$PY" -B work/hw3/course_encoder_probe.py
"$PY" -B work/hw3/run_course_encoder.py
```

The launcher's exact stock command is shown below with portable paths. Use the launcher above for the timed experiment; this command documents what it runs and should not be run again into the same directory.

```sh
SNAPSHOT=$("$PY" -B -c 'import json; from pathlib import Path; print(json.loads(Path("work/hw3/course-encoder-probe/probe_results.json").read_text())["checkpoint_snapshot"])')
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -B -u \
  "$COURSE/project/far-trans-llm/encoder.py" --data-dir "$DATA" \
  --output-dir work/hw3/course-encoder-full --cutoff 2021-06-01 \
  --horizon-days 30 --max-users 100 --candidate-count 50 \
  --model "$SNAPSHOT" --device cpu --on-invalid fallback
```

Monitor `run.log`, `process.json`, and `generations.jsonl` under `work/hw3/course-encoder-full`. The measured run took about 56 minutes and generated 703 unique paraphrases for 767 asset prompts (64 within-run cache hits). `verified_results.json` recomputes both course methods' scores from their saved rankings and sources the four classical scores from the verified HW2 baseline. To repeat only the audit of a completed run, use `"$PY" -B work/hw3/audit_course_encoder.py`.

## Recorded source hashes

These SHA-256 values match the completed run manifests (`run_manifest.json` for HW2, pilot, and full profiles; `probe_results.json` for the CPU timing probe). The stock CPU comparison uses the course code from the pinned commit listed above.

| Source | SHA-256 |
|---|---|
| `hw2/encoder_pilot.py` | `2fdfe5cedd948a7fd1b1f8b9f2e87ef2c0e96805252bca0cf73b2d449633ca34` |
| `hw3/pilot.py` | `588f5e57bb2278f85d2979d0fbebf7c78bcb3e48259a8aded60cc2e57a85e16a` |
| `hw3/full.py` | `32e2d1f82c21039a484ade0d467f634ca67bfaee6ffe7a7f554f2c888e5a18a4` |
| `hw3/course_encoder_probe.py` | `9064d695aa6cb53da7f9df54cd5a758fffba3c8be05fa36ba73d3163a0d37116` |

Keep raw prompts, user-level outputs, data, model caches, logs, and the AI-session export outside version control. Store the AI-session export outside the checkout or under the ignored `work/ai-session-exports/` directory.
