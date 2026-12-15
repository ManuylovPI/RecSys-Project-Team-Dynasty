# Reproduce the Dynasty FAR-Trans 433-user submission

The submitted method is `dynasty_qwen_require_two`. It reuses the team's
[HW3 two-tag profile selector](../hw3/README.md) with the 433-user archive
and strictly pre-cutoff inputs. Qwen/Qwen3-1.7B has 1,720,574,976 loaded
parameters (1.7B nominal). We used revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Python 3.11.9, PyTorch 2.9.1
and Transformers 4.57.6, on Apple Silicon CPU float32 with four threads and
eager attention. Thinking is disabled. Generation is greedy with a 256-token
cap. See [the method freeze](METHOD_FREEZE.md) for the selection protocol.

The prompt requests up to three distinct observed purchase tags, with the
first two available template tags required. The template sorts tags by
descending Buy count, descending last Buy date and then tag string. Both
profile selectors use the same normalized tag TF-IDF vectors, cosine scores,
785 candidates, and ascending ISIN tie-break. Invalid JSON, an invalid
selection or a missing required tag uses the template. An empty profile
uses historical popularity. Runtime faults stop the run for recovery.
A separate control CSV contains the deterministic matched template rankings.

## Generate the CSV

Run from the root of this checkout. Supply the instructor's
`FAR_Trans_GSB_Final_433_v2.zip` and the extracted
[FAR-Trans release](https://researchdata.gla.ac.uk/1658/). Keep both outside
the tracked source tree. Use an existing pinned model cache or populate it
once. Set `HF_HOME` if that cache is in a non-default directory.

```sh
ARCHIVE=/absolute/path/to/FAR_Trans_GSB_Final_433_v2.zip
DATA=/absolute/path/to/FAR-Trans
python3.11 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install -r hw2/requirements-mps.txt
"$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")'
mkdir -p .local
unzip -n "$ARCHIVE" -d .local
PACKAGE="$PWD/.local/FAR_Trans_GSB_Final_433_v2"
RUN="$PWD/.local/official-run"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 "$PY" -B -u final_433/run_qwen.py \
  --archive "$ARCHIVE" --package "$PACKAGE" --data "$DATA" --output "$RUN" --device cpu --threads 4
```

The runner validates the data and archive hashes, scans events before
2021-09-01, preserves the order of the 433 official IDs, and writes a read-only
4,330-row `predictions.csv`. No official label construction occurs in the
generator. Private per-user logs support resumption with `--resume` and the
same settings. Keep these logs outside Git. See `run_manifest.json` for
model settings, generation and fallback counts, and the CSV checksum.

## Score the frozen result and diagnostic

```sh
"$PY" -B "$PACKAGE/fkn_final_evaluate.py" --data-dir "$DATA" \
  --predictions "$RUN/predictions.csv" > "$RUN/official_evaluation.json"
"$PY" -B "$PACKAGE/fkn_final_evaluate.py" --data-dir "$DATA" \
  --predictions "$RUN/matched_template.csv" > "$RUN/matched_template_evaluation.json"
```

The second command is the matched diagnostic, separate from the one-method
submission. The official references are in the package's
`reference_metrics/result.json`. Preserve the exact evaluated CSV and its
checksum alongside the evaluator output for the submission audit.
