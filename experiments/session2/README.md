# Session 2: matched text-query Encoder experiment

Individual HSE LLM4Rec HW2 (HW8), Team Dynasty. English artifacts. This is the
implementation of the Session 1 design-v1 research question: does replacing a
deterministic full Buy-history template with zero-shot Qwen prose help a fixed
TF-IDF retrieval pipeline? Compression, omission, wording and count emphasis are
part of the intervention; equal length or equivalent numerical count weighting
is not claimed.

## Reproducible inputs and unchanged course references

Course source: <https://github.com/anastasia-zaporozhets-a/RecSys-LLMs.git>, exact
revision **`ca48f69d9ad808cfecc9086b7696ae6705eeb969`**, directory
`project/far-trans`. Obtain the repository and reconstruct the four teaching
files directly from that Git revision:

```bash
git clone https://github.com/anastasia-zaporozhets-a/RecSys-LLMs.git .local/course-source
python3 experiments/session2/setup_starter.py --source-repo .local/course-source
```

Create/verify `.local/` before cloning into it. If cloning an existing checkout
is unnecessary, pass its root to `--source-repo`. `setup_starter.py` uses
`git show REVISION:path`; working-tree changes cannot alter the extracted files.
It prints SHA-256 hashes. Known hashes for this revision:

| File | SHA-256 |
|---|---|
| starter.py | `c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24` |
| extensions.py | `c80ddbe27846d2f0ca49ce4a66365f4951db2a226b141f5ce1b3b3fdc94114a9` |
| test_starter.py | `a3a86f98d67f2416a99b1ea70e495ab3b82b3a1e5a8f4a908f0a6bae8e53d1c1` |
| README.md | `df75474f657def11a3984eec990bb86b627df70907594e904b52f4f2e00e4692` |

The starter, identity extension, tests and README are kept in ignored
`.local/course-starter/`. All four required classical implementations execute
unchanged through the starter CLI. The new adapter imports the original data
selection, eligible universe, nDCG, aggregation and ranking-validation functions.
It does not misuse the history-weight-only `encode()` seam for text queries.

Download FAR-Trans separately from <https://researchdata.gla.ac.uk/1658/> (CC BY
4.0). Keep its CSVs outside Git and pass their directory to `--data`. Source
hashes are recomputed by the starter. No dataset, weights, raw histories, model
responses, session exports or generated results belong in a commit.

## Environment and frozen run configuration

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r experiments/session2/requirements-lock.txt
```

`requirements.txt` declares the three principal runtime pins;
`requirements-lock.txt` records the complete resolved environment used here.
Actual interpreter: CPython 3.12.12. The machine has macOS 26.6.2 arm64 and
16 GiB unified memory. `environment.json` records the actual hardware and package
versions locally. Its hardware dump includes device identifiers and must remain
private. No CUDA runtime is used.

`config.json` predeclares seed 42 as the deadline run; seeds 43/44 are the next
controlled experiment, not a seed search. This revises the Session 1 proposed
CUDA bfloat16 backend to **Apple MPS float16, SDPA**, without quantization,
training or offloading. Both weights and tokenizer are official
`Qwen/Qwen3-1.7B` revision
**`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`**. Model loading uses a pinned local
snapshot, `local_files_only=True`, `trust_remote_code=False`. Cross-backend
bitwise determinism is not claimed.

`encoder.py` contains the literal Session 1 system/user prompts. Non-thinking
chat formatting is used. Sampling: temperature .7, top-p .8, top-k 20, min-p 0,
repetition penalty 1, one sequence, one beam, batch 1, 256 new tokens, EOS
151645, pad 151643. Per-user RNG seed is the first eight hex digits of
SHA256(`42:customerID`). Full prompts are tokenized with no truncation; input
plus 256 must fit the 8192 pilot cap. The 60 s generation `max_time` is a
decoding-step deadline, not a hard subprocess watchdog. The run budget is 7200 s
per inference invocation; resuming an interrupted run must account for the
previous invocation time as well rather than silently claiming a new budget.
No paid runtime is needed. Electricity and hardware depreciation are unmetered.

## Execution order and commands

Run commands from the Team Dynasty repository root. Choose a fresh output
directory for a new experiment. Do not rerun `prepare` over existing evidence.

```bash
.venv/bin/python experiments/session2/run.py prepare \
  --data /path/to/FAR-Trans --output outputs/session2_seed42
.venv/bin/python experiments/session2/run.py acquire --output outputs/session2_seed42
.venv/bin/python experiments/session2/check_download.py --verify --output outputs/session2_seed42
.venv/bin/python -u experiments/session2/run.py smoke --output outputs/session2_seed42
.venv/bin/python -u experiments/session2/run.py infer --output outputs/session2_seed42
.venv/bin/python experiments/session2/run.py evaluate --output outputs/session2_seed42
.venv/bin/python experiments/session2/example.py --output outputs/session2_seed42
.venv/bin/python experiments/session2/verify.py --output outputs/session2_seed42
.venv/bin/python experiments/session2/report.py --output outputs/session2_seed42
```

For the actual run, `setup_starter.py --source-repo` pointed at the existing
`RecSys-LLMs` checkout. `--data` pointed at its
`project/far-trans/data/FAR-Trans` directory. These machine-local paths are
recorded in `commands.jsonl`, not embedded in executable code. Baselines and
template were completed before model acquisition/inference.

### Download recovery and durable logs

The initial foreground downloads were terminated by tool timeouts of 200 s,
600 s and 600 s. The partial first shard was preserved (1,445,963,502 bytes).
There was no surviving acquisition process when recovery started. A background
HTTP resume (`HF_HUB_DISABLE_XET=1`) grew that same partial shard to
2,421,139,182 bytes, then 3,280,971,502 bytes, and completed it. No cache deletion,
revision substitution or full forced redownload was used. Tool termination is
established; a deeper network cause for the original slow transfers was not
proven. Resource-tracker warnings accompanied killed processes and are not
evidence of a failed model load or OOM.

```bash
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 nohup .venv/bin/python -u \
  experiments/session2/run.py acquire --output outputs/session2_seed42 \
  > outputs/session2_seed42/acquire_resume.log 2>&1 &
.venv/bin/python experiments/session2/check_download.py --output outputs/session2_seed42
# Once complete, verify both sizes and SHA-256 values:
.venv/bin/python experiments/session2/check_download.py --verify --output outputs/session2_seed42
```

Pinned shards are 3,441,185,608 and 622,329,984 bytes. The integrity checker
compares the complete SHA-256 against the exact-revision Hub LFS manifest;
it records progress and verification privately. A failed/incomplete download
cannot pass this check. `acquire` saves `model_acquisition.json` only on success.

Actual smoke and full inference logging commands:

```bash
.venv/bin/python -u experiments/session2/run.py smoke --output outputs/session2_seed42 \
  > outputs/session2_seed42/smoke.log 2>&1
nohup .venv/bin/python -u experiments/session2/run.py infer --output outputs/session2_seed42 \
  > outputs/session2_seed42/infer_seed42.log 2>&1 &
```

The smoke uses the first frozen user and the maximum-token user. It is separate
from the full cohort: smoke outputs are not silently substituted into the main
run, and its model loading/warm-up cost is reported separately. The real smoke
reached EOS for the first user (90 tokens, 15.02 s) and hit the 256-token cap
without EOS for the longest input (48.10 s), requiring a template fallback.
Loading took 14.08 s; instrumented smoke-stage wall time was 77.91 s. Exact
prompt lengths for all users were min 337, median 407, max 1617 tokens, zero
overflows. These are measurements from real local inference, not estimates.

## Protocol and fixed retrieval

- Course defaults: 100 deterministic warm users, cutoff 2021-06-01, future Buy
  labels `[2021-06-01, 2021-07-01)`, repeats allowed, ten unique eligible IDs.
- Latest metadata strictly before cutoff; earlier positive price eligibility;
  exact-row deduplication and negative transaction-ID exclusion use course code.
- Each input entry contains `buy_count` plus the seven fields, in order:
  assetName, assetShortName, assetCategory, assetSubCategory, sector, industry,
  marketID. All historical eligible assets are retained. Sort by descending Buy
  count, ascending ISIN; ISIN is absent from both generator inputs and queries.
- Normalize NFC and whitespace; blank/Not_Available/nan becomes null. Canonical
  JSON uses insertion order, UTF-8/non-ASCII text and compact separators.
- The fixed asset corpus is seven `field: JSON-value` lines per eligible asset.
  The deterministic query repeats the complete planned block `buy_count` times.
- Tokenization: NFC, casefold, Unicode `\w+`, remove exact null/unknown/field-key
  tokens. No stemming, translation, synonyms or inferred abbreviations. A same-
  spelled content token is also removed by this frozen stop-token rule.
- Fit only on all fixed eligible-asset documents (767 in this dataset/protocol).
  Raw TF, smoothed `idf=1+ln((1+N)/(1+df))`, L2 vectors, cosine dot products.
  OOV query terms are dropped and logged; no query or label fits vocabulary.
- Both arms score every eligible asset; sort by descending unrounded score,
  ascending original ISIN, using sorted term accumulation and Python float64.
  Baseline `candidate_count=50` does not restrict these arms. No popularity blend
  unless every score/query vector is zero, when the same popularity order wins.
- The additional `original_text_cbf_7fields` is a count-weighted normalized
  seven-field centroid. It is neither the template nor the unchanged starter CBF
  (whose code uses five categorical feature keys). No reference implementation
  is relabeled as the matched control.

Full protocol hashes remain in local files. `method_config.json` separately
freezes prompts, execution config, scorer and runner source hashes, corpus/IDF
hashes and the protocol link. `prepare` checks all selected histories against an
independent strictly-past event scan; the input constructor accepts only those
counts and as-of metadata, never truth. Schema allowlisting excludes identifiers,
timestamps, dates, customer fields, prices, units, and future labels. Release-
level data provenance and pretrained knowledge remain limitations; the checks
establish the input contract, not perfect historical availability of the release.

## Output validation versus human grounding

Mechanical checks are automatic: blank, multiline/extra formatting/reasoning,
over 160 words, no EOS at the output cap, overflow and runtime errors. Preserve
the unedited response; fall back to the full template; never trim, repair, retry
or remove a user. Every evaluation list passes the original ten-unique-eligible-
IDs validator. Empty truth is asserted to produce zero.

One conservative implementation refinement is explicit: any internal newline
is rejected, which is stricter than the Session 1 phrase “multiple paragraphs.”
The code and rule were frozen before generation; no outputs were used to tune it.

**`automatic_diagnostic/` is provisional and is not the Session 1 final
human-grounded treatment.** It scores mechanically valid paragraphs without
claiming they are faithful. `human_grounding_queue.json` is a blind review
artifact with input/profile but no rankings or truth. It must be reviewed by a
human, with clause, entry/field support, verdict, reason, reviewer identity and
review time. Literal source-attribute coverage in diagnostics does not prove
semantic grounding. Do not label agent checks as student personal verification.

After completing a copy of that review queue, evaluate the final specified
pipeline with unsupported profiles falling back to the template:

```bash
.venv/bin/python experiments/session2/finalize_review.py \
  --output outputs/session2_seed42 --review /path/to/completed_human_review.json
```

The finalizer checks that the reviewed inputs and raw profiles match, rejects
pending/missing review, requires identified assertion-level review records, and
creates a separate `human_reviewed_final/` result. It cannot establish whether
a human's semantic judgement is correct. No completed human review is invented.

If a run is interrupted, JSONL responses remain durable. `infer` skips already
attempted users only with matching configuration hashes. Same environment and
config are required for a resume; a cached replay is not new inference. Evaluation
keeps all 100 users, including explicitly labeled template placeholders for an
unattempted tail. `coverage.json` marks that result generation-incomplete rather
than fabricating complete LLM coverage.

## Evidence and runtime interpretation

All evidence is under ignored `outputs/session2_seed42/`:

| Evidence | Files |
|---|---|
| Commands/config | commands.jsonl, method_config.json |
| Four unchanged references | baseline/{protocol.json,metrics.json,predictions.csv,per_user.csv}, baseline_stdout.txt |
| Matched template/additional centroid | control/, control_predictions.json, control_diagnostics.json |
| Exact facts/as-of provenance | payloads.json, provenance_sidecar.json, templates.json, truth.json |
| Fixed corpus/vocabulary | corpus.json, tfidf.json, popularity.json |
| Protocol/checks | protocol.json, validation.json |
| Independent saved-evidence replay | evidence_verification.json |
| Download integrity/progress | model_acquisition.json, weight_verification.json, download_progress.jsonl, acquire_resume.log |
| Real smoke | smoke_responses.jsonl, smoke_environment.json, smoke.log |
| Seed-42 inference | responses_seed42.jsonl, environment.json, exact_tokens.json, infer_seed42.log |
| Times | prepare_timings.json, inference_invocations.jsonl, per-response seconds |
| Provisional evaluation | automatic_diagnostic/, coverage.json, treatment_diagnostics.json |
| Human review | human_grounding_queue.json; completed human review and final result only after sign-off |
| Hand-check | anonymized_example.json, example_private_mapping.json |
| Nontrivial discount hand-check | discounted_example.json, discounted_example_private_mapping.json |
| Local report | report_draft.md |

Both nDCG means are reported to four decimals in the report, with full precision
in evidence. The all-user denominator is 100; nonempty denominator is 11; 89
empty-truth users are retained. There is no valid-only headline metric.

The baseline timer is one whole subprocess wall time, not four invented method
times. Template/centroid rendering/scoring are separately timed components.
Shared data/as-of auditing/corpus fit is separately reported and belongs to
both arms. Inference stage time covers tokenizer preflight, loading, generation,
hardware inspection and response I/O; it excludes interpreter/import startup,
weight download, earlier shared preparation and later evaluation. MPS is
synchronized at generation/loading boundaries. Per-user throughput includes
prefill and sampling. Model-load times use a new process but may benefit from
the OS file cache. Driver/current allocations are post-call snapshots, **not a
measured peak**. A one-shot cold end-to-end comparison and a true peak memory
measurement were not instrumented; do not infer them by summing overlapping
command times. Review time is unmeasured until an actual human performs review.

## Checks and next steps

```bash
.venv/bin/python -m unittest discover -s experiments/session2 -p 'test_*.py' -v
.venv/bin/python -m unittest discover -s .local/course-starter -p 'test_*.py' -v
git diff --check
```

Four adapter regression tests and all 58 unchanged starter tests passed during
implementation. Real-data validation checks all 400 baseline and 200 control/
centroid lists plus every evaluated treatment list. The hand-check file uses
anonymized consistent asset aliases and exposes hit ranks, DCG, IDCG and nDCG.
Original IDs remain available privately for the student's personal verification.

Remaining individual tasks: human grounding review; one student-performed
important-result check; student confirmation of team discussion and own versus
shared contribution; integration with the student's Session 1 literature review;
final five-page PDF and native OpenCode session export. Keep exports local.
Seeds 43 and 44 are the next controlled experiment. No push or submission is part
of this workflow. The repository code is assistant-authored in this native
OpenCode session (harness-reported assistant: openai/gpt-6.1-sol); the actual
experiment profiles come from Qwen. No student actions or consensus are implied.
The local OpenCode binary reported version **1.19.6** during this session.
