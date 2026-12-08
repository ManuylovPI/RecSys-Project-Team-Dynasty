"""Render local evidence-based English report draft; never invent personal verification."""
import argparse
import json
import statistics
from pathlib import Path

from run import load, read_lines, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    baseline = load(root / 'baseline/metrics.json')['methods']
    controls = load(root / 'control/metrics.json')
    metrics = load(root / 'automatic_diagnostic/metrics.json')
    coverage = load(root / 'coverage.json')
    timings = load(root / 'prepare_timings.json')
    calls = read_lines(root / 'inference_invocations.jsonl')
    inference = [r for r in calls if not r['smoke']]
    responses = read_lines(root / 'responses_seed42.jsonl')
    tokens = load(root / 'exact_tokens.json')
    example = load(root / ('discounted_example.json' if (root / 'discounted_example.json').exists()
                           else 'anonymized_example.json'))
    environment = load(root / 'environment.json')
    control_checks = load(root / 'control_diagnostics.json')
    generation_seconds = sum(row['seconds'] for row in responses)
    total_output_tokens = sum(row['output_tokens'] for row in responses)
    summary = {
        'attempted_users': len(responses),
        'output_tokens_including_eos': total_output_tokens,
        'summed_per_user_generation_seconds_including_prefill': generation_seconds,
        'generation_seconds_min': min(row['seconds'] for row in responses),
        'generation_seconds_median': statistics.median(row['seconds'] for row in responses),
        'generation_seconds_max': max(row['seconds'] for row in responses),
        'aggregate_output_tokens_per_second_including_prefill': total_output_tokens / generation_seconds,
        'model_load_seconds': [row['model_load_seconds'] for row in inference],
        'instrumented_inference_stage_wall_seconds': sum(
            row['wall_seconds_including_loading_tokenization_and_response_io'] for row in inference),
        'max_observed_post_call_driver_allocated_bytes_not_peak': max(
            row['mps_driver_allocated_bytes'] for row in responses),
        'scope': 'Inference-stage time includes tokenization/load/hardware inspection/generation/response I/O; excludes imports/download/shared data preparation/evaluation. Allocations are post-call snapshots, not measured peak.',
        'runtime_errors': sum(bool(row['error']) for row in responses),
        'template_fallbacks_for_mechanical_or_runtime_failure': sum(
            bool(row['error'] or row['automatic_failures']) for row in responses),
        'mechanically_valid_profiles_pending_human_review': sum(
            not row['error'] and not row['automatic_failures'] for row in responses),
        'token_cap_without_eos': sum(row.get('stop_reason') == 'token_cap' for row in responses),
        'automatic_word_cap_failures': sum('word_cap' in row['automatic_failures'] for row in responses),
        'automatic_multiline_failures': sum('multiple_lines_or_paragraphs' in row['automatic_failures'] for row in responses),
        'human_grounding_status': 'pending, unsupported-content count unknown',
    }
    save(root / 'inference_summary.json', summary)
    table = ['| Method | Users | Future buyers | nDCG@10 all | nDCG@10 nonempty | Runtime scope | Failed/fallback |',
             '|---|---:|---:|---:|---:|---|---|']
    for name, row in {**baseline, **controls,
                      'llm_automatic_only_seed42': metrics['llm_automatic_only_seed42']}.items():
        if name in baseline:
            runtime = f"{timings['baseline_whole_subprocess_seconds']:.2f}s shared whole baseline command"
            failure = '0 invalid rankings'
        elif name == 'template_query_tfidf':
            runtime = f"{timings['template_render_and_score_seconds']:.3f}s rendering + scoring"
            zero_count = sum(row['template']['zero_score_popularity_fallback'] for row in control_checks.values())
            failure = f'0 invalid rankings; {zero_count} zero-score popularity fallbacks'
        elif name == 'original_text_cbf_7fields':
            runtime = f"{timings['centroid_score_seconds']:.3f}s scoring"
            failure = '0 invalid rankings'
        else:
            runtime = f"{sum(r['wall_seconds_including_loading_tokenization_and_response_io'] for r in inference):.2f}s inference invocation(s)"
            failure = f"{sum(bool(r['error'] or r['automatic_failures']) for r in responses)} mechanical/runtime fallbacks; human review pending"
        table.append(f"| {name} | {row['users']} | {row['nonempty_truth_users']} | {row['ndcg_at_10']:.4f} | {row['ndcg_at_10_nonempty']:.4f} | {runtime} | {failure} |")
    delta = metrics['llm_automatic_only_seed42']['ndcg_at_10'] - controls['template_query_tfidf']['ndcg_at_10']
    text = f"""# HW2 (HW8), Session 2 — Matched user-profile Encoder comparison

**Draft, generated from local evidence. Student name and personal sign-off: pending.**
Team: Dynasty. Repository: https://github.com/ManuylovPI/RecSys-Project-Team-Dynasty.
Experiment commit: see the local Git log/final session response. No submission is performed.

## Abstract
The experiment compares a deterministic Buy-history template with a real zero-shot
Qwen3-1.7B profile using identical seven-field facts, a fixed asset-only TF-IDF
vocabulary, full-universe cosine retrieval and the course evaluator. Generation
attempted {coverage['attempted']}/100 users. The measured automatic-only seed-42
diagnostic differs from the template by {delta:+.4f} all-user nDCG@10.
**The human-grounded final treatment remains incomplete.** Automatic acceptance
does not establish factual support. Seeds 43 and 44 have not run.

## Introduction and research question
Does substituting LLM-generated prose for the Session 1 deterministic profile
improve future-Buy retrieval under the same downstream lexical pipeline? The
intervention includes compression, omission, wording and emphasis of supplied
counts. It does not isolate fluency or equate output lengths.

## Related work
The experiment follows the supplied course Encoder task and the predeclared
Session 1 study plan. FAR-Trans supplies purchase interactions and asset metadata
[1]. The Qwen model and its pinned documentation define the generation backend
[2]. The student's existing Session 1 literature review should be integrated and
personally checked before the individual PDF is finalized.

## Method
The unchanged starter selects 100 deterministic warm users, cutoff 2021-06-01,
future Buy truth in [2021-06-01, 2021-07-01), repeat purchases allowed. Exact
duplicate rows and negative transaction IDs follow the starter's exclusion rules.
Metadata is latest strictly before cutoff; eligibility requires an earlier positive
close price. Each generator receives all historical eligible assets, sorted by
descending Buy count then original ISIN. Inputs contain only buy_count and
assetName, assetShortName, assetCategory, assetSubCategory, sector, industry,
marketID. ISINs are sidecar join/order keys, absent from prompts and corpus text.
No transaction dates, prices, customer profiles, labels or later metadata enter
generation. NFC/whitespace normalization preserves original source wording and
uses JSON null for missing values.

Template blocks repeat once per Buy row. The LLM receives the same counts as
numbers, but prose does not implement equivalent numerical term weighting.
Seven-field eligible-asset documents alone fit vocabulary and smoothed IDF:
idf(t)=1+ln((1+N)/(1+df(t))). Unicode word tokens are casefolded; field names,
null and unknown are removed. Raw TF times IDF is L2-normalized; cosine uses
float64/Python floats and sorted accumulation. Both arms rank the identical full
767-asset universe by (-unrounded score, ascending ISIN), without a top-50 limit.
Zero vectors/all-zero scores fall back to the same starter popularity ordering.
OOV terms and source-value literal coverage are diagnostics, not grounding proof.

Blank, extra-format/multiline, over-160-word, and no-EOS capped outputs use the
full template as fallback, with no repair or retry. Human support checking is
separate and pending. Thus the automatic-only diagnostic is not the Session 1
final generation-plus-human-validation treatment. The finalizer requires a
completed human review; rejected content will use the same template fallback.

## Experiments and measured results
Every method retains all 100 users, including 89 empty-truth users scored zero;
11 users have nonempty truth. Four classical implementations are unchanged.

{chr(10).join(table)}

Shared data loading, as-of/count audit and corpus fit cost
{timings['shared_data_asof_audit_corpus_fit_seconds']:.3f}s. This shared preparation
is not charged exclusively to either arm. The baseline time is one aggregate
subprocess wall time including all four methods, loading, evaluation and I/O;
individual baseline times were not measured. Template and centroid times are
component times, not cold end-to-end estimates. prepare_timings.json records the
whole preparation command separately, including its deliberate duplicate data
load. Inference timing includes exact tokenization, model loading, hardware
inspection, generation and response writing, but excludes process import startup,
weight download, earlier corpus preparation and later evaluation. Download,
smoke, inference and evaluation are distinct measurements. No cached response
replay is reported as fresh inference. See inference_invocations.jsonl for all
measured invocation components. Summed per-user generation time including prefill
was {generation_seconds:.2f}s for {total_output_tokens} output tokens including EOS
({total_output_tokens/generation_seconds:.2f} output tokens/s in aggregate).
There is no single instrumented cold full-pipeline
comparison, nor a measured true peak unified/GPU allocation. Post-call MPS current
and driver allocations are saved; these are not peak measurements.

Actual environment: Python {environment['python'].split()[0]}, macOS arm64,
16 GiB unified memory, MPS float16/SDPA; package versions:
{json.dumps(environment['packages'])}. This revises the Session 1 proposed
Python 3.12 CUDA/bfloat16 execution to local Apple MPS/float16. No quantization,
training or offloading. Exact model/tokenizer revision:
70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. Per-user seed is the first eight hex
digits of SHA256('42:customerID'). Non-thinking sampling: temperature .7, top-p
.8, top-k 20, min-p 0, repetition penalty 1, batch 1, 256 new tokens, total cap
8192. Exact prompt lengths: min {tokens['min']}, median {tokens['median']}, max
{tokens['max']}; overflows {tokens['overflows']}, no truncation. The 60-second
generation max_time is checked at decoding-step boundaries, not a hard process
watchdog. Context preflight and safe error handling retain every evaluation user.
Inference was local, with no paid API/rental. Electricity and amortized hardware
cost were not metered. MPS results are not promised bit-identical to CUDA.

## Agent-performed hand-checkable example (personal verification pending)
User {example['user']}; anonymized relevant set: {', '.join(example['truth'])}.
Aliases identify real ranked assets consistently within this example; the
private original-ID mapping is in the corresponding example mapping JSON.
The supplemental discounted example, when present, is selected descriptively
after evaluation to illustrate a nontrivial discount; it does not change metrics.
"""
    for name, row in example['methods'].items():
        text += f"\n**{name}**: `{' > '.join(row['ranked_ids'])}`.\n"
        ranks = [str(n) for n, gain in enumerate(row['gains'], 1) if gain]
        text += (f"Relevant hit ranks: {', '.join(ranks) or 'none'}. "
                 f"DCG = sum(1/log2(rank+1) at these hit ranks) = {row['dcg']:.10f}; "
                 f"IDCG = sum(1/log2(r+1), r=1..min(10,|truth|)) = {row['idcg']:.10f}; "
                 f"nDCG = {row['ndcg']:.10f}.\n")
    text += f"""
## Discussion and limitations
The displayed treatment delta is an automatic-only observation, not the final
grounding-reviewed result. A negative or null final result is acceptable. The
next controlled generation experiment is seeds 43 and 44 under the same frozen
prompt, model and scorer; no best-seed selection is allowed. Sparse metadata,
lexical OOV/paraphrase loss, count-emphasis differences, a short output bottleneck,
pretrained external knowledge and release-level as-of provenance remain limits.
The deterministic pilot was already inspected in Session 1 and is exploratory,
not an untouched confirmatory test. Purchase relevance is not investment
suitability, return, profit or deployment readiness.

Team discussion, decisions and unresolved questions: **student to fill**.
Individual contribution versus shared work: **student to confirm**, using this
session and the code as evidence. Human grounding review and personal verification:
**not performed by the student in this AI session**. Review the blind
human_grounding_queue.json against its input facts, then use finalize_review.py.
The personal check should reproduce one ranking/metric or inspect input provenance
and state what was checked and observed. This draft must not be submitted as if
those personal/team actions already happened.

## AI usage disclosure
Implementation, execution, automatic checks and this draft were produced in the
native OpenCode session by the coding assistant (harness-reported
openai/gpt-6.1-sol). Qwen3-1.7B, not the coding assistant, generated experiment
profiles. No team consensus, student reading or student manual checks are claimed.
Keep the native session export locally; the export/PDF has not been created or
submitted by this pipeline.

## References
[1] Sanz-Cruzado, Droukas and McCreadie. FAR-Trans: An Investment Dataset for
Financial Asset Recommendation (2024). https://arxiv.org/abs/2407.08692.
Dataset: https://researchdata.gla.ac.uk/1658/ (CC BY 4.0).
[2] Qwen/Qwen3-1.7B pinned model card:
https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
[3] Course starter, revision ca48f69d9ad808cfecc9086b7696ae6705eeb969,
https://github.com/anastasia-zaporozhets-a/RecSys-LLMs.

## Local evidence index
All paths are relative to `{root}`. protocol.json and method_config.json contain
full hashes; baseline/, control/ and automatic_diagnostic/ contain matching
protocols, ordered predictions, per-user scores and aggregates. Payloads,
templates, provenance sidecar, corpus and vocabulary/IDF are local JSON artifacts.
responses_seed42.jsonl preserves requests, raw outputs, seeds, token IDs, stop
reasons, times, errors and automatic failures. coverage.json records coverage and
fallbacks. environment.json and requirements-lock.txt identify the runtime.
Commands are recorded in commands.jsonl; shell redirections/background launch and
bootstrap commands are documented in the repository README and native session.
Weight verification and download progress/log evidence are separate from runtime.
"""
    (root / 'report_draft.md').write_text(text)
    print(root / 'report_draft.md')


if __name__ == '__main__':
    main()
