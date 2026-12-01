#!/usr/bin/env python3
"""Export stock FAR-Trans prompts and time 12 unique CPU generations."""

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from datetime import date
from time import perf_counter

import pilot
from pilot import hw2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-verified-export', action='store_true')
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    out = pilot.HERE / 'course-encoder-probe'
    summary = out / 'probe_results.json'
    prior = None
    if args.reuse_verified_export:
        prior = json.loads(summary.read_text(encoding='utf-8'))
        if prior['status'] != 'error' or prior.get('samples_completed') != 0 or (out / 'generations.jsonl').exists():
            raise ValueError('Can only reuse an export from a failed, zero-generation probe')
        with (out / 'initial_attempt.json').open('x', encoding='utf-8') as stream:
            json.dump(prior, stream, indent=2)
            stream.write('\n')
    else:
        out.mkdir(exist_ok=False)
    protocol = hw2.verify_inputs(pilot.COURSE, pilot.DATA, pilot.BASELINE / 'protocol.json')
    course_dir = pilot.COURSE / 'project/far-trans-llm'
    cutoff, end = protocol['cutoff'], protocol['end_exclusive']
    days = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    if protocol['exclude_seen'] or protocol['cohort_selection'] != 'warm' or days != 30:
        raise ValueError('Frozen settings are incompatible with stock Encoder defaults')
    prepare = [sys.executable, '-B', str(course_dir / 'encoder.py'), '--prepare-only',
               '--data-dir', str(pilot.DATA), '--output-dir', str(out), '--cutoff', cutoff,
               '--horizon-days', str(days), '--max-users', str(len(protocol['users'])),
               '--candidate-count', str(protocol['candidate_count']), '--model', hw2.MODEL,
               '--revision', hw2.REVISION, '--device', 'cpu', '--on-invalid', 'fallback']
    commands = {'cwd': str(pilot.HERE.parent.parent), 'probe': [sys.executable, *sys.orig_argv[1:]],
                'stock_prepare_only': prepare}
    cwd = pilot.HERE.parent.parent
    with (out / 'commands.txt').open('a' if prior else 'x', encoding='utf-8') as stream:
        if prior:
            stream.write(f"# Follow-up using the verified export and forcing offline snapshot loading\n"
                         f"{shlex.join(commands['probe'])}\n")
        else:
            stream.write(f"# From {cwd}\n{shlex.join(commands['probe'])}\n"
                         f"# Stock command invoked by the probe\n{shlex.join(prepare)}\n")
    report = dict(status='preparing', protocol_hash=hw2.PROTOCOL_HASH, starter_commit=hw2.STARTER_COMMIT,
                  commands=commands, cutoff=cutoff, end_exclusive=end, repeat_allowed=True,
                  model=hw2.MODEL, revision=hw2.REVISION, device='cpu', local_files_only=True,
                  max_new_tokens=160, probe_sha256=hw2.digest_file(pilot.HERE / 'course_encoder_probe.py'))
    hw2.write_json(summary, report)
    try:
        if prior:
            if prior['commands']['stock_prepare_only'] != prepare:
                raise ValueError('Stock prepare command changed since export')
            report['stock_prepare_wall_seconds'] = prior['stock_prepare_wall_seconds']
        else:
            t = perf_counter()
            subprocess.run(prepare, cwd=cwd, check=True)
            report['stock_prepare_wall_seconds'] = perf_counter() - t
        stock = json.loads((out / 'encoder_preparation.json').read_text(encoding='utf-8'))
        with (out / 'encoder_prompts.jsonl').open(encoding='utf-8') as stream:
            prompts = [json.loads(line) for line in stream]
        if (stock['users'] != protocol['users'] or len(stock['users']) != 100
                or stock['asset_count'] != len(prompts) or len(prompts) != 767
                or [p['asset_id'] for p in prompts] != protocol['eligible_assets']
                or stock['model_called'] is not False or stock['cutoff'] != cutoff):
            raise ValueError('Stock prepare output disagrees with the frozen ordered users or assets')

        unique = {}
        for i, row in enumerate(prompts, start=1):
            unique.setdefault(row['prompt'], dict(row, stock_position=i))
        pool = list(unique.values())
        size = 12
        if len(pool) < size:
            raise ValueError('Fewer than twelve unique prompts')
        sample = [dict(pool[j], unique_position=j + 1)
                  for j in (round(i * (len(pool) - 1) / (size - 1)) for i in range(size))]
        hw2.write_json(out / 'sample.json', sample)
        report.update(status='loading_checkpoint', verified_ordered_users=100, verified_eligible_assets=len(prompts),
                      unique_prompt_count=len(pool), duplicate_prompt_rows=len(prompts) - len(pool),
                      sample_size=size, samples_completed=0,
                      sample_rule='First occurrences in stock order; 12 evenly spaced indices including both endpoints',
                      stock_prompt_export_seconds=stock['preparation_seconds'])
        hw2.write_json(summary, report)
        print(f"Verified 100 users, 767 assets, {len(pool)} unique prompts. Loading CPU checkpoint.", flush=True)

        sys.path.insert(0, str(course_dir))
        from encoder import generate_views, paraphrase_prompt
        from runtime import LocalGenerator
        from huggingface_hub import snapshot_download
        from pathlib import Path

        snapshot = Path(snapshot_download(hw2.MODEL, revision=hw2.REVISION, local_files_only=True))
        if snapshot.name != hw2.REVISION:
            raise ValueError('Cached snapshot does not match the pinned revision')
        report['checkpoint_snapshot'] = str(snapshot)
        t = perf_counter()
        generator = LocalGenerator(str(snapshot), device='cpu', allow_download=False)
        report['checkpoint_and_backend_load_seconds'] = perf_counter() - t
        report['generator_metadata'] = generator.metadata
        report['status'] = 'generating'
        hw2.write_json(summary, report)

        class Capture:
            def generate(self, prompt, max_new_tokens):
                if prompt != item['prompt'] or max_new_tokens != 160:
                    raise ValueError('Course request differs from the exported prompt or token budget')
                begin = perf_counter()
                response = generator.generate(prompt, max_new_tokens=max_new_tokens)
                captured.update(response, generation_call_wall_seconds=perf_counter() - begin)
                return response

        prefix = paraphrase_prompt('')
        results = []
        with (out / 'generations.jsonl').open('x', encoding='utf-8') as stream:
            for item in sample:
                if not item['prompt'].startswith(prefix):
                    raise ValueError('Unexpected stock prompt prefix')
                captured = {}
                source = item['prompt'][len(prefix):]
                _, failures = generate_views({item['asset_id']: source}, Capture(), on_invalid='fallback')
                result = dict(item, **captured, output_words=len(captured['text'].strip().split()),
                              course_validator_passed=not failures, failure=failures[0] if failures else None)
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                report['samples_completed'] = len(results)
                hw2.write_json(summary, report)
                print(f"{len(results)}/{size}: {captured['seconds']:.2f} s", flush=True)

        seconds = [r['seconds'] for r in results]
        calls = [r['generation_call_wall_seconds'] for r in results]
        gen_est = statistics.mean(seconds) * len(pool)
        call_est = statistics.mean(calls) * len(pool)
        report.update(status='completed', passed_course_validator=sum(r['course_validator_passed'] for r in results),
                      output_word_range=[min(r['output_words'] for r in results), max(r['output_words'] for r in results)],
                      output_token_range=[min(r['output_tokens'] for r in results), max(r['output_tokens'] for r in results)],
                      sample_model_generation_seconds=sum(seconds),
                      per_prompt_model_generation_seconds=dict(mean=statistics.mean(seconds), median=statistics.median(seconds),
                                                               min=min(seconds), max=max(seconds)),
                      estimate=dict(basis='Observed mean multiplied by first-occurrence unique prompt count (fresh cache)',
                                    model_generation_seconds=gen_est, generator_calls_wall_seconds=call_est,
                                    approximate_full_run_seconds=(report['stock_prepare_wall_seconds']
                                                                  + report['checkpoint_and_backend_load_seconds'] + call_est),
                                    excludes='Full-run cache/log I/O, TF-IDF fitting, ranking, and evaluation'))
    except BaseException as exc:
        report.update(status='error', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        hw2.write_json(summary, report)


if __name__ == '__main__':
    main()
