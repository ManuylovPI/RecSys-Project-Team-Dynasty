#!/usr/bin/env python3
"""Full-cohort extension of the FAR-Trans HW3 profile pilot."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import signal
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from time import perf_counter

import pilot
from pilot import hw2, starter

TWO, ONE = pilot.ARMS
TEMPLATE = 'template'
METHODS = (TEMPLATE, TWO, ONE)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def arm_order(position):
    return (TWO, ONE) if position % 2 else (ONE, TWO)


def prepare():
    protocol = hw2.verify_inputs(pilot.COURSE, pilot.DATA, pilot.BASELINE / 'protocol.json')
    cutoff, end = protocol['cutoff'], protocol['end_exclusive']
    days = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    assets, profiles, history, truth, actual_end, _ = starter.load_data(pilot.DATA, cutoff, days)
    users = starter.select_users(profiles, history, 'warm', 100, None)
    if (len(users) != 100 or len(set(users)) != 100 or users != protocol['users']
            or len(assets) != 767 or sorted(assets) != protocol['eligible_assets']
            or cutoff != '2021-06-01' or actual_end != end or days != 30
            or protocol['exclude_seen'] or protocol['k'] != 10):
        raise ValueError('Rebuilt inputs do not match the frozen HW2 protocol')
    relevant = {uid: truth.get(uid, set()) & assets.keys() for uid in users}
    if sum(bool(r) for r in relevant.values()) != 11:
        raise ValueError('Expected exactly 11 users with eligible future Buy labels')

    source_pilot = load_json(pilot.HERE / 'pilot-run/run_manifest.json')
    pilot_hash = hw2.digest_file(Path(pilot.__file__))
    if (source_pilot['status'] != 'completed' or source_pilot['pilot_sha256'] != pilot_hash
            or source_pilot['protocol_hash'] != hw2.PROTOCOL_HASH
            or source_pilot['model_revision'] != hw2.REVISION):
        raise ValueError('Pilot implementation or settings do not match the completed pilot')
    archive = load_json(pilot.ARCHIVE / 'run_manifest.json')
    archive_metrics = load_json(pilot.ARCHIVE / 'metrics.json')
    with (pilot.ARCHIVE / 'per_user.jsonl').open(encoding='utf-8') as stream:
        archived = [json.loads(line) for line in stream]
    if (archive['status'] != 'completed' or archive['ordered_users'] != users
            or [r['user_id'] for r in archived] != users
            or archive['protocol_hash'] != archive_metrics['protocol_hash']
            or archive['protocol_hash'] != hw2.PROTOCOL_HASH
            or hw2.digest_file(Path(hw2.__file__)) != archive['implementation_sha256']
            or any(hw2.digest_file(pilot.BASELINE / n) != digest
                   for n, digest in archive['baseline_artifact_sha256'].items())):
        raise ValueError('HW2 archive or baseline artifacts do not match the verified run')

    tags = {isin: hw2.asset_tags(asset, normalized=True) for isin, asset in assets.items()}
    events = starter.scan_recent_events(pilot.DATA, cutoff, assets)
    ranker = hw2.TagTfidf(tags)
    pop = starter.order(starter.popularity_scores(history, assets))[:10]
    records = []
    for pos, (uid, saved) in enumerate(zip(users, archived), start=1):
        table = hw2.build_table(events.get(uid, ()), tags, history[uid])
        template = hw2.validate_selection(hw2.template_select(table), table)
        scored = pilot.score(template, ranker, pop, assets, relevant[uid])
        expected = saved['methods'][TEMPLATE]
        if (table != saved['tag_table'] or len(relevant[uid]) != saved['relevant_count']
                or template != expected['selected_tags'] or any(expected[k] != v for k, v in scored.items())):
            raise ValueError(f'HW2 template/evidence mismatch at protocol position {pos}')
        records.append(dict(user_id=uid, protocol_position=pos, tag_table=table,
                            relevant_count=len(relevant[uid]), relevant_isins=sorted(relevant[uid]),
                            qwen_call_order=arm_order(pos),
                            methods={TEMPLATE: dict(scored, effective_profile=template)}))
    template_metrics = starter.aggregate([
        dict(relevant_count=r['relevant_count'], ndcg_at_10=r['methods'][TEMPLATE]['ndcg_at_10'])
        for r in records])
    if template_metrics != archive_metrics['methods'][TEMPLATE] or template_metrics != archive['metrics'][TEMPLATE]:
        raise ValueError('Template aggregate differs from the HW2 archive')
    return protocol, assets, ranker, pop, records, pilot_hash, source_pilot['decoding'], template_metrics


def load_backend():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is required')
    snapshot = Path(snapshot_download(hw2.MODEL, revision=hw2.REVISION, local_files_only=True))
    if snapshot.name != hw2.REVISION:
        raise ValueError('Unexpected checkpoint revision')
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=torch.float16, attn_implementation='eager', use_safetensors=True,
        local_files_only=True, trust_remote_code=False).to('mps').eval()
    torch.mps.synchronize()
    param = next(model.parameters())
    backend = dict(device=str(param.device), dtype=str(param.dtype), attention='eager',
                   platform=platform.platform(), python=platform.python_version(),
                   torch=torch.__version__, transformers=transformers_version)
    return (torch, tokenizer, model), str(snapshot), backend


def compare(records, left, right):
    pairs = [(r, r['methods'][left], r['methods'][right]) for r in records]
    deltas = [a['ndcg_at_10'] - b['ndcg_at_10'] for _, a, b in pairs]
    nonempty = [d for (r, _, _), d in zip(pairs, deltas) if r['relevant_count']]
    return {'ndcg_at_10_delta': math.fsum(deltas) / len(deltas),
            'ndcg_at_10_nonempty_delta': math.fsum(nonempty) / len(nonempty) if nonempty else None,
            'effective_tag_set': sum(set(a['effective_profile']) != set(b['effective_profile']) for _, a, b in pairs),
            'top10_order': sum(a['top10'] != b['top10'] for _, a, b in pairs),
            'top10_membership': sum(set(a['top10']) != set(b['top10']) for _, a, b in pairs),
            'ndcg_at_10_changed': sum(d != 0 for d in deltas)}


def manual_cases(records):
    different = unchanged = None
    for r in records:
        two, one = r['methods'][TWO], r['methods'][ONE]
        if different is None and r['relevant_count'] and two['ndcg_at_10'] != one['ndcg_at_10']:
            different = r
        if unchanged is None and (two['top10'] == one['top10'] or two['template_fallback'] or one['template_fallback']):
            unchanged = r

    def compact(r):
        if r is None:
            return None
        return dict(protocol_position=r['protocol_position'], relevant_isins=r['relevant_isins'],
                    methods={name: {k: m[k] for k in ('effective_profile', 'top10', 'ndcg_at_10',
                              'failure_kind', 'required_tags') if k in m} for name, m in r['methods'].items()})

    return {'first_nonempty_with_different_qwen_ndcg': compact(different),
            'first_unchanged_qwen_ranking_or_fallback': compact(unchanged)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['full'], default='full')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.parent != pilot.HERE or output.exists():
        parser.error('Output must be a fresh direct child of work/hw3')
    output.mkdir()
    command = shlex.join([sys.executable, *sys.orig_argv[1:]])
    (output / 'command.txt').write_text(command + '\n', encoding='utf-8')
    manifest_path = output / 'run_manifest.json'
    manifest = dict(status='started', mode=args.mode, command=command, cwd=str(Path.cwd()),
                    full_runner_sha256=hw2.digest_file(Path(__file__)), starter_commit=hw2.STARTER_COMMIT,
                    hw2_implementation_sha256=hw2.digest_file(Path(hw2.__file__)), model=hw2.MODEL,
                    model_revision=hw2.REVISION, local_files_only=True, generation_cache=False,
                    qwen_call_order='odd protocol positions: two then one; even: one then two',
                    timings_seconds={}, users_completed=0)
    started = perf_counter()

    def progress(stage, **fields):
        event = dict(stage=stage, pid=os.getpid(), timestamp_utc=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=perf_counter() - started, users_completed=manifest['users_completed'], **fields)
        with (output / 'progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event) + '\n')
        hw2.write_json(output / 'progress.json', event)
        if stage != 'user_complete' or manifest['users_completed'] % 10 == 0:
            print(f"{stage}: {manifest['users_completed']}/100 ({event['elapsed_seconds']:.1f} s)", flush=True)

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f'Signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        progress('protocol_setup')
        protocol, assets, ranker, pop, records, pilot_hash, decoding, template_metrics = prepare()
        cohort_hash = hashlib.sha256(json.dumps(protocol['users'], separators=(',', ':')).encode()).hexdigest()
        manifest.update(protocol_hash=hw2.PROTOCOL_HASH, cutoff=protocol['cutoff'],
                        end_exclusive=protocol['end_exclusive'], repeat_allowed=True, k=10,
                        eligible_assets=len(assets), source_sha256=protocol['source_sha256'],
                        ordered_users=protocol['users'], ordered_users_sha256=cohort_hash,
                        nonempty_truth_users=11, template_matches_archived_hw2=True,
                        template_users_verified=100, pilot_sha256=pilot_hash, decoding=decoding)
        timings = manifest['timings_seconds']
        timings['protocol_evidence_ranker_and_template_audit'] = perf_counter() - started
        hw2.write_json(manifest_path, manifest)
        progress('backend_load')
        load_started = perf_counter()
        backend, snapshot, backend_info = load_backend()
        timings['backend_import_and_load'] = perf_counter() - load_started
        manifest.update(status='running', snapshot=snapshot, backend=backend_info)
        hw2.write_json(manifest_path, manifest)
        progress('inference_started')
        with (output / 'per_user.jsonl').open('x', encoding='utf-8') as log, \
             (output / 'predictions.csv').open('x', encoding='utf-8', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(('method', 'user_id', 'protocol_position', 'rank', 'ISIN'))
            for record in records:
                methods = record['methods']
                template = methods[TEMPLATE]['effective_profile']
                table = record['tag_table']
                for arm in record['qwen_call_order']:
                    required = template[:pilot.ARMS[arm]]
                    result = pilot.generate(pilot.prompt_for(table, required), *backend)
                    result.update(pilot.resolve_profile(result['raw_output'], table, template, required,
                                                        result['generation_error']))
                    methods[arm] = dict(result, required_tags=required,
                                        **pilot.score(result['effective_profile'], ranker, pop, assets,
                                                      set(record['relevant_isins'])))
                log.write(json.dumps(record, ensure_ascii=False) + '\n')
                log.flush()
                for name in METHODS:
                    writer.writerows((name, record['user_id'], record['protocol_position'], idx, isin)
                                     for idx, isin in enumerate(methods[name]['top10'], start=1))
                csv_file.flush()
                manifest['users_completed'] += 1
                progress('user_complete', protocol_position=record['protocol_position'],
                         call_order=record['qwen_call_order'],
                         failures={arm: methods[arm]['failure_kind'] for arm in pilot.ARMS
                                   if methods[arm]['failure_kind']})

        results = pilot.summarize(records)
        if results['methods'][TEMPLATE] != template_metrics:
            raise ValueError('Template results changed during full run')
        for arm in pilot.ARMS:
            outcomes = [r['methods'][arm] for r in records]
            summary = results['methods'][arm]
            summary.update(generations_attempted=len(outcomes),
                           generations_completed=sum(m['raw_output'] is not None for m in outcomes),
                           invalid_outputs=sum(not m['raw_valid'] and m['generation_error'] is None for m in outcomes))
            timings[arm] = {key: summary[key] for key in ('model_generate_seconds', 'generation_pipeline_seconds')}
        results['paired_changes'] = {'two_minus_one': compare(records, TWO, ONE),
                                     'two_minus_template': compare(records, TWO, TEMPLATE),
                                     'one_minus_template': compare(records, ONE, TEMPLATE)}
        hw2.write_json(output / 'metrics.json', dict(results, protocol_hash=hw2.PROTOCOL_HASH,
                                                     template_matches_archived_hw2=True))
        hw2.write_json(output / 'manual_cases.json', manual_cases(records))
        manifest['status'] = ('completed_with_generation_errors' if any(
            results['methods'][arm]['failure_counts'].get('generation_error') for arm in pilot.ARMS)
            else 'completed')
    except BaseException as exc:
        manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                        error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['timings_seconds']['wall_before_final_manifest'] = perf_counter() - started
        hw2.write_json(manifest_path, manifest)
        progress(manifest['status'], **({'error': manifest['error']} if 'error' in manifest else {}))
    return int(manifest['status'] != 'completed')


if __name__ == '__main__':
    raise SystemExit(main())
