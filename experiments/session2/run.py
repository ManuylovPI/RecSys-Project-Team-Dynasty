#!/usr/bin/env python3
"""Local evidence pipeline: prepare, acquire, smoke, infer, evaluate (automatic diagnostic)."""
import argparse
import csv
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from encoder import (FIELDS, SYSTEM, USER, TextQueryScorer, asset_text, automatic_check,
                     compact, digest, history_input, messages, normalize, template)

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def load(path):
    return json.loads(path.read_text())


def append(path, value):
    with path.open('a') as stream:
        stream.write(compact(value) + '\n')
        stream.flush()


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def starter_at(path):
    spec = importlib.util.spec_from_file_location('course_starter', path / 'starter.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_protocol(protocol):
    assert protocol['cutoff'] == '2021-06-01'
    assert protocol['end_exclusive'] == '2021-07-01'
    assert len(protocol['users']) == 100 and protocol['cohort_selection'] == 'warm'
    assert protocol['exclude_seen'] is False and protocol['k'] == 10
    assert protocol['candidate_count'] == 50
    raw = {k: v for k, v in protocol.items() if k != 'protocol_hash'}
    import hashlib
    assert hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest() == protocol['protocol_hash']


def prepare(args, starter):
    started = time.perf_counter()
    baseline = args.output / 'baseline'
    command = [sys.executable, str(args.starter / 'starter.py'), 'run',
               '--data-dir', str(args.data), '--output-dir', str(baseline)]
    t = time.perf_counter()
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    (args.output / 'baseline_stdout.txt').write_text(result.stdout + result.stderr)
    baseline_seconds = time.perf_counter() - t
    protocol = load(baseline / 'protocol.json')
    check_protocol(protocol)
    save(args.output / 'protocol.json', protocol)
    t = time.perf_counter()
    assets, profiles, histories, truth, end, excluded = starter.load_data(args.data, '2021-06-01', 30)
    assert starter.select_users(profiles, histories, 'warm', 100, None) == protocol['users']
    assert sorted(assets) == protocol['eligible_assets']
    assert all(row['timestamp'][:10] < protocol['cutoff'] for row in assets.values())
    # Independent past-event scan asserts that no future Buy can have entered input counts.
    events = starter.scan_recent_events(args.data, protocol['cutoff'], assets)
    for uid in protocol['users']:
        assert Counter(i for stamp, i, kind in events[uid] if kind == 'Buy') == histories[uid]
        assert all(stamp < protocol['cutoff'] for stamp, _, _ in events[uid])
    corpus = {i: asset_text({f: normalize(assets[i].get(f)) for f in FIELDS}) for i in sorted(assets)}
    scorer = TextQueryScorer(corpus, starter.popularity_scores(histories, assets))
    shared_seconds = time.perf_counter() - t
    frozen = {'config': CONFIG, 'fields': FIELDS, 'system': SYSTEM, 'user': USER,
              'corpus_hash': digest(corpus), 'idf_hash': digest(scorer.idf),
              'protocol_hash': protocol['protocol_hash'],
              'scorer_source_hash': digest((HERE / 'encoder.py').read_text()),
              'runner_source_hash': digest(Path(__file__).read_text()),
              'grounding_status': 'pending human review; automatic-only diagnostic is not final treatment'}
    frozen['method_config_hash'] = digest(frozen)
    save(args.output / 'method_config.json', frozen)
    save(args.output / 'corpus.json', corpus)
    save(args.output / 'tfidf.json', {'df': scorer.df, 'idf': scorer.idf})
    save(args.output / 'popularity.json', scorer.popularity)
    payloads, templates, sidecar, predictions = {}, {}, {}, {}
    template_seconds = centroid_seconds = 0.0
    diagnostics = {}
    for uid in protocol['users']:
        payload = history_input(histories[uid], assets)
        assert list(payload) == ['history']
        assert all(list(row) == ['buy_count', *FIELDS] for row in payload['history'])
        payloads[uid] = payload
        t = time.perf_counter()
        templates[uid] = template(payload)
        ranking, info = scorer.rank(templates[uid])
        template_seconds += time.perf_counter() - t
        predictions[uid] = {'template_query_tfidf': ranking}
        diagnostics[uid] = {'template': info}
        t = time.perf_counter()
        ranking, info = scorer.centroid(histories[uid])
        predictions[uid]['original_text_cbf_7fields'] = ranking
        centroid_seconds += time.perf_counter() - t
        diagnostics[uid]['centroid'] = info
        sidecar[uid] = [{'ISIN': i, 'buy_count': n, 'metadata_timestamp': assets[i]['timestamp']}
                        for i, n in sorted(histories[uid].items(), key=lambda p: (-p[1], p[0]))]
    save(args.output / 'payloads.json', payloads)
    save(args.output / 'templates.json', templates)
    save(args.output / 'provenance_sidecar.json', sidecar)
    save(args.output / 'control_diagnostics.json', diagnostics)
    save(args.output / 'truth.json', {uid: sorted(truth.get(uid, set())) for uid in protocol['users']})
    save(args.output / 'control_predictions.json', predictions)
    metrics = evaluate_predictions(starter, protocol, truth, predictions, args.output / 'control')
    with (baseline / 'predictions.csv').open() as stream:
        grouped = {}
        for row in csv.DictReader(stream):
            grouped.setdefault((row['user_id'], row['method']), []).append(row['ISIN'])
    assert len(grouped) == 400
    for ranking in grouped.values():
        starter.validate_ranking(ranking, protocol['eligible_assets'])
    assert starter.ndcg10(protocol['eligible_assets'][:10], set()) == 0
    check_protocol(load(args.output / 'control' / 'protocol.json'))
    assert load(args.output / 'control' / 'protocol.json') == protocol
    save(args.output / 'validation.json', {
        'users': len(payloads), 'eligible_assets': len(assets),
        'nonempty_truth_users': sum(bool(truth.get(uid)) for uid in payloads),
        'baseline_lists_checked': len(grouped), 'control_lists_checked': len(payloads) * 2,
        'matching_protocol': True, 'ten_unique_eligible_ids': True,
        'empty_truth_zero': True, 'input_schema_allowlist': ['buy_count', *FIELDS],
        'no_future_transactions': 'independent past-event counts equal every selected history',
        'no_later_metadata': 'all selected asset timestamps strictly before cutoff',
        'no_truth_input': 'payload constructor accepts only historical counts and as-of assets',
        'human_grounding_review': 'pending'})
    save(args.output / 'prepare_timings.json', {
        'baseline_whole_subprocess_seconds': baseline_seconds,
        'shared_data_asof_audit_corpus_fit_seconds': shared_seconds,
        'template_render_and_score_seconds': template_seconds,
        'centroid_score_seconds': centroid_seconds,
        'prepare_total_including_duplicate_load_evaluation_io_seconds': time.perf_counter() - started,
        'baseline_command': command})
    print(json.dumps(metrics, indent=2))


def evaluate_predictions(starter, protocol, truth, predictions, destination):
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / 'protocol.json', protocol)
    records, rows = [], []
    for uid in protocol['users']:
        relevant = set(truth.get(uid, [])) & set(protocol['eligible_assets'])
        for method, ranking in predictions[uid].items():
            starter.validate_ranking(ranking, protocol['eligible_assets'])
            score = starter.ndcg10(ranking, relevant)
            assert relevant or score == 0.0
            records.append({'user_id': uid, 'method': method, 'relevant_count': len(relevant),
                            'ndcg_at_10': score})
            rows.extend({'method': method, 'user_id': uid, 'rank': rank, 'ISIN': i}
                        for rank, i in enumerate(ranking, 1))
    for name, data in [('per_user.csv', records), ('predictions.csv', rows)]:
        with (destination / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    metrics = {method: starter.aggregate([r for r in records if r['method'] == method])
               for method in sorted(predictions[protocol['users'][0]])}
    save(destination / 'metrics.json', metrics)
    return metrics


def acquire(args):
    from huggingface_hub import snapshot_download
    t = time.perf_counter()
    snapshot = snapshot_download(CONFIG['model'], revision=CONFIG['revision'],
                                 cache_dir=str(args.models),
                                 allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'])
    assert Path(snapshot).name == CONFIG['revision']
    save(args.output / 'model_acquisition.json', {'snapshot': snapshot, 'revision': CONFIG['revision'],
                                                 'seconds': time.perf_counter() - t})
    print(snapshot)


def inference(args, smoke=False):
    import importlib.metadata
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    start = time.perf_counter()
    protocol = load(args.output / 'protocol.json')
    payloads = load(args.output / 'payloads.json')
    frozen = load(args.output / 'method_config.json')
    assert frozen['config'] == CONFIG
    assert frozen['scorer_source_hash'] == digest((HERE / 'encoder.py').read_text())
    snapshot = load(args.output / 'model_acquisition.json')['snapshot']
    assert Path(snapshot).name == CONFIG['revision']
    t = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    encoded = {uid: tokenizer.apply_chat_template(messages(payloads[uid]), tokenize=True,
                                                  add_generation_prompt=True, enable_thinking=False)
               for uid in protocol['users']}
    lengths = {uid: len(ids) for uid, ids in encoded.items()}
    save(args.output / 'exact_tokens.json', {'per_user': lengths, 'min': min(lengths.values()),
         'median': statistics.median(lengths.values()), 'max': max(lengths.values()),
         'overflows': sum(n + 256 > 8192 for n in lengths.values()), 'truncation': False})
    tokenization_seconds = time.perf_counter() - t
    assert torch.backends.mps.is_available(), 'MPS required by frozen configuration'
    t = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        dtype=torch.float16, attn_implementation='sdpa').to('mps').eval()
    torch.mps.synchronize()
    model_load_seconds = time.perf_counter() - t
    environment = {'python': sys.version, 'platform': platform.platform(),
        'machine': platform.machine(), 'processor': platform.processor(),
        'packages': {name: importlib.metadata.version(name) for name in
                     ['torch', 'transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'safetensors']},
        'torch_cuda': torch.version.cuda, 'mps_available': torch.backends.mps.is_available(),
        'snapshot': snapshot, 'model_revision': CONFIG['revision'], 'config': CONFIG,
        'mps_fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'unset'),
        'hardware': subprocess.check_output(['system_profiler', 'SPHardwareDataType'], text=True)}
    # Hardware dump contains local serial/UUID: private evidence only.
    save(args.output / ('smoke_environment.json' if smoke else 'environment.json'), environment)
    users = protocol['users']
    if smoke:
        users = list(dict.fromkeys([users[0], max(users, key=lambda uid: lengths[uid])]))
    filename = args.output / ('smoke_responses.jsonl' if smoke else 'responses_seed42.jsonl')
    previous = read_lines(filename)
    done = {r['user_id'] for r in previous}
    assert len(previous) == len(done), 'Duplicate cached responses'
    for old in previous:
        assert old['method_config_hash'] == frozen['method_config_hash']
    invocation = {'smoke': smoke, 'cache_hits': len(done), 'model_load_seconds': model_load_seconds,
                  'tokenization_seconds': tokenization_seconds, 'new_attempts': 0}
    for uid in users:
        if uid in done:
            continue
        if time.perf_counter() - start > CONFIG['run_seconds']:
            break
        import hashlib
        seed = int(hashlib.sha256(f"{CONFIG['seed']}:{uid}".encode()).hexdigest()[:8], 16)
        row = {'user_id': uid, 'seed': seed, 'replicate_seed': 42, 'input_tokens': lengths[uid],
               'payload_hash': digest(payloads[uid]), 'messages': messages(payloads[uid]),
               'method_config_hash': frozen['method_config_hash'], 'raw_text': '',
               'output_tokens': 0, 'error': None, 'automatic_failures': []}
        t = time.perf_counter()
        if lengths[uid] + 256 > 8192:
            row['error'] = 'context_overflow'
        else:
            try:
                set_seed(seed)
                input_ids = torch.tensor([encoded[uid]], device='mps')
                torch.mps.synchronize()
                with torch.inference_mode():
                    output = model.generate(
                        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                        do_sample=True, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                        repetition_penalty=1.0, num_beams=1, num_return_sequences=1,
                        max_new_tokens=256, max_time=60, eos_token_id=151645, pad_token_id=151643,
                        use_cache=True)
                torch.mps.synchronize()
                ids = output[0, lengths[uid]:].tolist()
                row['output_token_ids'] = ids
                row['output_tokens'] = len(ids)
                row['raw_text'] = tokenizer.decode(ids, skip_special_tokens=True)
                row['ended_eos'] = bool(ids and ids[-1] == 151645)
                row['stop_reason'] = 'eos' if row['ended_eos'] else ('token_cap' if len(ids) == 256 else 'deadline')
                row['automatic_failures'] = automatic_check(row['raw_text'], row['ended_eos'])
                if row['stop_reason'] == 'deadline':
                    row['error'] = 'generation_deadline'
            except Exception as error:
                row['error'] = f'{type(error).__name__}: {error}'
                torch.mps.empty_cache()
        row['seconds'] = time.perf_counter() - t
        row['tokens_per_second_including_prefill'] = row['output_tokens'] / row['seconds']
        row['human_grounding'] = 'pending'
        row['mps_current_allocated_bytes'] = torch.mps.current_allocated_memory()
        row['mps_driver_allocated_bytes'] = torch.mps.driver_allocated_memory()
        append(filename, row)
        invocation['new_attempts'] += 1
        print(f"{len(done) + invocation['new_attempts']}/{len(users)} tokens={row['output_tokens']} "
              f"seconds={row['seconds']:.2f} failures={row['automatic_failures']} error={row['error']}", flush=True)
        if row['error'] and ('out of memory' in row['error'].lower()):
            break
    invocation['wall_seconds_including_loading_tokenization_and_response_io'] = time.perf_counter() - start
    invocation['attempted_total'] = len(read_lines(filename))
    invocation['complete_generation_attempts'] = invocation['attempted_total'] == len(users)
    append(args.output / 'inference_invocations.jsonl', invocation)


def evaluate(args, starter):
    t = time.perf_counter()
    protocol = load(args.output / 'protocol.json')
    check_protocol(protocol)
    responses = read_lines(args.output / 'responses_seed42.jsonl')
    by_user = {r['user_id']: r for r in responses}
    assert len(by_user) == len(responses) and set(by_user) <= set(protocol['users'])
    frozen = load(args.output / 'method_config.json')
    assert all(r['method_config_hash'] == frozen['method_config_hash'] for r in responses)
    payloads = load(args.output / 'payloads.json')
    assert all(r['payload_hash'] == digest(payloads[r['user_id']]) for r in responses)
    scorer = TextQueryScorer(load(args.output / 'corpus.json'), load(args.output / 'popularity.json'))
    assert digest(scorer.idf) == frozen['idf_hash']
    templates = load(args.output / 'templates.json')
    truth = load(args.output / 'truth.json')
    controls = load(args.output / 'control_predictions.json')
    predictions, queue, diagnostics = {}, [], []
    counts = Counter()
    for index, uid in enumerate(protocol['users'], 1):
        row = by_user.get(uid)
        reason = ('unattempted_incomplete' if row is None else
                  row['error'] or ','.join(row['automatic_failures']))
        query = templates[uid] if reason else row['raw_text']
        ranking, info = scorer.rank(query)
        if reason:
            counts[reason] += 1
        else:
            counts['mechanically_valid_pending_human'] += 1
        predictions[uid] = dict(controls[uid], llm_automatic_only_seed42=ranking)
        source_values = {v for entry in payloads[uid]['history'] for f in FIELDS
                         if (v := entry[f]) is not None}
        raw = row['raw_text'] if row else ''
        coverage = {v: v.casefold() in raw.casefold() for v in sorted(source_values)}
        diagnostics.append({'user_id': uid, 'fallback_reason': reason or None,
                            'source_attribute_literal_coverage': coverage, **info})
        queue.append({'anonymous_user': f'U{index:03}', 'user_id': uid,
                      'history': payloads[uid], 'raw_profile': raw,
                      'automatic_failures': row['automatic_failures'] if row else ['unattempted'],
                      'reviewer': None, 'verdict': 'pending', 'clauses_and_support': [],
                      'instructions': 'Review each assertion against supplied fields; record clause, entry/field, verdict and reason. No rankings or labels are included here.'})
    save(args.output / 'human_grounding_queue.json', queue)
    save(args.output / 'treatment_diagnostics.json', diagnostics)
    metrics = evaluate_predictions(starter, protocol, truth, predictions, args.output / 'automatic_diagnostic')
    complete = len(responses) == len(protocol['users'])
    save(args.output / 'coverage.json', {'attempted': len(responses), 'evaluation_users': 100,
        'generation_complete': complete, 'status': 'automatic-only diagnostic; final human-reviewed treatment incomplete',
        'fallback_and_validation_counts': counts, 'human_review_completed': 0,
        'unattempted_users': 100 - len(responses), 'evaluation_seconds': time.perf_counter() - t,
        'note': 'All users retained. Unattempted tails, if any, use explicitly labelled template placeholders; not successful LLM generations.'})
    # Anonymize original identifiers in a separately hand-checkable example.
    uid = max(protocol['users'], key=lambda u: starter.ndcg10(predictions[u]['template_query_tfidf'], set(truth[u])))
    ids = sorted(set(truth[uid]) | {i for rank in predictions[uid].values() for i in rank})
    aliases = {i: f'A{n:03}' for n, i in enumerate(ids, 1)}
    example = {'user': f"U{protocol['users'].index(uid)+1:03}",
               'truth': [aliases[i] for i in truth[uid]], 'methods': {}}
    for method, ranking in predictions[uid].items():
        gains = [1 / math.log2(rank + 1) if i in truth[uid] else 0.0 for rank, i in enumerate(ranking, 1)]
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(truth[uid])) + 1))
        example['methods'][method] = {'ranked_ids': [aliases[i] for i in ranking],
            'gains': gains, 'dcg': sum(gains), 'idcg': ideal, 'ndcg': sum(gains) / ideal}
    save(args.output / 'anonymized_example.json', example)
    save(args.output / 'example_private_mapping.json', {'user_id': uid, 'asset_aliases': aliases})
    print(json.dumps({'coverage': load(args.output / 'coverage.json'), 'metrics': metrics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'acquire', 'smoke', 'infer', 'evaluate'])
    parser.add_argument('--starter', type=Path, default=Path('.local/course-starter'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path('models/huggingface'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    append(args.output / 'commands.jsonl', {'argv': sys.argv, 'cwd': os.getcwd(),
                                          'unix_time': time.time(), 'config': CONFIG})
    if args.stage == 'acquire':
        acquire(args)
    elif args.stage in ('smoke', 'infer'):
        inference(args, smoke=args.stage == 'smoke')
    else:
        starter = starter_at(args.starter)
        if args.stage == 'prepare':
            prepare(args, starter)
        else:
            evaluate(args, starter)


if __name__ == '__main__':
    main()
