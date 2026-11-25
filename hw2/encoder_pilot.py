#!/usr/bin/env python3
"""Run the FAR-Trans HW2 tag-encoder pilot or full frozen cohort."""

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
from importlib.metadata import distributions
import json
import math
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
from time import perf_counter
import traceback
import unicodedata


STARTER_COMMIT = '799e54c0493cf7e2b014152548ae5c18ee24a8f5'
PROTOCOL_HASH = '50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417'
MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
FIELDS = ('assetCategory', 'assetSubCategory', 'sector', 'industry')
MISSING = {'', 'not_available', 'nan'}
DATA_FILES = {'transactions.csv', 'asset_information.csv',
              'customer_information.csv', 'close_prices.csv'}
MAX_NEW_TOKENS = 256
METHODS = ('template', 'llm')
BASELINE_METHODS = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_inputs(course, data, protocol_path):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(course), *args], text=True).strip()

    if git('rev-parse', 'HEAD') != STARTER_COMMIT or git('status', '--porcelain'):
        raise ValueError('Course checkout must be clean and at the pinned commit')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    recorded = protocol.pop('protocol_hash')
    actual = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if recorded != PROTOCOL_HASH or actual != PROTOCOL_HASH:
        raise ValueError(f'Protocol hash mismatch: stored={recorded}, computed={actual}')
    if set(protocol['source_sha256']) != DATA_FILES:
        raise ValueError('Unexpected source CSV list in protocol')
    for name, expected in protocol['source_sha256'].items():
        if digest_file(data / name) != expected:
            raise ValueError(f'Source checksum mismatch: {name}')
    return protocol


def normalize_value(value):
    return ' '.join(unicodedata.normalize('NFKC', value).split()).casefold()


def asset_tags(asset, *, normalized=False):
    convert = normalize_value if normalized else lambda value: value.strip().casefold()
    return tuple(f'{field}={value}' for field in FIELDS
                 if (value := convert(asset.get(field) or '')) not in MISSING)


def build_table(events, tags_by_asset, history):
    counts, latest, buy_counts = Counter(), {}, Counter()
    for day, isin, event_type in events:
        if event_type != 'Buy':
            continue
        buy_counts[isin] += 1
        for tag in tags_by_asset[isin]:
            counts[tag] += 1
            latest[tag] = max(day, latest.get(tag, day))
    if buy_counts != history:
        raise ValueError('Retained past Buy counts disagree with starter.load_data')
    return [{'tag': tag, 'purchase_count': counts[tag], 'last_buy_date': latest[tag]}
            for tag in sorted(counts)]


def template_select(table):
    ordered = sorted(table, key=lambda row: (-row['purchase_count'],
                     -date.fromisoformat(row['last_buy_date']).toordinal(), row['tag']))
    return [row['tag'] for row in ordered[:3]]


def validate_selection(tags, table):
    if not isinstance(tags, list) or len(tags) != min(3, len(table)):
        raise ValueError(f'Expected a JSON array of exactly {min(3, len(table))} tags')
    if not all(isinstance(tag, str) for tag in tags):
        raise ValueError('All selected tags must be strings')
    if len(set(tags)) != len(tags):
        raise ValueError('Selected tags must be unique')
    if not set(tags) <= {row['tag'] for row in table}:
        raise ValueError('Selected tags must match observed tags exactly')
    return tags


class TagTfidf:
    """Binary TF on atomic tags, with smooth IDF and L2-normalized vectors."""

    def __init__(self, tags_by_asset):
        df = Counter(tag for tags in tags_by_asset.values() for tag in set(tags))
        self.idf = {tag: math.log((1 + len(tags_by_asset)) / (1 + freq)) + 1
                    for tag, freq in df.items()}
        self.vectors = {isin: self.vector(tags) for isin, tags in tags_by_asset.items()}

    def vector(self, tags):
        weights = {tag: self.idf[tag] for tag in sorted(set(tags))}
        norm = math.sqrt(math.fsum(w * w for w in weights.values()))
        return {tag: weight / norm for tag, weight in weights.items()}

    def top10(self, tags, popularity, starter):
        if not tags:
            return popularity.copy()
        query = self.vector(tags)
        scores = {isin: math.fsum(weight * query.get(tag, 0.0)
                                 for tag, weight in vector.items())
                  for isin, vector in self.vectors.items()}
        return starter.order(scores)[:10]


def prompt_for(table):
    return (
        'Select the tags that best summarize this purchase history. Use purchase_count '
        'and last_buy_date as evidence. '
        f'Return only a JSON array of exactly {min(3, len(table))} distinct tag strings. '
        'Copy each selected tag exactly from the table. Do not add any explanation or Markdown.\n\n'
        'Observed tags:\n' + json.dumps(table, ensure_ascii=False, indent=2)
    )


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_baseline(directory, protocol, relevant_by_user, starter):
    baseline = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
    if baseline['protocol_hash'] != PROTOCOL_HASH or set(baseline['methods']) != set(BASELINE_METHODS):
        raise ValueError('Baseline metrics do not match the frozen protocol/methods')
    with (directory / 'per_user.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 400 or {row['method'] for row in rows} != set(BASELINE_METHODS):
        raise ValueError('Unexpected baseline per-user scores')
    for method in BASELINE_METHODS:
        subset = [row for row in rows if row['method'] == method]
        if [row['user_id'] for row in subset] != protocol['users']:
            raise ValueError(f'Baseline user order mismatch: {method}')
        scores = [{'relevant_count': int(row['relevant_count']), 'ndcg_at_10': float(row['ndcg_at_10'])}
                  for row in subset]
        if ([row['relevant_count'] for row in scores] != [len(relevant_by_user[u]) for u in protocol['users']]
                or starter.aggregate(scores) != baseline['methods'][method]):
            raise ValueError(f'Baseline labels or metric mismatch: {method}')
    return baseline['methods']


def save_partial_record(output, record):
    with (output / 'per_user.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    with (output / 'predictions.csv').open('a', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        for method in METHODS:
            writer.writerows((method, record['user_id'], rank, isin)
                             for rank, isin in enumerate(record['methods'][method]['top10'], 1))
    with (output / 'per_user.csv').open('a', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerows((record['user_id'], method, record['relevant_count'],
                          record['methods'][method]['ndcg_at_10']) for method in METHODS)


def summarize_full(records, baseline, relevant_by_user, report, output):
    nonempty = [r for r in records if r['relevant_count']]
    if (len(records) != 100 or len(nonempty) != 11
            or [r['user_id'] for r in records] != report['ordered_users']):
        raise ValueError('Full results do not match the frozen cohort and truth counts')
    differences = [r['methods']['llm']['ndcg_at_10'] - r['methods']['template']['ndcg_at_10']
                   for r in records]
    metrics = {'protocol_hash': PROTOCOL_HASH, 'methods': baseline | report['metrics'],
               'paired_llm_minus_template': {
                   'ndcg_at_10': math.fsum(differences) / len(records),
                   'ndcg_at_10_nonempty': math.fsum(d for d, r in zip(differences, records)
                                                    if r['relevant_count']) / len(nonempty)},
               'changes': {key: sum(r['changes'][key] for r in records)
                           for key in ('tag_set', 'top10_order', 'top10_membership')}}
    case = next((r for r in nonempty if r['changes']['top10_order']), nonempty[0])
    write_json(output / 'manual_case.json', {
        'case': 'A', 'selection': ('first protocol-order nonempty user with different rankings'
                                   if case['changes']['top10_order'] else 'first nonempty user'),
        'eligible_future_buy_isins': sorted(relevant_by_user[case['user_id']]),
        'template_top10': case['methods']['template']['top10'],
        'llm_top10': case['methods']['llm']['top10'],
    })
    write_json(output / 'metrics.json', metrics)
    report['changes'] = metrics['changes']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--mode', choices=['pilot', 'full'], default='pilot')
    args = parser.parse_args()
    full = args.mode == 'full'
    if full and args.device != 'mps':
        parser.error('Full cohort requires Apple MPS FP16')
    started = perf_counter()
    output = args.output_dir.resolve()
    baseline_dir = args.protocol.resolve().parent
    protected = (args.course_dir.resolve(), args.data_dir.resolve(), baseline_dir,
                 (baseline_dir.parent / 'far-trans-hw2-encoder-pilot').resolve())
    if any(output.is_relative_to(path) for path in protected):
        parser.error('Output directory must be outside the clone, dataset, and prior run directories')
    output.mkdir(exist_ok=False)
    # macOS's framework launcher rewrites orig_argv[0]; keep the venv interpreter.
    command = shlex.join([sys.executable, *sys.orig_argv[1:]])
    (output / 'command.txt').write_text(command + '\n', encoding='utf-8')
    timings = {}
    records, completed_records = [], []
    report = {'run_type': args.mode, 'status': 'started', 'working_directory': str(Path.cwd()),
              'command': command, 'implementation_sha256': digest_file(Path(__file__)),
              'starter_commit': STARTER_COMMIT, 'protocol_hash': PROTOCOL_HASH,
              'model': MODEL, 'model_revision': REVISION, 'timings_seconds': timings}
    if full:
        report['actual_launch_argv'] = [sys.executable, *sys.orig_argv[1:]]
        report['original_four_baseline_combined_wall_seconds'] = 3.18
        for name, header in [('predictions.csv', ['method', 'user_id', 'rank', 'ISIN']),
                             ('per_user.csv', ['user_id', 'method', 'relevant_count', 'ndcg_at_10'])]:
            with (output / name).open('x', encoding='utf-8', newline='') as stream:
                csv.writer(stream).writerow(header)
        (output / 'per_user.jsonl').touch(exist_ok=False)
    else:
        report['users'] = records

    def save():
        if full:
            report['users_completed'] = len(completed_records)
        write_json(output / ('run_manifest.json' if full else 'pilot.json'), report)

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f'Signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    save()

    try:
        setup = perf_counter()
        protocol = verify_inputs(args.course_dir, args.data_dir, args.protocol)
        report['verified_source_sha256'] = protocol['source_sha256']
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(args.course_dir.resolve() / 'project/far-trans'))
        import starter

        cutoff = protocol['cutoff']
        days = (date.fromisoformat(protocol['end_exclusive']) - date.fromisoformat(cutoff)).days
        assets, profiles, history, truth, end, excluded = starter.load_data(args.data_dir, cutoff, days)
        if (sorted(assets) != protocol['eligible_assets'] or end != protocol['end_exclusive']
                or protocol['exclude_seen'] or protocol['k'] != 10):
            raise ValueError('Starter data does not match the frozen eligible universe/protocol')
        if starter.select_users(profiles, history, 'warm', 100, None) != protocol['users']:
            raise ValueError('Starter warm cohort does not match the frozen protocol order')
        pilot_tags = {isin: asset_tags(asset) for isin, asset in assets.items()}
        tags_by_asset = pilot_tags
        eligible = set(assets)
        relevant_by_user = {u: truth.get(u, set()) & eligible for u in protocol['users']}
        if full:
            if len(assets) != 767 or sum(bool(r) for r in relevant_by_user.values()) != 11:
                raise ValueError('Unexpected full-cohort eligibility or truth counts')
            baseline = verify_baseline(baseline_dir, protocol, relevant_by_user, starter)
            report['baseline_artifact_sha256'] = {p.name: digest_file(p) for p in baseline_dir.iterdir()
                                                  if p.is_file()}
            tags_by_asset = {isin: asset_tags(asset, normalized=True) for isin, asset in assets.items()}
            changed = sum(tags_by_asset[isin] != pilot_tags[isin] for isin in assets)
            report['normalization'] = {'method': 'Unicode NFKC, collapse whitespace, casefold',
                                       'eligible_assets_checked': len(assets), 'changed_assets': changed}
            if changed:
                raise ValueError(f'Normalization changed tags on {changed} eligible assets')
            report['ordered_users'] = protocol['users']
        events = starter.scan_recent_events(args.data_dir, cutoff, assets)
        for position, uid in enumerate(protocol['users'], start=1):
            table = build_table(events.get(uid, ()), tags_by_asset, history[uid])
            if full or len(table) > 3:
                records.append({'protocol_position': position, 'user_id': uid,
                                'tag_table': table, 'prompt': prompt_for(table)})
            if not full and len(records) == 3:
                break
        del events
        if not full and len(records) != 3:
            raise ValueError('Could not find three users with more than three observed tags')
        ranker = TagTfidf(tags_by_asset)
        popularity = starter.order(starter.popularity_scores(history, assets))[:10]
        report.update({'cutoff': cutoff, 'end_exclusive': end, 'eligible_assets': len(assets),
                       'tfidf_vocabulary_size': len(ranker.idf), 'excluded_rows': excluded})
        timings['verification_data_preparation_and_tfidf_fit'] = perf_counter() - setup
        save()

        load_started = perf_counter()
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if args.device == 'mps' else torch.float32
        report['backend'] = {'engine': 'Hugging Face Transformers / PyTorch', 'device': args.device,
                             'dtype': str(dtype), 'attention': 'eager', 'platform': platform.platform(),
                             'python': platform.python_version(),
                             'dependencies': dict(sorted((dist.metadata['Name'], dist.version)
                                                         for dist in distributions()))}
        report['decoding'] = {'do_sample': False, 'num_beams': 1, 'enable_thinking': False,
                              'max_new_tokens': MAX_NEW_TOKENS, 'shots': 0}
        save()
        if args.device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('Requested PyTorch MPS device is unavailable')
        snapshot = Path(snapshot_download(
            MODEL, revision=REVISION,
            allow_patterns=['*.json', '*.safetensors', 'merges.txt'], local_files_only=full))
        if snapshot.name != REVISION:
            raise ValueError(f'Unexpected model snapshot: {snapshot}')
        report['model_snapshot'] = str(snapshot)
        report['model_cache_only'] = full
        tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=dtype, attn_implementation='eager', use_safetensors=True,
            trust_remote_code=False).to(args.device).eval()

        def synchronize():
            if args.device == 'mps':
                torch.mps.synchronize()

        synchronize()
        report['backend']['actual_model_device'] = str(next(model.parameters()).device)
        report['backend']['actual_model_dtype'] = str(next(model.parameters()).dtype)
        timings['backend_import_snapshot_and_model_load'] = perf_counter() - load_started
        save()

        for record in records:
            table = record['tag_table']
            per_user = record['timings_seconds'] = {}
            t = perf_counter()
            template = validate_selection(template_select(table), table)
            per_user['template_selection'] = perf_counter() - t
            record['raw_output'] = None
            record['rendered_prompt'] = None
            record['generation_attempted'] = False
            record['generation_completed'] = False
            record['fallback_reason'] = None
            record['failure_kind'] = None
            llm = template
            if table:
                report['active_protocol_position'] = record['protocol_position']
                save()
                t = perf_counter()
                try:
                    rendered = tokenizer.apply_chat_template(
                        [{'role': 'user', 'content': record['prompt']}], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False)
                    record['rendered_prompt'] = rendered
                    inputs = tokenizer(rendered, return_tensors='pt',
                                       add_special_tokens=False).to(args.device)
                    record['prompt_token_count'] = inputs['input_ids'].shape[1]
                    synchronize()
                    g = perf_counter()
                    try:
                        record['generation_attempted'] = True
                        with torch.inference_mode():
                            output_ids = model.generate(
                                **inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                                temperature=None, top_p=None, top_k=None)
                        synchronize()
                    finally:
                        per_user['model_generate'] = perf_counter() - g
                    generated = output_ids[0, record['prompt_token_count']:].tolist()
                    record['generated_token_count'] = len(generated)
                    record['raw_output_with_special_tokens'] = tokenizer.decode(
                        generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    record['raw_output'] = tokenizer.decode(
                        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    record['generation_completed'] = True
                    try:
                        llm = validate_selection(json.loads(record['raw_output']), table)
                    except json.JSONDecodeError as error:
                        record['failure_kind'] = 'invalid_json'
                        record['fallback_reason'] = f'{type(error).__name__}: {error}'
                    except ValueError as error:
                        record['failure_kind'] = 'invalid_selection'
                        record['fallback_reason'] = f'{type(error).__name__}: {error}'
                except Exception as error:
                    record['failure_kind'] = 'generation_error'
                    record['fallback_reason'] = f'{type(error).__name__}: {error}'
                    record['inference_traceback'] = traceback.format_exc()
                finally:
                    per_user['llm_pipeline'] = perf_counter() - t
            record['template_fallback'] = record['fallback_reason'] is not None
            record['used_popularity'] = not table
            record['methods'] = {}
            relevant = relevant_by_user[record['user_id']]
            record['relevant_count'] = len(relevant)
            for name, tags in [('template', template), ('llm', llm)]:
                t = perf_counter()
                top10 = starter.validate_ranking(ranker.top10(tags, popularity, starter), assets)
                per_user[f'{name}_ranking'] = perf_counter() - t
                record['methods'][name] = {'selected_tags': tags, 'top10': top10,
                                           'ndcg_at_10': starter.ndcg10(top10, relevant)}
            template_top10 = record['methods']['template']['top10']
            llm_top10 = record['methods']['llm']['top10']
            record['changes'] = {'tag_set': set(template) != set(llm),
                                 'top10_order': template_top10 != llm_top10,
                                 'top10_membership': set(template_top10) != set(llm_top10)}
            if full:
                save_partial_record(output, record)
            completed_records.append(record)
            report['active_protocol_position'] = None
            save()
            if full and len(completed_records) % 10 == 0:
                print(f'Completed {len(completed_records)}/{len(records)} users', flush=True)

        report['metrics'] = {method: starter.aggregate([
            {'relevant_count': r['relevant_count'], 'ndcg_at_10': r['methods'][method]['ndcg_at_10']}
            for r in completed_records]) for method in METHODS}
        completed = sum(r['generation_completed'] for r in completed_records)
        report['users_with_tags'] = sum(bool(r['tag_table']) for r in completed_records)
        report['generations_attempted'] = sum(r['generation_attempted'] for r in completed_records)
        report['generations_completed'] = completed
        report['template_fallbacks'] = sum(r['template_fallback'] for r in completed_records)
        failure_counts = Counter(r['failure_kind'] for r in completed_records)
        report['failure_counts'] = {kind: failure_counts[kind] for kind in
                                    ('generation_error', 'invalid_json', 'invalid_selection')}
        for scope, keys in [('template_method', ('template_selection', 'template_ranking')),
                            ('llm_method', ('llm_pipeline', 'llm_ranking')),
                            ('llm_model_generate_only', ('model_generate',))]:
            timings[scope] = math.fsum(r['timings_seconds'].get(key, 0.0)
                                       for r in completed_records for key in keys)
        if full:
            summarize_full(completed_records, baseline, relevant_by_user, report, output)
        report['status'] = ('completed' if completed == report['users_with_tags'] or full
                            else 'inference_incomplete')
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        report['error'] = traceback.format_exc()
        raise
    except Exception:
        report['status'] = 'error'
        report['error'] = traceback.format_exc()
        raise
    finally:
        timings['total_run_before_final_report_write'] = perf_counter() - started
        save()
    print(f"{args.mode} {report['status']}: {completed}/{report['users_with_tags']} generations, "
          f"{report['template_fallbacks']} template fallbacks; {output}")
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
