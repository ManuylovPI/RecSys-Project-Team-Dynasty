#!/usr/bin/env python3
"""Run the frozen, four-user FAR-Trans HW3 profile pilot on Apple MPS."""

import argparse
import json
import platform
import shlex
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
COURSE = WORK / 'hw2/RecSys-LLMs'
BASELINE = WORK / 'far-trans-hw2-baselines'
ARCHIVE = WORK / 'far-trans-hw2-encoder-full'
DATA = WORK / 'data/FAR-Trans'
sys.path[:0] = [str(WORK / 'hw2'), str(COURSE / 'project/far-trans')]
import encoder_pilot as hw2
import starter

ARMS = {'qwen_require_two': 2, 'qwen_require_one': 1}


def select_cohort(users, tables):
    large = [uid for uid in users if len(tables[uid]) > 3][:3]
    small = [uid for uid in users if len(tables[uid]) <= 3][:1]
    if len(large) != 3 or len(small) != 1:
        raise ValueError('Frozen cohort does not contain both requested strata')
    chosen = set(large + small)
    return [uid for uid in users if uid in chosen]


def prompt_for(table, required):
    instruction, evidence = hw2.prompt_for(table).split('\n\nObserved tags:\n', 1)
    return (instruction + '\nRequired tags (include every listed tag exactly): '
            + json.dumps(required, ensure_ascii=False) + '\n\nObserved tags:\n' + evidence)


def resolve_profile(raw, table, template, required, generation_error=None):
    parsed = None
    error, kind = generation_error, 'generation_error' if generation_error else None
    if kind is None:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            kind, error = 'invalid_json', str(exc)
    missing = ([tag for tag in required if tag not in parsed]
               if isinstance(parsed, list) else None)
    if kind is None:
        try:
            hw2.validate_selection(parsed, table)
        except ValueError as exc:
            kind, error = 'invalid_selection', str(exc)
        else:
            if missing:
                kind, error = 'missing_required_tags', 'Missing exact required tags: ' + repr(missing)
    effective = hw2.validate_selection(template if kind else parsed, table)
    if any(tag not in effective for tag in required):
        raise ValueError('Effective profile fails its required-tag constraint')
    return {'parsed_output': parsed, 'raw_has_all_required_tags': missing == [],
            'raw_missing_required_tags': missing, 'raw_valid': kind is None,
            'failure_kind': kind, 'failure_reason': error, 'template_fallback': kind is not None,
            'effective_profile': effective}


def prepare():
    protocol = hw2.verify_inputs(COURSE, DATA, BASELINE / 'protocol.json')
    cutoff, end = protocol['cutoff'], protocol['end_exclusive']
    days = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    assets, profiles, history, truth, actual_end, _ = starter.load_data(DATA, cutoff, days)
    users = starter.select_users(profiles, history, 'warm', 100, None)
    if (users != protocol['users'] or len(users) != 100 or sorted(assets) != protocol['eligible_assets']
            or len(assets) != 767 or actual_end != end or protocol['exclude_seen'] or protocol['k'] != 10):
        raise ValueError('Rebuilt inputs do not match the frozen HW2 protocol')
    tags = {isin: hw2.asset_tags(asset, normalized=True) for isin, asset in assets.items()}
    events = starter.scan_recent_events(DATA, cutoff, assets)
    tables = {uid: hw2.build_table(events.get(uid, ()), tags, history[uid]) for uid in users}
    chosen = select_cohort(users, tables)

    archived = [json.loads(line) for line in (ARCHIVE / 'per_user.jsonl').read_text().splitlines()]
    manifest = json.loads((ARCHIVE / 'run_manifest.json').read_text())
    if ([row['user_id'] for row in archived] != users or manifest['protocol_hash'] != hw2.PROTOCOL_HASH
            or hw2.digest_file(Path(hw2.__file__)) != manifest['implementation_sha256']
            or any(tables[row['user_id']] != row['tag_table'] for row in archived)):
        raise ValueError('Rebuilt tag tables or HW2 implementation disagree with the HW2 archive')
    relevant = {uid: truth.get(uid, set()) & assets.keys() for uid in chosen}
    pop = starter.order(starter.popularity_scores(history, assets))[:10]
    return protocol, assets, chosen, tables, relevant, pop, hw2.TagTfidf(tags)


def generate(prompt, torch, tokenizer, model):
    started = perf_counter()
    record = dict(prompt=prompt, rendered_prompt=None, raw_output=None,
                  raw_output_with_special_tokens=None, input_tokens=None, output_tokens=None,
                  model_generate_seconds=None, generation_error=None)
    try:
        rendered = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        record['rendered_prompt'] = rendered
        inputs = tokenizer(rendered, return_tensors='pt', add_special_tokens=False).to('mps')
        n = record['input_tokens'] = inputs['input_ids'].shape[1]
        torch.mps.synchronize()
        model_started = perf_counter()
        try:
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, num_beams=1,
                                        max_new_tokens=hw2.MAX_NEW_TOKENS,
                                        temperature=None, top_p=None, top_k=None)
            torch.mps.synchronize()
        finally:
            record['model_generate_seconds'] = perf_counter() - model_started
        tokens = output[0, n:].tolist()
        record['output_tokens'] = len(tokens)
        record['raw_output'] = tokenizer.decode(tokens, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
        record['raw_output_with_special_tokens'] = tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except Exception as exc:
        record['generation_error'] = f'{type(exc).__name__}: {exc}'
    record['generation_pipeline_seconds'] = perf_counter() - started
    return record


def score(profile, ranker, pop, assets, truth):
    top10 = starter.validate_ranking(ranker.top10(profile, pop, starter), assets)
    return {'top10': top10, 'ndcg_at_10': starter.ndcg10(top10, truth)}


def summarize(records):
    methods = {}
    for arm in ('template', *ARMS):
        outcomes = [r['methods'][arm] for r in records]
        metrics = starter.aggregate([{'relevant_count': r['relevant_count'], 'ndcg_at_10': m['ndcg_at_10']}
                                     for r, m in zip(records, outcomes)])
        if arm in ARMS:
            metrics.update(raw_required_tag_compliance=sum(m['raw_has_all_required_tags'] for m in outcomes),
                           raw_valid=sum(m['raw_valid'] for m in outcomes),
                           template_fallbacks=sum(m['template_fallback'] for m in outcomes),
                           failure_counts=dict(Counter(m['failure_kind'] for m in outcomes if m['failure_kind'])),
                           model_generate_seconds=sum(m['model_generate_seconds'] or 0 for m in outcomes),
                           generation_pipeline_seconds=sum(m['generation_pipeline_seconds'] for m in outcomes))
        methods[arm] = metrics
    pairs = [(r['methods']['qwen_require_two'], r['methods']['qwen_require_one']) for r in records]
    return {'methods': methods, 'paired_changes': {
        'effective_tag_set': sum(set(a['effective_profile']) != set(b['effective_profile']) for a, b in pairs),
        'top10_order': sum(a['top10'] != b['top10'] for a, b in pairs),
        'top10_membership': sum(set(a['top10']) != set(b['top10']) for a, b in pairs)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.parent != HERE or output.exists():
        parser.error('Output must be a fresh direct child of work/hw3')
    output.mkdir()
    command = shlex.join([sys.executable, *sys.orig_argv[1:]])
    (output / 'command.txt').write_text(command + '\n')
    manifest = {'status': 'started', 'command': command, 'cwd': str(Path.cwd()),
                'starter_commit': hw2.STARTER_COMMIT, 'pilot_sha256': hw2.digest_file(Path(__file__)),
                'hw2_implementation_sha256': hw2.digest_file(Path(hw2.__file__)),
                'model': hw2.MODEL, 'model_revision': hw2.REVISION, 'local_files_only': True,
                'decoding': {'do_sample': False, 'num_beams': 1, 'enable_thinking': False,
                             'max_new_tokens': hw2.MAX_NEW_TOKENS}, 'timings_seconds': {}}
    manifest_path = output / 'run_manifest.json'
    started = perf_counter()
    try:
        protocol, assets, chosen, tables, truth, pop, ranker = prepare()
        manifest.update(protocol_hash=hw2.PROTOCOL_HASH, cutoff=protocol['cutoff'],
                        end_exclusive=protocol['end_exclusive'], repeat_allowed=True,
                        eligible_assets=len(assets), source_sha256=protocol['source_sha256'],
                        selection='first three with >3 tags and first with <=3, emitted in frozen order',
                        cohort=[{'user_id': uid, 'protocol_position': protocol['users'].index(uid) + 1,
                                 'observed_tags': len(tables[uid])} for uid in chosen])
        timings = manifest['timings_seconds']
        timings['protocol_evidence_and_ranker_setup'] = perf_counter() - started
        load_started = perf_counter()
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
        manifest.update(snapshot=str(snapshot), backend={'device': str(param.device), 'dtype': str(param.dtype),
                        'attention': 'eager', 'platform': platform.platform(), 'python': platform.python_version(),
                        'torch': torch.__version__, 'transformers': transformers_version})
        timings['backend_import_and_load'] = perf_counter() - load_started
        hw2.write_json(manifest_path, manifest)
        records = []
        with (output / 'per_user.jsonl').open('x') as stream:
            for uid in chosen:
                table = tables[uid]
                template = hw2.validate_selection(hw2.template_select(table), table)
                methods = {'template': {'effective_profile': template,
                                        **score(template, ranker, pop, assets, truth[uid])}}
                for arm, count in ARMS.items():
                    required = template[:count]
                    result = generate(prompt_for(table, required), torch, tokenizer, model)
                    result.update(resolve_profile(result['raw_output'], table, template, required,
                                                  result['generation_error']))
                    methods[arm] = dict(result, required_tags=required,
                                        **score(result['effective_profile'], ranker, pop, assets, truth[uid]))
                record = {'user_id': uid, 'protocol_position': protocol['users'].index(uid) + 1,
                          'tag_table': table, 'relevant_count': len(truth[uid]),
                          'relevant_isins': sorted(truth[uid]), 'methods': methods}
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
                records.append(record)
                print(f"Completed {len(records)}/4 (protocol position {record['protocol_position']})", flush=True)
        results = summarize(records)
        hw2.write_json(output / 'metrics.json', dict(results, protocol_hash=hw2.PROTOCOL_HASH))
        manifest['status'] = ('completed_with_generation_errors' if any(
            m.get('failure_counts', {}).get('generation_error') for m in results['methods'].values()) else 'completed')
    except BaseException as exc:
        manifest.update(status='error', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['timings_seconds']['wall_before_final_manifest'] = perf_counter() - started
        hw2.write_json(manifest_path, manifest)
    return int(manifest['status'] != 'completed')


if __name__ == '__main__':
    raise SystemExit(main())
