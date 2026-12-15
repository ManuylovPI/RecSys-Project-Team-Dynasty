"""Generate the frozen 433-user Qwen submission and matched control without labels."""

import argparse
import csv
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
METHOD = 'dynasty_qwen_require_two'
CONTROL = 'dynasty_matched_tag_template'
ARCHIVE_HASH = '2fa82442a28661377ad5742e029357fd8d8e0a9f16c1f9a33f0ec1283a53e43b'
PROTOCOL_HASH = '6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9'
PROTOCOL_ID = 'far-trans-gsb-fkn-final-433-v1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def load_inputs(args):
    with ZipFile(args.archive) as archive:
        paths = ('protocol.json', 'users.txt', 'far_trans_starter/starter.py')
        archived = {path: archive.read(f'{args.package.name}/{path}') for path in paths}
    require(all((args.package / p).read_bytes() == value for p, value in archived.items()),
            'Extracted ranking inputs do not match the archive')
    protocol = json.loads(archived['protocol.json'])
    require(sha(args.archive) == ARCHIVE_HASH and sha(args.package/'protocol.json') == PROTOCOL_HASH,
            'Use the verified official 433-user v2 package')
    require(protocol['protocol_id'] == PROTOCOL_ID and protocol['k'] == 10
            and protocol['repeat_allowed'] is True, 'Unexpected ranking protocol')
    require(sha(args.package/'users.txt') == protocol['users_sha256'], 'User checksum mismatch')
    require(all(sha(args.data / name) == digest for name, digest in protocol['source_sha256'].items()),
            'FAR-Trans release checksum mismatch')
    users = archived['users.txt'].decode().splitlines()
    require(len(users) == len(set(users)) == protocol['users'] == 433, 'Invalid official user list')
    sys.path[:0] = [str(args.package/'far_trans_starter'), str(ROOT/'hw2'), str(ROOT/'hw3')]
    starter = importlib.import_module('starter')
    hw2 = importlib.import_module('encoder_pilot')
    pilot = importlib.import_module('pilot')
    cutoff = protocol['cutoff']
    assets = starter.latest_before(args.data/'asset_information.csv', 'ISIN', cutoff)
    priced = {r['ISIN'] for r in starter.rows(args.data/'close_prices.csv')
              if r['timestamp'][:10] < cutoff and float(r['closePrice']) > 0}
    assets = {isin: assets[isin] for isin in sorted(assets.keys() & priced)}
    require(len(assets) == protocol['eligible_assets'] == 785, 'Eligible universe mismatch')
    profiles = starter.latest_before(args.data/'customer_information.csv', 'customerID', cutoff)
    require(set(users) <= profiles.keys(), 'Missing pre-cutoff user metadata')
    events = starter.scan_recent_events(args.data, cutoff, assets)
    history = {u: Counter(isin for _, isin, kind in rows if kind == 'Buy')
               for u, rows in events.items()}
    require(all(history.get(u) for u in users), 'Missing pre-cutoff Buy history')
    tags = {isin: hw2.asset_tags(value, normalized=True) for isin, value in assets.items()}
    tables = {u: hw2.build_table(events[u], tags, history[u]) for u in users}
    pop = starter.order(starter.popularity_scores(history, assets))[:10]
    return starter, hw2, pilot, protocol, users, assets, tables, hw2.TagTfidf(tags), pop


def backend(hw2, device, threads):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    if device == 'mps':
        require(torch.backends.mps.is_available(), 'Apple MPS unavailable; use --device cpu')
    else:
        torch.set_num_threads(threads)
    snapshot = Path(snapshot_download(hw2.MODEL, revision=hw2.REVISION, local_files_only=True))
    require(snapshot.name == hw2.REVISION, 'Unexpected model revision')
    dtype = torch.float16 if device == 'mps' else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=dtype, attn_implementation='eager', use_safetensors=True,
        local_files_only=True, trust_remote_code=False).to(device).eval()
    settings = {'name': hw2.MODEL, 'revision': hw2.REVISION,
                'parameters': sum(p.numel() for p in model.parameters()),
                'device': device, 'dtype': str(dtype), 'attention': 'eager',
                'cpu_threads': threads if device == 'cpu' else None,
                'python': platform.python_version(), 'platform': platform.platform(),
                'torch': torch.__version__, 'transformers': transformers_version,
                'thinking': False, 'sampling': False, 'max_new_tokens': hw2.MAX_NEW_TOKENS}
    require(settings['parameters'] < 8_000_000_000, 'Course parameter limit exceeded')
    return torch, tokenizer, model, settings


def cpu_generate(prompt, torch, tokenizer, model, max_new_tokens):
    rendered = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(rendered, return_tensors='pt', add_special_tokens=False)
    n = inputs['input_ids'].shape[1]
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, num_beams=1,
                                max_new_tokens=max_new_tokens,
                                temperature=None, top_p=None, top_k=None)
    tokens = output[0, n:].tolist()
    return {'raw_output': tokenizer.decode(tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False),
            'generation_error': None, 'input_tokens': n, 'output_tokens': len(tokens)}


def write_predictions(path, method, records, key):
    with path.open('x', encoding='utf-8', newline='') as stream:
        csv_file = csv.writer(stream, lineterminator='\n')
        csv_file.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for record in records:
            csv_file.writerows((method, record['user_id'], rank, isin)
                               for rank, isin in enumerate(record[key], 1))
    path.chmod(0o444)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'package', 'data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', choices=('mps', 'cpu'), required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    require(args.threads > 0, 'Use a positive CPU thread count')
    started = perf_counter()
    starter, hw2, pilot, protocol, users, assets, tables, ranker, pop = load_inputs(args)
    setup_seconds = perf_counter() - started
    loading = perf_counter()
    torch, tokenizer, model, settings = backend(hw2, args.device, args.threads)
    loading_seconds = perf_counter() - loading
    print(json.dumps(settings), flush=True)
    fingerprint = {'method': METHOD, 'archive_sha256': ARCHIVE_HASH,
                   'protocol_sha256': PROTOCOL_HASH, 'users_sha256': protocol['users_sha256'],
                   'source_sha256': protocol['source_sha256'], 'cutoff': protocol['cutoff'],
                   'users': len(users), 'assets': len(assets), 'model': settings,
                   'runner_sha256': sha(Path(__file__)),
                   'method_freeze_sha256': sha(Path(__file__).with_name('METHOD_FREEZE.md')),
                   'hw2_sha256': sha(Path(hw2.__file__)), 'pilot_sha256': sha(Path(pilot.__file__))}
    run = args.output
    config_path, log_path = run/'config.json', run/'per_user.jsonl'
    submission, control = run/'predictions.csv', run/'matched_template.csv'
    if args.resume:
        require(json.loads(config_path.read_text()) == fingerprint, 'Run settings changed')
        records = [json.loads(line) for line in log_path.read_text().splitlines()]
        require([row['user_id'] for row in records] == users[:len(records)], 'Resume order mismatch')
        require(not submission.exists() and not control.exists(), 'Predictions already written')
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(config_path, fingerprint)
        records = []
    invocations = run/'commands.jsonl'
    with invocations.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'argv': sys.argv, 'preparation_seconds': setup_seconds,
                                 'model_load_seconds': loading_seconds}) + '\n')

    inferring = perf_counter()
    with log_path.open('a', encoding='utf-8') as stream:
        for index, user in enumerate(users[len(records):], start=len(records)+1):
            t = perf_counter()
            table = tables[user]
            template = hw2.template_select(table)
            required = template[:2]
            prompt = pilot.prompt_for(table, required)
            generated = (pilot.generate(prompt, torch, tokenizer, model) if args.device == 'mps'
                         else cpu_generate(prompt, torch, tokenizer, model, hw2.MAX_NEW_TOKENS))
            checked = pilot.resolve_profile(generated['raw_output'], table, template, required,
                                            generated['generation_error'])
            # A device or runtime fault requires a retry of the same frozen run.
            require(not generated['generation_error'], generated['generation_error'])
            ranking = starter.validate_ranking(ranker.top10(checked['effective_profile'], pop, starter), assets)
            template_ranking = starter.validate_ranking(ranker.top10(template, pop, starter), assets)
            record = {'user_id': user, 'required_tags': required, 'template_profile': template,
                      'raw_output': generated['raw_output'], **checked, 'top10': ranking,
                      'template_top10': template_ranking, 'elapsed_seconds': perf_counter()-t}
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            records.append(record)
            if index == 1 or index % 20 == 0 or index == len(users):
                print(f'{index}/{len(users)} users; last {record["elapsed_seconds"]:.2f} s', flush=True)
    require(len(records) == len(users), 'Incomplete ranking run')
    write_predictions(submission, METHOD, records, 'top10')
    write_predictions(control, CONTROL, records, 'template_top10')
    fallback = Counter(row['failure_kind'] for row in records if row['template_fallback'])
    manifest = {**fingerprint, 'predictions_sha256': sha(submission),
                'matched_template_sha256': sha(control), 'rows': len(users)*10,
                'attempted_generations': len(records), 'valid_outputs': len(records)-sum(fallback.values()),
                'fallbacks': dict(fallback), 'template_fallbacks': sum(fallback.values()),
                'popularity_fallbacks': sum(not row['effective_profile'] for row in records),
                'top10_changed_from_template': sum(row['top10'] != row['template_top10'] for row in records),
                'preparation_seconds': setup_seconds, 'model_load_seconds': loading_seconds,
                'sum_per_user_seconds': sum(row['elapsed_seconds'] for row in records),
                'this_process_loop_seconds': perf_counter() - inferring}
    write_json(run/'run_manifest.json', manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
