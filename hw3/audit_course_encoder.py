#!/usr/bin/env python3
"""Verify a completed stock Encoder run against the frozen HW2 protocol."""

import csv
import json
from collections import defaultdict
from datetime import date

import pilot
from pilot import hw2, starter


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(output):
    protocol = hw2.verify_inputs(pilot.COURSE, pilot.DATA, pilot.BASELINE / 'protocol.json')
    state = load_json(output / 'process.json')
    manifest = load_json(output / 'run_manifest.json')
    probe = load_json(pilot.HERE / 'course-encoder-probe/probe_results.json')
    require(state['status'] == 'completed' and state['exit_code'] == 0
            and state['protocol_hash'] == hw2.PROTOCOL_HASH, 'Stock process did not finish successfully')
    runtime = manifest['runtime']
    require(runtime['device'] == 'cpu' and runtime['dtype'] == 'torch.float32'
            and runtime['resolved_revision'] == hw2.REVISION and runtime['model'] == probe['checkpoint_snapshot'],
            'Unexpected model or backend')
    users = protocol['users']
    cutoff, end = protocol['cutoff'], protocol['end_exclusive']
    days = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    assets, profiles, history, truth, actual_end, _ = starter.load_data(pilot.DATA, cutoff, days)
    require(manifest['users'] == users == starter.select_users(profiles, history, 'warm', 100, None)
            and len(users) == len(set(users)) == 100 and sorted(assets) == protocol['eligible_assets']
            and manifest['cutoff'] == cutoff and manifest['end_exclusive'] == actual_end == end and days == 30
            and manifest['candidate_count'] == protocol['candidate_count'] == 50
            and manifest['repeat_allowed'] and not protocol['exclude_seen']
            and manifest['data_sha256'] == protocol['source_sha256'], 'Course manifest does not match frozen protocol')
    relevant = {uid: truth.get(uid, set()) & assets.keys() for uid in users}
    require(sum(bool(v) for v in relevant.values()) == 11, 'Expected 11 users with eligible future buys')

    prompts = read_lines(output / 'encoder_prompts.jsonl')
    generations = read_lines(output / 'generations.jsonl')
    require([p['asset_id'] for p in prompts] == sorted(assets) and len(prompts) == len(generations)
            == runtime['asset_count'] == 767, 'Incomplete asset generation')
    probe_prompts = read_lines(pilot.HERE / 'course-encoder-probe/encoder_prompts.jsonl')
    require(prompts == probe_prompts, 'Course prompts differ from the timing probe export')
    seen = set()
    invalid = []
    for p, r in zip(prompts, generations):
        require(r['prompt'] == p['prompt'] and r['max_new_tokens'] == 160
                and r['cache_hit'] == (r['cache_key'] in seen), 'Generation log/cache order disagrees with prompts')
        seen.add(r['cache_key'])
        text = r['response']['text'].strip()
        if not 1 <= len(text.split()) <= 40:
            invalid.append({'asset_id': p['asset_id'], 'error': 'Paraphrase must contain 1–40 words',
                            'response': text, 'fallback': True})
    cache_entries = {p.stem for p in (output / 'generation_cache').glob('*.json')}
    require(seen == cache_entries and len(seen) == runtime['new_calls'] == len({p['prompt'] for p in prompts})
            == probe['unique_prompt_count'] and len(prompts) - len(seen) == runtime['cache_hits'],
            'Generation or cache counts do not match')
    require(invalid == manifest['failures'] and runtime['invalid_policy'] == 'fallback', 'Invalid outputs disagree')
    failures_path = output / 'encoder_failures.jsonl'
    require(invalid == (read_lines(failures_path) if failures_path.exists() else []), 'Failure log disagrees')

    verified_baselines = hw2.verify_baseline(pilot.BASELINE, protocol, relevant, starter)
    archived = load_json(pilot.ARCHIVE / 'run_manifest.json')
    require(all(hw2.digest_file(pilot.BASELINE / n) == h for n, h in archived['baseline_artifact_sha256'].items()),
            'HW2 baseline artifacts differ from archived checksums')
    methods = ('llmrec_encoder', 'original_text_cbf')
    rankings = defaultdict(list)
    with (output / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['method'] in methods:
                ranking = rankings[r['method'], r['user_id']]
                require(int(r['rank']) == len(ranking) + 1, 'Nonsequential prediction ranks')
                ranking.append(r['ISIN'])
    require(set(rankings) == {(m, u) for m in methods for u in users}, 'Prediction coverage differs')
    scores = load_json(output / 'metrics.json')
    per_user = load_json(output / 'per_user.json')
    for method in methods:
        rows = [r for r in per_user if r['method'] == method]
        require([r['user_id'] for r in rows] == users, 'Course per-user order differs')
        for record in rows:
            uid = record['user_id']
            ranking = starter.validate_ranking(rankings[method, uid], assets)
            require(record['ndcg_at_10'] == starter.ndcg10(ranking, relevant[uid])
                    and record['relevant_count'] == len(relevant[uid]), 'Per-user score or truth does not match')
        require(starter.aggregate(rows) == scores[method], 'Course metrics do not match recomputed values')

    timings = dict(stock_prompt_preparation_seconds=runtime['preparation_seconds'],
                   checkpoint_and_backend_load_seconds=runtime['backend_load_seconds'],
                   generation_and_cache_seconds=runtime['inference_seconds'],
                   unique_model_generation_seconds=sum(r['response']['seconds'] for r in generations if not r['cache_hit']),
                   tfidf_feature_seconds=runtime['feature_seconds'], ranking_seconds=runtime['scoring_seconds'],
                   total_wall_seconds=state['encoder_wall_seconds'])
    timings['other_wall_seconds'] = timings['total_wall_seconds'] - sum(
        timings[key] for key in ('stock_prompt_preparation_seconds', 'checkpoint_and_backend_load_seconds',
                                 'generation_and_cache_seconds', 'tfidf_feature_seconds', 'ranking_seconds'))
    hw2.write_json(output / 'verified_results.json', dict(
        status='verified', starter_commit=hw2.STARTER_COMMIT, protocol_hash=hw2.PROTOCOL_HASH,
        cutoff=cutoff, end_exclusive=end, users=len(users), nonempty_truth_users=11, eligible_assets=len(assets),
        source_sha256=manifest['data_sha256'], repeat_allowed=True, model_revision=runtime['resolved_revision'],
        ordered_cohort_verified=True, completed_assets=len(generations), unique_generations=len(seen),
        cache_hits=runtime['cache_hits'], invalid_outputs=len(invalid), fallbacks=len(invalid),
        timings_seconds=timings, other_wall_scope='Includes startup, input preparation before stock timers, and final evaluation/output',
        course_metrics={m: scores[m] for m in methods}, classical_baseline_metrics=verified_baselines,
        classical_baseline_source=str((pilot.BASELINE / 'metrics.json').relative_to(pilot.WORK.parent))))


if __name__ == '__main__':
    audit(pilot.HERE / 'course-encoder-full')
