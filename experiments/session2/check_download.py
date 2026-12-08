"""Record cache progress; verify cached model shard SHA-256 against pinned HF manifest."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import HfApi

from run import CONFIG, append, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('models/huggingface'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    info = HfApi().model_info(CONFIG['model'], revision=CONFIG['revision'], files_metadata=True)
    root = args.cache / 'models--Qwen--Qwen3-1.7B'
    rows = []
    for item in info.siblings:
        if not item.rfilename.endswith('.safetensors'):
            continue
        blob = root / 'blobs' / item.lfs.sha256
        partial = blob.with_suffix('.incomplete')
        row = {'filename': item.rfilename, 'expected_bytes': item.size,
               'expected_sha256': item.lfs.sha256, 'complete_blob_exists': blob.exists(),
               'partial_bytes': partial.stat().st_size if partial.exists() else None,
               'complete_bytes': blob.stat().st_size if blob.exists() else None}
        if args.verify:
            assert blob.exists() and blob.stat().st_size == item.size
            with blob.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == item.lfs.sha256
            row['sha256_verified'] = actual
        rows.append(row)
    evidence = {'unix_time': time.time(), 'revision': info.sha, 'shards': rows}
    assert info.sha == CONFIG['revision']
    append(args.output / 'download_progress.jsonl', evidence)
    if args.verify:
        save(args.output / 'weight_verification.json', evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
