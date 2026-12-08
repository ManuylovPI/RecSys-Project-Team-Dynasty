"""Acquire the exact unchanged teaching files; no dataset is downloaded."""
import argparse
import hashlib
import subprocess
from pathlib import Path

REVISION = 'ca48f69d9ad808cfecc9086b7696ae6705eeb969'
SOURCE = 'https://github.com/anastasia-zaporozhets-a/RecSys-LLMs.git'
FILES = ('starter.py', 'extensions.py', 'test_starter.py', 'README.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-repo', type=Path, required=True)
    parser.add_argument('--destination', type=Path, default=Path('.local/course-starter'))
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        blob = subprocess.check_output(['git', '-C', str(args.source_repo), 'show',
                                        f'{REVISION}:project/far-trans/{name}'])
        (args.destination / name).write_bytes(blob)
        print(name, hashlib.sha256(blob).hexdigest())


if __name__ == '__main__':
    main()
