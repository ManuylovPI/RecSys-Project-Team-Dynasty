#!/usr/bin/env python3
"""Launch and time one unmodified course Encoder process."""

import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pilot
from pilot import hw2


def main():
    root = pilot.WORK.parent
    if Path.cwd() != root:
        raise ValueError(f'Run from {root}')
    env = os.environ | dict(PYTHONHASHSEED='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    settings = {key: env[key] for key in ('PYTHONHASHSEED', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    protocol = hw2.verify_inputs(pilot.COURSE, pilot.DATA, pilot.BASELINE / 'protocol.json')
    probe = json.loads((pilot.HERE / 'course-encoder-probe/probe_results.json').read_text())
    snapshot = Path(probe['checkpoint_snapshot'])
    if (probe['status'] != 'completed' or probe['protocol_hash'] != hw2.PROTOCOL_HASH
            or probe['generator_metadata']['device'] != 'cpu'
            or probe['generator_metadata']['dtype'] != 'torch.float32'
            or snapshot.name != hw2.REVISION or not snapshot.is_dir()):
        raise ValueError('Successful pinned CPU probe is required')
    output = pilot.HERE / 'course-encoder-full'
    argv = [sys.executable, '-B', '-u', str((pilot.COURSE / 'project/far-trans-llm/encoder.py').relative_to(root)),
            '--data-dir', str(pilot.DATA.relative_to(root)), '--output-dir', str(output.relative_to(root)),
            '--cutoff', protocol['cutoff'], '--horizon-days', '30', '--max-users', '100',
            '--candidate-count', '50', '--model', str(snapshot), '--device', 'cpu', '--on-invalid', 'fallback']
    output.mkdir(exist_ok=False)
    command = ' '.join(f'{key}={value}' for key, value in settings.items()) + ' ' + shlex.join(argv)
    (output / 'command.txt').write_text(command + '\n', encoding='utf-8')
    state = dict(status='starting', command=command, argv=argv, cwd=str(root), env=settings,
                 protocol_hash=hw2.PROTOCOL_HASH, fresh_generation_cache=True)
    status_path = output / 'process.json'
    with (output / 'run.log').open('x', encoding='utf-8', buffering=1) as log:
        log.write(f'{command}\n')
        started = perf_counter()
        state['started_at_utc'] = datetime.now(timezone.utc).isoformat()
        try:
            with subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT) as encoder:
                state.update(status='running', pid=encoder.pid)
                hw2.write_json(status_path, state)
                state['exit_code'] = encoder.wait()
            state['status'] = 'completed' if state['exit_code'] == 0 else 'error'
        finally:
            state['encoder_wall_seconds'] = perf_counter() - started
            state['ended_at_utc'] = datetime.now(timezone.utc).isoformat()
            log.write(f"status={state['status']} exit_code={state.get('exit_code')} "
                      f"wall_seconds={state['encoder_wall_seconds']:.6f}\n")
            hw2.write_json(status_path, state)
    if state['status'] == 'completed':
        # Audit separately from the measured stock process.
        from audit_course_encoder import audit
        audit(output)
    return state.get('exit_code', 1)


if __name__ == '__main__':
    raise SystemExit(main())
