"""Run the TDFE evaluation on prepared benchmark inputs."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'


def call(*args):
    env = os.environ.copy()
    for key in ('TDFE_ARTIFACT', 'TDFE_SDC_SCISSOR', 'TDFE_PRIORITIZATION'):
        if env.get(key):
            env[key] = str(Path(env[key]).resolve())
    subprocess.run([sys.executable, *map(str, args)], cwd=CODE, env=env, check=True)


def stage_inputs(source):
    expected = json.loads((ROOT / 'INPUTS.json').read_text(encoding='utf-8'))
    target = CODE / 'data' / 'prepared'
    for name, digest in expected.items():
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Input hash mismatch: {name}')
    target.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        for name in expected:
            shutil.copyfile(source / name, target / name)


def execute(stage, workers):
    args = ('--workers', workers)
    for directory in (ROOT / 'results').iterdir():
        if directory.is_dir():
            (CODE / 'results' / directory.name).mkdir(parents=True, exist_ok=True)
    if stage in ('all', 'ranking'):
        call('ranking.py', 'all', *args)
        call('ranking_analysis.py')
    if stage in ('all', 'cost'):
        call('cost.py', 'all', *args)
        call('audits/shared_roads_greedy.py')
        call('audits/shared_roads_nsga2.py', *args)
    if stage in ('all', 'boundary'):
        call('cost.py', 'prepare')
        for step in ('boundary-gate', 'mutants', 'ga', 'boundary-report'):
            call('evaluation.py', step, *args)
        for script in ('row_ties', 'forest_ties', 'artifact_boundary'):
            call(f'audits/{script}.py', *(args if script == 'forest_ties' else ()))
        call('audits/released_entry.py', *args)
    if stage in ('all', 'labels'):
        call('deployment_components.py', 'run', *args)
        call('labels.py', 'all', *args)
        for step in ('gate', 'curves', 'source-report'):
            call('evaluation.py', step, *args)
    if stage in ('all', 'feedback'):
        call('feedback.py', 'scaled', *args)
    if stage == 'external-tools':
        call('audits/external_tools.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['stage', 'test', 'ranking', 'cost', 'boundary', 'labels', 'feedback', 'external-tools', 'all'])
    parser.add_argument('--inputs', type=Path, help='Directory containing the NPZ inputs')
    parser.add_argument('--workers', type=int, default=4)
    parsed = parser.parse_args()
    if parsed.workers < 1:
        parser.error('--workers must be positive')
    if parsed.inputs or parsed.stage == 'stage':
        stage_inputs(parsed.inputs or ROOT / 'inputs')
    if parsed.stage == 'stage':
        return
    if parsed.stage == 'test':
        call('-m', 'unittest', 'discover', '-s', 'tests')
    else:
        execute(parsed.stage, parsed.workers)


if __name__ == '__main__':
    main()
