"""Run the frozen nonlinear-narrative benchmark through OpenCompass.

The public command is intentionally small: ``preflight`` inspects the native
loader without issuing model requests, while ``smoke`` and ``execute`` invoke
the framework's normal ``run.py`` entrypoint and let the configured dataset,
model, inferencer, evaluator, and judge execute the benchmark.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


TARGET_DIR = Path(__file__).resolve().parents[1]
if str(TARGET_DIR) not in sys.path:
    sys.path.insert(0, str(TARGET_DIR))
CONFIG = TARGET_DIR / 'opencompass/configs/datasets/nonlinear_narrative/nonlinear_narrative_gen.py'


def _preflight() -> int:
    from opencompass.datasets.nonlinear_narrative import (
        DATASET_ID,
        NonlinearNarrativeDataset,
    )

    hidden = (
        'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST',
        'COMPASSISTANT_ALIGNMENT_SUBSET',
        'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT',
    )
    saved = {key: os.environ.pop(key) for key in hidden if key in os.environ}
    try:
        dataset = NonlinearNarrativeDataset.load(
            os.environ.get('COMPASSISTANT_DATASET_MANIFEST', ''))
    finally:
        os.environ.update(saved)
    sample_ids = sorted(dataset['sample_id'])
    requested = [
        item.strip() for item in
        os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '').split(',')
        if item.strip()
    ]
    payload = {
        'status': 'ready',
        'result_ids': requested,
        'evaluation_scope': {
            'dataset_ids': [DATASET_ID],
            'sample_ids': sample_ids,
        },
        'expected_evidence': {
            'sample_count': len(sample_ids),
            'prediction_count': len(sample_ids),
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _execute() -> int:
    output = os.environ.get('COMPASSISTANT_ALIGNMENT_OUTPUT', '')
    sample_output = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS', '')
    for path in (output, sample_output):
        if path and Path(path).exists():
            Path(path).unlink()
    command = [sys.executable, str(TARGET_DIR / 'run.py'), str(CONFIG)]
    completed = subprocess.run(command, cwd=TARGET_DIR, env=os.environ.copy())
    if completed.returncode:
        return completed.returncode
    if output:
        report_path = Path(output)
        if not report_path.is_file():
            print(f'expected benchmark report was not written: {output}',
                  file=sys.stderr)
            return 2
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
        except Exception as error:
            print(f'invalid benchmark report: {error}', file=sys.stderr)
            return 2
        if not report.get('sample_ids') or not report.get('metrics'):
            print('benchmark report has no samples or metrics', file=sys.stderr)
            return 2
    return 0


def main() -> int:
    mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute').lower()
    if mode == 'preflight':
        return _preflight()
    if mode in {'smoke', 'execute'}:
        return _execute()
    print(f'unsupported reproduction mode: {mode}', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())

