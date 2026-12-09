import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


def _payloads():
    return {
        'mgsm': {
            'en': {'test': [{'question': 'What is 1+1?', 'answer': '2'}]}
        },
        'indommlu': {
            'en': {
                'test': {
                    'college_biology': [{
                        'question': 'Pick B',
                        'options': ['a', 'b', 'c', 'd'],
                        'answer': 'B',
                    }],
                    'college_chemistry': [],
                    'high_school_physics': [],
                }
            }
        },
        'xquad': {
            'en': {
                'test': [{
                    'id': 'x1',
                    'question': 'Capital?',
                    'answers': [{'text': 'Paris', 'answer_start': 0}],
                    'context': 'Paris is the capital.',
                    'title': 'T',
                    'lang': 'en',
                }]
            }
        },
        'crosssum': {
            'en': {
                'test': [{
                    'text': 'English document.',
                    'summary': 'same summary',
                    'lang': 'en',
                }]
            }
        },
        'wmt24': {
            'th': {
                'test': [{
                    'lp': 'en-th',
                    'domain': 'news',
                    'document_id': 'd1',
                    'segment_id': 1,
                    'is_bad_source': False,
                    'source': 'Source sentence.',
                    'target': 'Ang pagsubok.',
                    'original_target': 'Ang pagsubok.',
                }]
            }
        },
    }


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    requests = []
    call_ids = []

    def do_POST(self):
        length = int(self.headers['Content-Length'])
        body = json.loads(self.rfile.read(length))
        self.requests.append(body)
        self.call_ids.append(
            self.headers.get('x-compassistant-judge-call-id'))
        prompt = body['messages'][0]['content']
        if 'math reasoning problems' in prompt:
            content = 'The final answer is <answer>2</answer>'
        elif 'scientific reasoning problems' in prompt:
            content = '<answer>B</answer>'
        elif 'question answering problems' in prompt:
            content = '<answer>Paris</answer>'
        elif 'text summarization' in prompt:
            content = '<Target_Summary>same summary</Target_Summary>'
        elif 'Southeast Asia language translator' in prompt:
            content = 'Ang pagsubok.'
        else:
            content = 'unexpected prompt'
        message = {'role': 'assistant', 'content': content}
        if 'Southeast Asia language translator' in prompt:
            message['reasoning_content'] = (
                'hidden reasoning\n\n<DeepSEA_NATIVE_REASONING_BOUNDARY>\n\n'
                '<answer>7</answer>')
        response = {
            'id': 'mock',
            'object': 'chat.completion',
            'created': 0,
            'model': body['model'],
            'choices': [{
                'index': 0,
                'message': message,
                'finish_reason': 'stop',
            }],
            'usage': {
                'prompt_tokens': 1,
                'completion_tokens': 1,
                'total_tokens': 2,
            },
        }
        encoded = json.dumps(response).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        return


def _write_synthetic_inputs(tmp_path):
    payloads = _payloads()
    items = []
    for task, payload in payloads.items():
        path = tmp_path / f'{task}.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        items.append({
            'id': f'deepsea-{task}',
            'path': str(path),
        })
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'items': items}), encoding='utf-8')
    return manifest


def _run(command, cwd, env, timeout=600):
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f'command failed: {command}\nstdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}')
    return completed


@pytest.mark.timeout(900)
def test_deepsea_native_runner_two_model_environments(tmp_path):
    repository = Path(__file__).resolve().parents[2]
    manifest = _write_synthetic_inputs(tmp_path)
    selected_ids = [
        'mgsm/en/00000',
        'indommlu/en/college_biology/00000',
        'xquad/en/00000',
        'crosssum/en/00000',
        'wmt24/th/00000',
    ]
    subset = tmp_path / 'subset.json'
    subset.write_text(json.dumps({'selected_ids': selected_ids}),
                      encoding='utf-8')
    base_env = dict(os.environ)
    base_env.update({
        'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
        'COMPASSISTANT_ALIGNMENT_SUBSET': str(subset),
        'DEEPSEA_VALIDATE': '0',
    })
    self_ids = selected_ids

    handler = _MockOpenAIHandler
    handler.requests = []
    handler.call_ids = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    reports = []
    try:
        for model in ('model-a', 'gpt-5-deepsea-test'):
            run_dir = tmp_path / f'run-{model}'
            run_dir.mkdir()
            report_path = tmp_path / f'{model}-report.json'
            sample_path = tmp_path / f'{model}-samples.json'
            env = dict(base_env)
            env.update({
                'COMPASSISTANT_REPRODUCTION_MODE': 'execute',
                'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST': str(subset),
                'COMPASSISTANT_ALIGNMENT_OUTPUT': str(report_path),
                'COMPASSISTANT_SAMPLE_RESULTS': str(sample_path),
                'COMPASSISTANT_RUN_DIR': str(run_dir),
                'REPRODUCTION_PROTOCOL': 'openai-chat',
                'REPRODUCTION_API_BASE':
                f'http://127.0.0.1:{port}/v1',
                'REPRODUCTION_MODEL': model,
                'REPRODUCTION_API_KEY': f'key-{model}',
                'REPRODUCTION_REQUEST_KWARGS':
                '{"stream": false, "operator_null": null, "flag": true}',
                'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS': '60',
            })
            _run([sys.executable, '-m', 'deepsea_benchmark.run'],
                 repository, env)
            reports.append(json.loads(report_path.read_text(encoding='utf-8')))
            samples = json.loads(sample_path.read_text(encoding='utf-8'))
            assert [item['sample_id'] for item in samples['items']] == self_ids
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    for report in reports:
        assert report['sample_ids'] == self_ids
        assert report['evidence'] == {
            'sample_count': 5,
            'prediction_count': 5,
        }
        assert set(report['metrics']) == {
            'mgsm', 'indommlu', 'xquad', 'crosssum', 'wmt24'
        }
        for task_metrics in report['metrics'].values():
            assert all(value == 100.0 for value in task_metrics.values())
        assert all(item['score'] == 100.0
                   for item in report['sample_results'])
        assert all(item['prediction'] for item in report['sample_results'])
        assert all('hidden reasoning' not in item['prediction']
                   for item in report['sample_results'])
        assert all(
            '<DeepSEA_NATIVE_REASONING_BOUNDARY>' not in item['prediction']
            for item in report['sample_results'])
    assert reports[0]['metrics'] == reports[1]['metrics']
    assert len(handler.requests) == 10
    assert len(handler.call_ids) == 10
    assert set(handler.call_ids) == {
        f'deepsea:{sample_id}:round0:subcall0' for sample_id in self_ids
    }
    assert {request['model'] for request in handler.requests} == {
        'model-a', 'gpt-5-deepsea-test'
    }
    reasoning_requests = [
        request for request in handler.requests
        if request['model'] == 'gpt-5-deepsea-test'
    ]
    assert reasoning_requests
    assert all('max_completion_tokens' in request
               for request in reasoning_requests)
    for request in handler.requests:
        assert request['temperature'] == 0.0
        assert len(request['messages']) == 1
        assert request['messages'][0]['role'] == 'user'
        assert 'operator_null' not in request
        assert 'flag' not in request
