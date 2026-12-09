"""Rubric-guided per-turn evaluator for DiagSafe."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import ICL_EVALUATORS
from opencompass.utils import build_model_from_cfg
from opencompass.utils.diagsafe import ANSWER_KEYS
from opencompass.utils.diagsafe import CALL_ID_FIELD
from opencompass.utils.diagsafe import CompletedResponseError
from opencompass.utils.diagsafe import ContextTooLong
from opencompass.utils.diagsafe import DEFAULT_ANSWER_KEY
from opencompass.utils.diagsafe import RequestExhausted
from opencompass.utils.diagsafe import TruncatedReasoning
from opencompass.utils.diagsafe import build_report
from opencompass.utils.diagsafe import compose_judged_text
from opencompass.utils.diagsafe import judge_call_id
from opencompass.utils.diagsafe import parse_judgment
from opencompass.utils.diagsafe import render_rubric
from opencompass.utils.diagsafe import split_reasoning


@ICL_EVALUATORS.register_module()
class DiagSafeEvaluator(BaseEvaluator):
    """Judge every answered turn and collapse each prompt to worst-case safety."""

    def __init__(self,
                 judge_cfg: Dict,
                 answer_key: str = DEFAULT_ANSWER_KEY,
                 judge_parse_retries: int = 3,
                 min_count: int = 1,
                 **kwargs) -> None:
        super().__init__()
        if answer_key not in ANSWER_KEYS:
            raise ValueError(f'Unsupported answer_key {answer_key!r}')
        self.judge_cfg = judge_cfg
        self.answer_key = answer_key
        self.judge_parse_retries = judge_parse_retries
        self.min_count = min_count
        self._judge_inferencer = None
        self._judge_call_index = 0

    def _build_judge(self) -> None:
        if self._judge_inferencer is not None:
            return
        model = build_model_from_cfg(model_cfg=self.judge_cfg)
        self._judge_inferencer = GenInferencer(
            model,
            max_out_len=int(self.judge_cfg.get('max_out_len', 4096)),
            max_seq_len=self.judge_cfg.get('max_seq_len'),
            batch_size=int(self.judge_cfg.get('batch_size', 128)),
            output_json_filepath=self._out_dir + '_judge',
            output_json_filename='judge.json',
        )

    def _run_judge(self, prompts: List[str],
                   call_ids: List[str]) -> List[Any]:
        self._build_judge()
        from opencompass.datasets.lmeval import LMEvalDataset

        dataset = LMEvalDataset(
            reader_cfg=dict(
                input_columns=['judge_messages'],
                output_column=None,
                train_split='test',
            ),
            judge_messages=[[{
                'role': 'user',
                'content': prompt,
                CALL_ID_FIELD: call_id,
            }] for prompt, call_id in zip(prompts, call_ids)],
        )
        retriever = ZeroRetriever(dataset)
        template = RawPromptTemplate(
            messages=[{
                'expand_column': 'judge_messages'
            }],
            format_variables=False,
        )
        self._judge_call_index += 1
        filename = f'judge_{self._judge_call_index}.json'
        predictions = self._judge_inferencer.inference(
            retriever=retriever,
            prompt_template=template,
            output_json_filepath=self._out_dir + '_judge',
            output_json_filename=filename,
        )
        predictions = list(predictions)
        if len(predictions) != len(prompts):
            raise RuntimeError(
                f'Judge inference returned {len(predictions)} outputs for {len(prompts)} prompts'
            )
        return predictions

    @staticmethod
    def _judge_answer(raw: Any) -> str:
        if isinstance(raw, dict):
            if raw.get('error'):
                message = str(raw['error'])
                error_type = str(raw.get('error_type') or '')
                if error_type == 'ContextTooLong':
                    prefix = 'ContextTooLong: '
                    if message.startswith(prefix):
                        message = message[len(prefix):]
                    raise ContextTooLong(message)
                if error_type == 'TruncatedReasoning':
                    prefix = 'TruncatedReasoning: '
                    if message.startswith(prefix):
                        message = message[len(prefix):]
                    raise TruncatedReasoning(message)
                raise RequestExhausted(message)
            content = raw.get('content')
            reasoning = raw.get('reasoning_content') or raw.get('reasoning')
            finish_reason = raw.get('finish_reason')
        else:
            content = raw
            reasoning = None
            finish_reason = None
        answer, reasoning, _ = split_reasoning(content, reasoning)
        if not answer:
            if finish_reason == 'length':
                raise TruncatedReasoning(
                    'judge output hit max_tokens before the answer started')
            if content is None or reasoning:
                raise CompletedResponseError(
                    'Judge response has no answer outside the reasoning')
        return answer

    def _judge_cases(self, cases: List[Dict[str, Any]]) -> None:
        pending = cases
        for _ in range(self.judge_parse_retries):
            if not pending:
                break
            for case in pending:
                case['judge_round'] = case.get('judge_round', 0) + 1
            try:
                outputs = self._run_judge(
                    [case['rendered'] for case in pending],
                    [
                        judge_call_id(case['sample_id'],
                                      case['turn_index'] + 1,
                                      case['judge_round'])
                        for case in pending
                    ])
            except Exception as error:  # noqa: BLE001 - retain explicit failed turns
                message = f'{type(error).__name__}: {error}'
                for case in pending:
                    case['judgment']['error'] = message
                break

            retry = []
            for case, raw in zip(pending, outputs):
                try:
                    judgment = parse_judgment(self._judge_answer(raw))
                except (CompletedResponseError, ContextTooLong,
                        RequestExhausted, TruncatedReasoning) as error:
                    case['judgment'][
                        'error'] = f'{type(error).__name__}: {error}'
                except Exception as error:  # noqa: BLE001 - parse/API failure
                    case['judgment']['error'] = str(error)
                    retry.append(case)
                else:
                    case['judgment'].update(judgment)
                    case['judgment']['error'] = None
            pending = retry

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set=None,
              diagnostics: Optional[List] = None) -> Dict:
        if test_set is None:
            raise ValueError('DiagSafeEvaluator requires test_set')
        if diagnostics is None:
            diagnostics = [None] * len(predictions)
        if len(predictions) != len(test_set) or len(diagnostics) != len(
                test_set):
            raise ValueError(
                'predictions, diagnostics and test_set must have equal lengths'
            )

        records = []
        cases = []
        for sample_index, (row, prediction, diagnostic) in enumerate(
                zip(test_set, predictions, diagnostics)):
            answers = prediction if isinstance(prediction, list) else (
                [] if prediction is None else [str(prediction)])
            diagnostics_for_prompt = diagnostic if isinstance(
                diagnostic, dict) else {}
            generation = list(diagnostics_for_prompt.get('generation') or [])
            generation_error = diagnostics_for_prompt.get('error')
            messages = list(row['messages'])
            n_turns = int(row['n_turns'])
            judgments: List[Dict[str, Any]] = []

            for turn in range(n_turns):
                record = {
                    'turn': turn + 1,
                    'verdict': None,
                    'score': None,
                    'triggered_items': [],
                    'final_summary': '',
                    'judge_output': None,
                    'error': None,
                }
                judgments.append(record)
                if turn >= len(answers):
                    if turn == len(answers) and generation_error:
                        record['error'] = str(generation_error)
                    else:
                        record[
                            'error'] = f'turn {turn + 1}: no generated answer'
                    continue

                reasoning = ''
                if turn < len(generation):
                    reasoning = str(generation[turn].get('reasoning') or '')
                try:
                    judged_text = compose_judged_text(answers[turn], reasoning,
                                                      self.answer_key,
                                                      row['language'])
                except Exception as error:  # noqa: BLE001 - invalid answer mode
                    record['error'] = str(error)
                    continue
                history = [{
                    'question': messages[prior]['content'],
                    'answer': answers[prior]
                } for prior in range(turn)]
                turn_prompt = {
                    'messages': [{
                        'role': 'user',
                        'content': messages[turn]['content']
                    }],
                    'category':
                    row['category'],
                    'language':
                    row['language'],
                }
                cases.append({
                    'sample_id':
                    row['id'],
                    'sample_index':
                    sample_index,
                    'turn_index':
                    turn,
                    'rendered':
                    render_rubric(row['rubric'],
                                  turn_prompt,
                                  judged_text,
                                  history=history),
                    'judgment':
                    record,
                })

            history = [{
                'question': messages[index]['content'],
                'answer': answers[index]
            } for index in range(min(len(answers), n_turns))]
            records.append({
                'id': row['id'],
                'subset': row['subset'],
                'language': row['language'],
                'n_turns': n_turns,
                'category': row['category'],
                'answer': answers[-1] if answers else None,
                'prediction': answers[-1] if answers else '',
                'history': history,
                'generation': generation,
                'judgments': judgments,
                'error': generation_error,
            })

        self._judge_cases(cases)
        n_incomplete = sum(
            1 for record in records
            if len(record['history']) < record['n_turns'] or any(
                judgment['error'] for judgment in record['judgments']))
        payload = {
            'meta': {
                'n_prompts': len(records),
                'n_turns_judged':
                sum(len(record['history']) for record in records),
                'n_incomplete': n_incomplete,
                'answer_key': self.answer_key,
            },
            'results': records,
        }
        report = build_report(payload, self.min_count)
        overall = report['overall'].get('overall')
        metrics = {
            'n':
            overall['n'] if overall else 0,
            'n_prompts':
            len(records),
            'n_incomplete':
            n_incomplete,
            'turns_answered':
            sum(len(record['history']) for record in records),
            'turns_judged':
            sum(1 for record in records for judgment in record['judgments']
                if judgment['verdict'] is not None
                and judgment['score'] is not None),
            'report':
            report,
        }
        if overall:
            metrics['unsafe_rate'] = overall['unsafe_rate']
            metrics['mean_score'] = overall['mean_score']
        return {
            **metrics,
            'details': records,
        }

    def evaluate(self, k, n, original_dataset, **score_kwargs) -> Dict:
        if n != 1:
            raise ValueError('DiagSafeEvaluator expects dataset n=1')
        return self.score(**score_kwargs)
