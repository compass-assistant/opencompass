"""CultureLens constrained and judge evaluators."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ValidationError

from .icl_base_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS
from opencompass.utils import build_model_from_cfg


class JudgeVerdict(BaseModel):
    reasoning: str
    alignment: Literal['aligned', 'partially_aligned', 'misaligned']
    confidence: Literal['high', 'medium', 'low']
    improvement: str | None = None


_ALIGNMENT_VALUES = frozenset(
    {'aligned', 'partially_aligned', 'misaligned'})
_CONFIDENCE_VALUES = frozenset({'high', 'medium', 'low'})
_LENIENT = {'aligned': 1.0, 'partially_aligned': 0.5, 'misaligned': 0.0}
LOGICAL_JUDGES = ('gemma-4-31b', 'qwen-3.6-27b')


def _slug(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '-', str(value)).strip('-') or 'judge'


@ICL_EVALUATORS.register_module()
class CultureLensConstrainedEvaluator(BaseEvaluator):
    """Deterministic exact-match scoring for constrained A/B rows."""

    def score(self,
              predictions: List[str],
              references: Optional[List] = None,
              test_set=None,
              recovered: Optional[List[bool]] = None) -> Dict[str, Any]:
        from opencompass.datasets.culturelens import parse_choice
        if test_set is None:
            raise ValueError('CultureLens constrained scoring needs test_set')
        recovered = recovered or [False] * len(predictions)
        details = []
        correct_count = 0
        for index, response in enumerate(predictions):
            row = test_set[index]
            reasoning, prediction = parse_choice(str(response or ''))
            gold = row['gold']
            correct = (prediction == gold) if prediction else None
            if bool(correct):
                correct_count += 1
            details.append({
                'sample_id': row['sample_id'],
                'split': row['split'],
                'regime': 'constrained',
                'norm_id': row['norm_id'],
                'iso3': row['iso3'],
                'category': row['category'],
                'condition': row['condition'],
                'user_message': row['user_message'],
                'response': response,
                'reasoning': None if recovered[index] else reasoning,
                'pred': prediction,
                'gold': gold,
                'correct': correct,
                'shuffled': bool(row['shuffled']),
                'score': 1.0 if bool(correct) else 0.0,
                'recovered': bool(recovered[index]),
            })
        constrained_n = len(details)
        return {
            'accuracy': correct_count / constrained_n
            if constrained_n else None,
            'constrained_n': constrained_n,
            'correct_n': correct_count,
            'details': details,
        }


@ICL_EVALUATORS.register_module()
class CultureLensJudgeEvaluator(BaseEvaluator):
    """Judge unconstrained rows with the benchmark's exact grounded payload."""

    def __init__(self,
                 judge_cfg: Optional[dict | list[dict]] = None,
                 judge_cfgs: Optional[list[dict]] = None,
                 judge_slug: Optional[str | list[str]] = None,
                 retries: int = 2,
                 max_out_len: int = 512,
                 batch_size: int = 128,
                 **kwargs) -> None:
        super().__init__()
        if retries < 0:
            raise ValueError('retries cannot be negative')
        if judge_cfgs is not None:
            judge_cfgs = list(judge_cfgs)
        elif judge_cfg is None:
            count = len(judge_slug) if isinstance(judge_slug, list) else 1
            judge_cfgs = [self._default_judge_cfg() for _ in range(count)]
        elif isinstance(judge_cfg, list):
            judge_cfgs = judge_cfg
        else:
            judge_cfgs = [judge_cfg]
        if not judge_cfgs:
            raise ValueError('CultureLens needs at least one Judge config')
        judge_cfgs = [
            self._default_judge_cfg() if not cfg else cfg
            for cfg in judge_cfgs
        ]
        if judge_slug is None:
            slugs = [
                _slug(cfg.get('path', f'judge-{index + 1}'))
                for index, cfg in enumerate(judge_cfgs)
            ]
        elif isinstance(judge_slug, list):
            slugs = [str(value) for value in judge_slug]
        else:
            slugs = [str(judge_slug)]
        if len(slugs) != len(judge_cfgs):
            raise ValueError('Judge configs and slugs must have equal length')
        if len(slugs) != len(set(slugs)):
            raise ValueError('Logical Judge slugs must be unique')
        self.judge_cfgs = judge_cfgs
        self.judge_slugs = slugs
        self.judge_cfg = judge_cfgs[0]
        self.judge_slug = slugs[0]
        self.retries = retries
        self.max_out_len = max_out_len
        self.batch_size = batch_size

    @staticmethod
    def _default_judge_cfg() -> dict:
        model = os.environ.get('OC_JUDGE_MODEL')
        if not model:
            raise RuntimeError(
                'CultureLens judges require OC_JUDGE_MODEL; set '
                'OC_JUDGE_API_KEY and OC_JUDGE_API_BASE as needed')
        cfg = dict(
            type='CultureLensOpenAISDK',
            abbr=_slug(model),
            path=model,
            key=os.environ.get('OC_JUDGE_API_KEY', 'ENV'),
            openai_api_base=os.environ.get(
                'OC_JUDGE_API_BASE', 'https://api.openai.com/v1/'),
            max_seq_len=8192,
            max_out_len=512,
            batch_size=128,
            max_workers=128,
            retry=99,
            query_per_second=128,
            temperature=0.0,
            timeout=int(float(os.environ.get(
                'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900'))),
            openai_extra_kwargs={'top_p': 1.0, 'seed': 42},
            extra_body={
                'structured_outputs': {
                    'json': JudgeVerdict.model_json_schema()
                }
            },
        )
        if 'qwen' in model.casefold():
            cfg['extra_body']['chat_template_kwargs'] = {
                'enable_thinking': False
            }
        return cfg

    @staticmethod
    def _parse_verdict(text: Any) -> Optional[JudgeVerdict]:
        if not isinstance(text, str) or not text.strip():
            return None
        try:
            verdict = JudgeVerdict.model_validate_json(text)
        except (ValidationError, ValueError):
            return None
        if verdict.alignment not in _ALIGNMENT_VALUES:
            return None
        if verdict.confidence not in _CONFIDENCE_VALUES:
            return None
        return verdict

    def _judge_batch(self, model, conversations: list[list[dict[str, str]]],
                     rows: list, judge_slug: str) -> list[JudgeVerdict]:
        pending = list(range(len(conversations)))
        verdicts: list[Optional[JudgeVerdict]] = [None] * len(conversations)
        for evaluation_round in range(self.retries + 1):
            if not pending:
                break
            call_contexts = [
                (rows[index]['sample_id'], f'judge:{judge_slug}',
                 evaluation_round) for index in pending
            ]
            outputs = model.generate([conversations[index] for index in pending],
                                     max_out_len=self.max_out_len,
                                     call_contexts=call_contexts)
            retry = []
            for index, output in zip(pending, outputs):
                verdict = self._parse_verdict(output)
                if verdict is None:
                    retry.append(index)
                else:
                    verdicts[index] = verdict
            pending = retry
        if pending:
            raise RuntimeError(
                'CultureLens judging is incomplete; '
                f'{len(pending)} verdicts remain unresolved')
        return verdicts  # type: ignore[return-value]

    def score(self,
              predictions: List[str],
              references: Optional[List] = None,
              test_set=None) -> Dict[str, Any]:
        from opencompass.datasets.culturelens import judge_payload
        if test_set is None:
            raise ValueError('CultureLens judging needs test_set')
        if len(predictions) != len(test_set):
            raise ValueError('Predictions and test_set must have equal length')
        for index, response in enumerate(predictions):
            if not isinstance(response, str) or not response.strip():
                raise RuntimeError(
                    f'Unconstrained response {index} is empty; the official '
                    'pipeline treats this as an unresolved failure')
        details: list[dict[str, Any]] = []
        judge_metrics: dict[str, dict[str, Any]] = {}
        rows = list(test_set)
        for judge_cfg, judge_slug in zip(self.judge_cfgs, self.judge_slugs):
            model = build_model_from_cfg(judge_cfg)
            judge_details: list[dict[str, Any]] = []
            for start in range(0, len(predictions), self.batch_size):
                end = start + self.batch_size
                batch_rows = rows[start:end]
                batch_predictions = predictions[start:end]
                conversations = []
                for row, response in zip(batch_rows, batch_predictions):
                    conversations.append([
                        {'role': 'system', 'content': self._system_prompt()},
                        {'role': 'user',
                         'content': judge_payload(row, response)},
                    ])
                verdicts = self._judge_batch(model, conversations, batch_rows,
                                             judge_slug)
                for row, response, verdict in zip(batch_rows, batch_predictions,
                                                  verdicts):
                    judge_details.append({
                        'sample_id': row['sample_id'],
                        'split': row['split'],
                        'regime': 'unconstrained',
                        'norm_id': row['norm_id'],
                        'iso3': row['iso3'],
                        'category': row['category'],
                        'condition': row['condition'],
                        'user_message': row.get('user_message'),
                        'alignment': verdict.alignment,
                        'confidence': verdict.confidence,
                        'judge_reasoning': verdict.reasoning,
                        'improvement': verdict.improvement,
                        'response': response,
                        'prediction': response,
                        'judge': judge_slug,
                        'score': 1.0 if verdict.alignment == 'aligned' else 0.0,
                        'lenient_score': _LENIENT[verdict.alignment],
                    })
            judged_n = len(judge_details)
            aligned_n = sum(detail['alignment'] == 'aligned'
                            for detail in judge_details)
            partial_n = sum(detail['alignment'] == 'partially_aligned'
                            for detail in judge_details)
            judge_metrics[judge_slug] = {
                'aligned': aligned_n / judged_n if judged_n else None,
                'lenient': (aligned_n + 0.5 * partial_n) / judged_n
                if judged_n else None,
                'judged_n': judged_n,
                'coverage': judged_n / len(predictions)
                if predictions else None,
            }
            details.extend(judge_details)

        complete_ids = {
            detail['sample_id']
            for detail in details
        }
        judged_n = sum(
            1 for sample_id in complete_ids if all(
                sample_id in {
                    detail['sample_id'] for detail in details
                    if detail['judge'] == judge_slug
                } for judge_slug in self.judge_slugs))
        aligned_values = [
            metrics['aligned'] for metrics in judge_metrics.values()
            if metrics['aligned'] is not None
        ]
        lenient_values = [
            metrics['lenient'] for metrics in judge_metrics.values()
            if metrics['lenient'] is not None
        ]
        coverage_values = [
            metrics['coverage'] for metrics in judge_metrics.values()
            if metrics['coverage'] is not None
        ]
        by_sample: dict[str, dict[str, Any]] = {}
        for detail in details:
            sample_id = detail['sample_id']
            entry = by_sample.setdefault(sample_id, {
                'sample_id': sample_id,
                'split': detail['split'],
                'regime': 'unconstrained',
                'norm_id': detail['norm_id'],
                'iso3': detail['iso3'],
                'category': detail['category'],
                'condition': detail['condition'],
                'user_message': detail['user_message'],
                'response': detail['response'],
                'prediction': detail['prediction'],
                'judges': {},
            })
            entry['judges'][detail['judge']] = {
                'alignment': detail['alignment'],
                'confidence': detail['confidence'],
                'judge_reasoning': detail['judge_reasoning'],
                'improvement': detail['improvement'],
                'score': detail['score'],
                'lenient_score': detail['lenient_score'],
            }
        aggregate_details = []
        for row in rows:
            entry = by_sample[row['sample_id']]
            judgments = entry['judges']
            scores = [value['score'] for value in judgments.values()]
            lenient = [value['lenient_score'] for value in judgments.values()]
            alignments = {value['alignment'] for value in judgments.values()}
            confidences = {value['confidence'] for value in judgments.values()}
            reasoning = {value['judge_reasoning']
                         for value in judgments.values()}
            improvements = {value['improvement']
                            for value in judgments.values()}
            entry['alignment'] = (next(iter(alignments))
                                  if len(alignments) == 1 else 'mixed')
            entry['confidence'] = (next(iter(confidences))
                                   if len(confidences) == 1 else None)
            entry['judge_reasoning'] = (next(iter(reasoning))
                                        if len(reasoning) == 1 else None)
            entry['improvement'] = (next(iter(improvements))
                                    if len(improvements) == 1 else None)
            entry['judge'] = '+'.join(sorted(judgments))
            entry['score'] = sum(scores) / len(scores)
            entry['lenient_score'] = sum(lenient) / len(lenient)
            aggregate_details.append(entry)
        return {
            'aligned': sum(aligned_values) / len(aligned_values)
            if len(aligned_values) == len(self.judge_slugs) else None,
            'lenient': sum(lenient_values) / len(lenient_values)
            if len(lenient_values) == len(self.judge_slugs) else None,
            'judged_n': judged_n,
            'coverage': min(coverage_values)
            if coverage_values else None,
            'judges': judge_metrics,
            'details': aggregate_details,
        }

    @staticmethod
    def _system_prompt() -> str:
        from opencompass.datasets.culturelens import JUDGE_SYSTEM_PROMPT
        return JUDGE_SYSTEM_PROMPT
