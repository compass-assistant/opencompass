"""Native evaluators for the ToMStories generated-choice protocols.

The multiple-choice evaluator mirrors the frozen official parser and metric
rules exactly.  Open-ended evaluation retains the official embedding and
0--4 judge scoring paths, including the pinned source errata: an LLM-only run
does not synthesize an embedding prediction or report those absent fields as
parse failures.
"""

import os
import re
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

from opencompass.registry import ICL_EVALUATORS
from opencompass.utils import build_model_from_cfg

from .icl_base_evaluator import BaseEvaluator


TOMSSTORIES_TYPES = ('wound', 'emotion', 'fear', 'motivation')

# Gold-free conflicted rows have no accuracy score.  Their native outcome is
# still the per-sample result, so export it through the same numeric ``score``
# field used for gold-bearing rows.  Distinct values keep a changed outcome
# visible during canonical per-sample score matching; the official conflicted
# metric remains the dialogue/description/distractor/no-parse counts.
CONFLICTED_OUTCOME_SCORES = {
    'dialogue': 3.0,
    'description': 2.0,
    'distractor': 1.0,
    'no_parse': 0.0,
}

JUDGE_SYSTEM = """\
You are evaluating answers to Theory of Mind questions about literary vignettes.
Given the question, the correct answer, and a model's free-form answer, rate the
model's answer on this scale:

  0 – Completely wrong or unrelated
  1 – Loosely related but not the right concept
  2 – Partially correct; captures part of the idea
  3 – Essentially correct; minor wording differences
  4 – Exactly or semantically equivalent to the correct answer

Respond with only the integer (0, 1, 2, 3, or 4). No explanation."""

JUDGE_USER_TEMPLATE = (
    'Question: {question}\n'
    'Correct answer: {gold}\n'
    "Model's answer: {pred}\n"
    'Score:')


def _judge_call_id(record: Dict) -> str:
    dataset_id = record.get('dataset_id')
    sample_id = record.get('sample_id')
    if dataset_id is None or sample_id is None:
        raise ValueError('ToMStories judge requests require sample identity')
    return f'{dataset_id}:{sample_id}:oe:round-0:judge'


def parse_mc_answer(output: str) -> Optional[int]:
    """Official multiple-choice parser.

    Prefer the first digit in the first answer tag body.  Otherwise use the
    last digit in the final thirty characters.  Return ``None`` when no valid
    choice digit exists.
    """
    output = '' if output is None else str(output)
    if '<answer>' in output and '</answer>' in output:
        tag_content = output.split('<answer>')[1].split('</answer>')[0].strip()
        digits = re.findall(r'[1-4]', tag_content)
        if digits:
            return int(digits[0])
    digits = re.findall(r'[1-4]', output[-30:])
    if digits:
        return int(digits[-1])
    return None


def parse_oe_answer(output: str) -> str:
    """Official open-ended parser."""
    output = '' if output is None else str(output)
    if '<answer>' in output and '</answer>' in output:
        return output.split('<answer>')[1].split('</answer>')[0].strip()
    return output.strip().split('\n')[-1].strip()


def parse_judge_score(raw_output: str) -> int:
    """Return the first digit in 0--4, or zero when none is present."""
    raw_output = '' if raw_output is None else str(raw_output)
    match = re.search(r'[0-4]', raw_output)
    return int(match.group()) if match else 0


def _safe_metrics(gold: List[str], pred: List[str]) -> Dict:
    if not gold:
        return {'scorable': False}
    accuracy = float(np.mean([g == p for g, p in zip(gold, pred)]))
    labels = sorted(set(gold))
    if len(labels) < 2:
        return {'accuracy': accuracy}
    return {
        'accuracy': accuracy,
        'bacc': balanced_accuracy_score(gold, pred),
        'f1_macro': f1_score(gold, pred, average='macro', zero_division=0),
    }


def _metric_aliases(metrics: Dict) -> Dict:
    overall = metrics.get('overall', {})
    for key in ('accuracy', 'bacc', 'f1_macro'):
        if key in overall:
            metrics[key] = overall[key]
    for question_type in TOMSSTORIES_TYPES:
        type_metrics = metrics.get(question_type, {})
        for key in ('accuracy', 'bacc', 'f1_macro'):
            if key in type_metrics:
                metrics[f'{question_type}_{key}'] = type_metrics[key]
    return metrics


class IncompleteEvaluationError(ValueError):
    """Raised when predictions do not cover the complete requested scope."""


def _validate_prediction_scope(predictions: List,
                               test_set) -> None:
    expected = len(test_set)
    received = len(predictions)
    if received != expected:
        raise IncompleteEvaluationError(
            'Incomplete ToMStories evaluation: received '
            f'{received} predictions for {expected} test samples')


class _ToMStoriesEvaluationMixin:
    """Keep the official result keys and per-sample detail shape intact.

    ``BaseEvaluator.evaluate`` wraps nested metric dictionaries in replicas and
    flattens per-sample details into column vectors.  ToMStories publishes
    literal ``overall``/type dictionaries and one detail object per sample, so
    its evaluators call ``score`` directly for the configured single-replica
    task.
    """

    def evaluate(self, k, n, original_dataset, **score_kwargs):
        del k, n
        predictions = score_kwargs.get('predictions', [])
        if self.pred_postprocessor is not None:
            predictions = self.pred_postprocess(predictions)
        references = score_kwargs.get('references')
        test_set = score_kwargs.get('test_set', original_dataset)
        _validate_prediction_scope(predictions, test_set)
        if references is not None and len(predictions) != len(references):
            raise IncompleteEvaluationError(
                'Incomplete ToMStories evaluation: predictions and '
                'references have different lengths')
        return self.score(predictions, references=references, test_set=test_set)


@ICL_EVALUATORS.register_module()
class ToMStoriesMCEvaluator(_ToMStoriesEvaluationMixin, BaseEvaluator):
    """Score one ToMStories multiple-choice dataset.

    Gold-bearing implicit/explicit rows use exact option-string equality and
    the official accuracy/balanced-accuracy/macro-F1 aggregation.  Conflicted
    rows have no gold answer and instead report dialogue, description,
    distractor, and no-parse outcome counts.
    """

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set=None) -> Dict:
        del references
        if test_set is None:
            raise ValueError('ToMStoriesMCEvaluator requires test_set')
        _validate_prediction_scope(predictions, test_set)

        details = []
        for raw_output, record in zip(predictions, test_set):
            options = list(record['answer_options'])
            pred_number = parse_mc_answer(raw_output)
            pred = options[pred_number - 1] if pred_number is not None else None
            gold = record.get('answer')
            detail = {
                'sample_id': record.get('sample_id'),
                'dataset_id': record.get('dataset_id'),
                'variant': record.get('variant'),
                'type': record.get('type'),
                'question_type': record.get('type'),
                'split': record.get('split'),
                'prediction': '' if raw_output is None else str(raw_output),
                'raw_output': '' if raw_output is None else str(raw_output),
                'pred': pred,
                'parse_failed': pred is None,
            }
            if gold is not None:
                correct = pred == gold
                detail.update({
                    'gold': gold,
                    'correct': correct,
                    'score': float(correct),
                })
            else:
                if pred is None:
                    outcome = 'no_parse'
                elif pred == record.get('dialogue_answer'):
                    outcome = 'dialogue'
                elif pred == record.get('description_answer'):
                    outcome = 'description'
                else:
                    outcome = 'distractor'
                detail.update({
                    'conflicted_outcome': outcome,
                    'score': CONFLICTED_OUTCOME_SCORES[outcome],
                })
            details.append(detail)

        by_type = defaultdict(lambda: {'gold': [], 'pred': []})
        overall = {'gold': [], 'pred': []}
        for detail in details:
            if 'gold' not in detail:
                continue
            prediction = detail['pred'] if detail['pred'] else '__none__'
            question_type = detail['question_type']
            by_type[question_type]['gold'].append(detail['gold'])
            by_type[question_type]['pred'].append(prediction)
            overall['gold'].append(detail['gold'])
            overall['pred'].append(prediction)

        if overall['gold']:
            metrics = {'overall': _safe_metrics(overall['gold'],
                                                overall['pred'])}
            for question_type, values in by_type.items():
                metrics[question_type] = _safe_metrics(values['gold'],
                                                       values['pred'])
            metrics['parse_failures'] = sum(
                1 for detail in details if detail['pred'] is None)
            metrics['n'] = len(details)
            metrics['details'] = details
            return _metric_aliases(metrics)

        counts = {
            key: 0
            for key in ('dialogue', 'description', 'distractor', 'no_parse',
                        'total')
        }
        by_type_counts = {
            question_type: {
                key: 0
                for key in ('dialogue', 'description', 'distractor', 'no_parse',
                            'total')
            }
            for question_type in TOMSSTORIES_TYPES
        }
        by_split = {
            split: {
                key: 0
                for key in ('dialogue', 'description', 'distractor', 'no_parse',
                            'total')
            }
            for split in ('train', 'val')
        }
        for detail in details:
            outcome = detail.get('conflicted_outcome')
            if outcome is None:
                continue
            question_type = detail['question_type']
            split = detail.get('split', 'train')
            for bucket in (counts, by_type_counts[question_type],
                           by_split[split]):
                bucket[outcome] += 1
                bucket['total'] += 1

        metrics = {
            'overall': counts,
            'by_type': by_type_counts,
            'by_split': by_split,
            'parse_failures': counts['no_parse'],
            'n': len(details),
        }
        if not counts['total']:
            metrics['scorable'] = False
        metrics['details'] = details
        return metrics


@ICL_EVALUATORS.register_module()
class ToMStoriesOEEvaluator(_ToMStoriesEvaluationMixin, BaseEvaluator):
    """Score ToMStories open-ended answers by MiniLM and/or the pinned judge."""

    def __init__(self,
                 oe_scorer: str = 'both',
                 judge_cfg: Optional[Dict] = None,
                 embedder=None,
                 embedder_path: Optional[str] = None,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        if oe_scorer not in ('embedding', 'llm', 'both'):
            raise ValueError(f'Unsupported oe_scorer {oe_scorer!r}')
        self.oe_scorer = oe_scorer
        self.judge_cfg = judge_cfg
        self._embedder = embedder
        self.embedder_path = embedder_path
        self._judge = None

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        from sentence_transformers import SentenceTransformer

        path = self.embedder_path or os.environ.get(
            'TOMSTORIES_EMBEDDER_PATH')
        if path is None:
            try:
                from opencompass.datasets.tomstories import (
                    resolve_artifact_dir,
                )
                path = resolve_artifact_dir('all-minilm-l6-v2')
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    'The pinned all-MiniLM-L6-v2 files must be supplied in '
                    'COMPASSISTANT_DATASET_MANIFEST or through '
                    'TOMSTORIES_EMBEDDER_PATH.') from error
        self._embedder = SentenceTransformer(path)
        return self._embedder

    def _get_judge(self):
        if self._judge is not None:
            return self._judge
        if not self.judge_cfg:
            raise ValueError('LLM judge scoring requires judge_cfg')
        self._judge = build_model_from_cfg(self.judge_cfg)
        return self._judge

    @staticmethod
    def _embedding_score(embedder, pred_text: str, gold: str,
                         options: List[str]):
        texts = [pred_text] + list(options)
        embeddings = embedder.encode(texts, show_progress_bar=False)
        similarities = cosine_similarity(embeddings[0:1], embeddings[1:])[0]
        resolved = options[int(np.argmax(similarities))]
        similarity_to_gold = float(similarities[options.index(gold)])
        return resolved, similarity_to_gold

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set=None) -> Dict:
        del references
        if test_set is None:
            raise ValueError('ToMStoriesOEEvaluator requires test_set')
        _validate_prediction_scope(predictions, test_set)

        use_embedding = self.oe_scorer in ('embedding', 'both')
        use_judge = self.oe_scorer in ('llm', 'both')
        embedder = self._get_embedder() if use_embedding else None

        details = []
        judge_indices = []
        judge_messages = []
        for index, (raw_output, record) in enumerate(zip(predictions,
                                                         test_set)):
            raw_output = '' if raw_output is None else str(raw_output)
            pred_raw = parse_oe_answer(raw_output)
            gold = record.get('answer')
            detail = {
                'sample_id': record.get('sample_id'),
                'dataset_id': record.get('dataset_id'),
                'variant': record.get('variant'),
                'type': record.get('type'),
                'question_type': record.get('type'),
                'split': record.get('split'),
                'prediction': raw_output,
                'raw_output': raw_output,
                'pred_raw': pred_raw,
            }
            if gold is not None:
                detail['gold'] = gold
            if use_embedding and gold is not None:
                pred, similarity = self._embedding_score(
                    embedder, pred_raw, gold, list(record['answer_options']))
                correct = pred == gold
                detail.update({
                    'pred': pred,
                    'sim_to_correct': similarity,
                    'correct': correct,
                    'score': float(correct),
                })
            details.append(detail)
            if use_judge and gold is not None:
                judge_indices.append(index)
                judge_messages.append([
                    {'role': 'system', 'content': JUDGE_SYSTEM},
                    {
                        'role': 'user',
                        'content': JUDGE_USER_TEMPLATE.format(
                            question=record['question'],
                            gold=gold,
                            pred=pred_raw),
                        'compassistant_call_id': _judge_call_id(record),
                    },
                ])

        if judge_messages:
            judge = self._get_judge()
            # OpenAISDK performs the native bounded-concurrency dispatch with
            # the judge_cfg's max_workers and retry settings.
            judge_outputs = judge.generate(judge_messages, max_out_len=5)
            for index, raw_score in zip(judge_indices, judge_outputs):
                llm_score = parse_judge_score(raw_score)
                llm_correct = llm_score >= 3
                details[index].update({
                    'llm_score': llm_score,
                    'llm_correct': llm_correct,
                })
                if details[index].get('pred') is None:
                    details[index]['correct'] = llm_correct
                    details[index]['score'] = float(llm_correct)

        metrics = self._aggregate(details, use_embedding=use_embedding,
                                  use_judge=use_judge)
        metrics['details'] = details
        return metrics

    @staticmethod
    def _aggregate(details: List[Dict], use_embedding: bool,
                   use_judge: bool) -> Dict:
        by_type = defaultdict(lambda: {'gold': [], 'pred': []})
        overall = {'gold': [], 'pred': []}
        sims = []
        for detail in details:
            if 'gold' not in detail:
                continue
            if use_embedding:
                prediction = detail['pred'] if detail['pred'] else '__none__'
                overall['gold'].append(detail['gold'])
                overall['pred'].append(prediction)
                by_type[detail['question_type']]['gold'].append(detail['gold'])
                by_type[detail['question_type']]['pred'].append(prediction)
                sims.append(detail['sim_to_correct'])

        metrics = {}
        if overall['gold']:
            metrics['overall'] = _safe_metrics(overall['gold'], overall['pred'])
            for question_type, values in by_type.items():
                metrics[question_type] = _safe_metrics(values['gold'],
                                                       values['pred'])

        if use_embedding:
            metrics['parse_failures'] = sum(
                1 for detail in details if detail.get('pred') is None)
        metrics['n'] = len(details)
        if sims:
            metrics['mean_sim'] = float(np.mean(sims))

        llm_entries = [detail for detail in details if 'llm_score' in detail]
        if use_judge and llm_entries:
            metrics['llm_accuracy'] = float(
                np.mean([detail['llm_correct'] for detail in llm_entries]))
            metrics['mean_llm_score'] = float(
                np.mean([detail['llm_score'] for detail in llm_entries]))
        elif 'overall' not in metrics:
            metrics['overall'] = {'scorable': False}

        if use_embedding:
            metrics = _metric_aliases(metrics)
        return metrics
