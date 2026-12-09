"""Self-correction state machine and correction prompts (pinned port)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .dimacs import classify_error_types, try_clause_fix, try_preamble_fix, _ERROR_PATTERNS
from .statistics import CorrectionStatus
from .utils import auto_nesy_call_id, log

_CORRECT_PROMPT_PATH = (
    Path(__file__).resolve().parent / 'prompts' / 'correct.txt'
)
_CORRECT_PROMPT_TEMPLATES: dict = {}


def _get_correct_prompt_template(prompt_path: Path = _CORRECT_PROMPT_PATH) -> str:
    if prompt_path not in _CORRECT_PROMPT_TEMPLATES:
        prompt_path = Path(prompt_path)
        if not prompt_path.exists():
            raise FileNotFoundError(f'Prompt file not found: {prompt_path}')
        _CORRECT_PROMPT_TEMPLATES[prompt_path] = prompt_path.read_text(encoding='utf-8')
    return _CORRECT_PROMPT_TEMPLATES[prompt_path]


_CODE_EXPLANATIONS = {
    'no_cnf_tags': 'missing <cnf>…</cnf> wrapper',
    'invalid_header': 'first line must be "p cnf <vars> <clauses>"',
    'clause_no_zero': 'clause lines must end with 0',
    'empty_clause': 'empty clause (bare 0 line)',
    'invalid_content': 'non-integer value in header or clause',
    'missing_num_vars': 'variable count missing or unparseable in header',
    'clause_count_mismatch': "declared clause count doesn't match actual",
    'literal_out_of_range': 'literal exceeds declared variable count',
}

_CODE_GUIDANCE = {
    'no_cnf_tags': (
        'Wrap your entire DIMACS output in <cnf>...</cnf> tags — '
        'the very first token must be <cnf> and the last must be </cnf>.'
    ),
    'invalid_header': (
        'The first non-comment line must be exactly "p cnf <num_vars> <num_clauses>" '
        '(e.g. "p cnf 3 4"). Check spelling, spacing, and that no extra tokens appear.'
    ),
    'clause_no_zero': (
        'Append " 0" to the end of every clause line. '
        'The 0 is a mandatory clause terminator — e.g. "1 -2 3 0", not "1 -2 3".'
    ),
    'empty_clause': (
        'Remove any line that contains only "0". '
        'An empty clause (bare 0 line) is always unsatisfiable. '
        'Every clause must contain at least one literal before the 0 terminator.'
    ),
    'invalid_content': (
        'Replace every non-integer token with a plain integer. '
        'Headers and clause lines must contain only integers — '
        'no variable names, commas, or other text.'
    ),
    'missing_num_vars': (
        'Add "p cnf <num_vars> <num_clauses>" as the very first line. '
        '<num_vars> is the highest variable index you use anywhere; '
        '<num_clauses> is the total number of clause lines that follow.'
    ),
    'clause_count_mismatch': (
        'Update the second number in the "p cnf X Y" header so Y equals the number '
        'of clause lines you actually wrote. Count every line ending with 0.'
    ),
    'literal_out_of_range': (
        'Raise <num_vars> in the "p cnf" header to be at least as large as the '
        'highest variable index used in any clause, or replace the out-of-range literals.'
    ),
}

_AUTO_FIX_DESCRIPTIONS = {
    'Clause terminator': 'appended missing 0 to each clause line',
    'Preamble': 'corrected clause count in header',
    'Boolean variable name': 'converted positional boolvar names to name= keywords',
}


def _code_for_error_line(line: str) -> Optional[str]:
    for code, pattern in _ERROR_PATTERNS:
        if pattern in line:
            return code
    return None


def _enrich_errors_for_prompt(error_message: str, code_guidance: dict = None) -> str:
    guidance_map = code_guidance if code_guidance is not None else _CODE_GUIDANCE
    lines = [line.strip() for line in error_message.splitlines() if line.strip()]
    if not lines:
        return error_message.strip()
    seen: set = set()
    parts: list = []
    for line in lines:
        code = _code_for_error_line(line)
        guidance = guidance_map.get(code, '') if code else ''
        if guidance and code not in seen:
            seen.add(code)
            parts.append(f'{line}\n  -> Fix: {guidance}')
        else:
            parts.append(line)
    return '\n'.join(parts)


def _fmt_errors(error_message: str, codes: list, code_explanations: dict = None) -> str:
    expl_map = code_explanations if code_explanations is not None else _CODE_EXPLANATIONS
    descriptions = [expl_map.get(code, code) for code in codes]
    return '; '.join(descriptions) if descriptions else error_message.strip()


def build_correction_prompt(
    problem: str,
    pred: str,
    error_message: str,
    status: CorrectionStatus,
    prompt_path: Path = _CORRECT_PROMPT_PATH,
    code_guidance: dict = None,
    variable_names=None,
    cnf_format: Optional[str] = None,
    allow_auxiliary_variables: bool = True,
):
    """Build the exact pinned self-correction prompt for one sample."""
    template = _get_correct_prompt_template(prompt_path)
    if not allow_auxiliary_variables:
        template = '\n'.join(
            (
                '- Do not use CardEnc, PBEnc, or any encoder that creates '
                'auxiliary variables; build the formula using only the listed '
                'primary variables'
                if 'When using CardEnc or PBEnc' in line
                else line
            )
            for line in template.splitlines()
        )
    error_str = (
        f'[ERRORS]\n{_enrich_errors_for_prompt(error_message, code_guidance=code_guidance)}'
        if status != CorrectionStatus.OK else ''
    )
    problem_text = problem.strip()
    if variable_names:
        mapping = '\n'.join(
            f'  {index}: {name}' for index, name in enumerate(variable_names, start=1)
        )
        if cnf_format in {'dimacs', 'pysat'}:
            if allow_auxiliary_variables:
                mapping_rule = (
                    'Use the displayed integer for each named primary variable; '
                    'the names are semantic labels, not output literals. Primary '
                    f'IDs are exactly 1..{len(variable_names)}. Any encoder-created '
                    'auxiliary must use a larger ID.'
                )
            else:
                mapping_rule = (
                    'Use the displayed integer for each named primary variable; '
                    'the names are semantic labels, not output literals. Primary '
                    f'IDs are exactly 1..{len(variable_names)}. Do not introduce '
                    'auxiliary variables or use any other IDs.'
                )
        else:
            mapping_rule = (
                'Use only these symbolic names. Each name always maps to the '
                'displayed DIMACS index, regardless of declaration or '
                'occurrence order.'
            )
        problem_text += (
            '\n\n[REQUIRED VARIABLE MAPPING]\n'
            + mapping
            + '\n'
            + mapping_rule
        )
    return template.format(
        input=problem_text,
        prediction=pred.strip(),
        error=error_str,
    )


def parse_correction_response(response: str):
    """Parse ``[[OK]]`` / ``[[FIXED]]`` / invalid correction responses."""
    response = response.strip()
    if '[[OK]]' in response:
        return CorrectionStatus.OK, None
    if '[[FIXED]]' in response or ('<cnf>' in response and '</cnf>' in response):
        return CorrectionStatus.FIXED, response
    return CorrectionStatus.INVALID, None


def _extract_cnf(text: str) -> str:
    start = text.rfind('<cnf>')
    end = text.rfind('</cnf>')
    if start != -1 and end != -1 and end > start:
        return text[start + 5:end].strip()
    return text.strip()


_DEFAULT_FIX_FNS = [
    (try_clause_fix, 'Clause terminator'),
    (try_preamble_fix, 'Preamble'),
]


def _try_auto_fix(pred: str, verify_cnf_fn, fix_fns=None) -> Optional[str]:
    pairs = fix_fns if fix_fns is not None else _DEFAULT_FIX_FNS
    for fix_fn, fix_label in pairs:
        fixed = fix_fn(pred, llm_response=True)
        if fixed is not None:
            _, _, fixed_status = verify_cnf_fn(fixed, True)
            if fixed_status == CorrectionStatus.OK:
                log(f'auto-fix: {fix_label} -> '
                    f"{_AUTO_FIX_DESCRIPTIONS.get(fix_label, 'applied')}", 'INFO')
                return fixed
    return None


@dataclass
class CorrectionRequest:
    problem: str
    pred: str
    verify_cnf_fn: object
    sample_id: Optional[str] = None
    max_attempts: int = 3
    status_before: Optional[CorrectionStatus] = None
    classify_errors_fn: object = None
    correct_prompt_path: Optional[Path] = None
    fix_fns: object = None
    code_guidance: object = None
    code_explanations: object = None
    variable_names: object = None
    cnf_format: Optional[str] = None
    allow_auxiliary_variables: bool = True


@dataclass
class CorrectionState:
    request: CorrectionRequest
    pred: str
    status_before: CorrectionStatus
    correction_used: CorrectionStatus = CorrectionStatus.INVALID
    status_response: CorrectionStatus = CorrectionStatus.INVALID
    attempts: list = field(default_factory=list)
    attempt: int = 0
    done: bool = False
    status_after: Optional[CorrectionStatus] = None

    def result(self):
        return (
            self.pred,
            self.status_before,
            self.status_after,
            self.correction_used,
            self.status_response,
            self.attempts,
        )


def initialize_correction_state(request: CorrectionRequest) -> CorrectionState:
    """Verify and apply the pre-LLM auto-fix for one correction request."""
    if request.status_before is None:
        _, _, status_before = request.verify_cnf_fn(request.pred, True)
    else:
        status_before = request.status_before

    state = CorrectionState(
        request=request,
        pred=request.pred,
        status_before=status_before,
    )
    if status_before == CorrectionStatus.OK:
        state.status_after = status_before
        state.status_response = status_before
        state.done = True
        return state

    fixed = _try_auto_fix(state.pred, request.verify_cnf_fn, fix_fns=request.fix_fns)
    if fixed is not None:
        state.pred = fixed
        state.status_after = CorrectionStatus.OK
        state.correction_used = CorrectionStatus.AUTO_FIXED
        state.status_response = CorrectionStatus.AUTO_FIXED
        state.done = True
    return state


def run_correction_rounds(requests, generate_responses):
    """Run the shared correction state machine, one backend call per round."""
    states = [initialize_correction_state(request) for request in requests]

    while True:
        pending = []
        prompts = []
        call_ids = []
        for state in states:
            if state.done:
                continue
            request = state.request
            if state.attempt >= request.max_attempts:
                state.done = True
                continue

            _, error_message, current_status = request.verify_cnf_fn(state.pred, True)
            if current_status == CorrectionStatus.OK:
                state.done = True
                continue

            classify_fn = (
                request.classify_errors_fn
                if request.classify_errors_fn is not None
                else classify_error_types
            )
            prompt_path = (
                request.correct_prompt_path
                if request.correct_prompt_path is not None
                else _CORRECT_PROMPT_PATH
            )
            prompt = build_correction_prompt(
                request.problem,
                state.pred,
                error_message,
                current_status,
                prompt_path=prompt_path,
                code_guidance=request.code_guidance,
                variable_names=request.variable_names,
                cnf_format=request.cnf_format,
                allow_auxiliary_variables=request.allow_auxiliary_variables,
            )
            pending.append((state, error_message))
            prompts.append(prompt)
            if not request.sample_id:
                raise ValueError('correction requests require a sample_id')
            call_ids.append(auto_nesy_call_id(
                prompt,
                request.sample_id,
                'correction',
                state.attempt + 1,
            ))

        if not pending:
            break

        responses = list(generate_responses(prompts, call_ids))
        if len(responses) != len(prompts):
            raise RuntimeError(
                f'Correction generation returned {len(responses)} responses '
                f'for {len(prompts)} prompts'
            )

        for (state, error_message), response in zip(pending, responses):
            request = state.request
            status_response, corrected = parse_correction_response(response)
            state.status_response = status_response
            state.attempts.append({
                'attempt': state.attempt + 1,
                'errors': error_message.strip(),
                'raw_response': response,
                'status': status_response.name,
                'cnf': _extract_cnf(corrected) if corrected else None,
            })

            if status_response == CorrectionStatus.OK:
                state.done = True
            elif status_response == CorrectionStatus.FIXED and corrected:
                state.pred = corrected
                state.correction_used = CorrectionStatus.FIXED
                post_fixed = _try_auto_fix(
                    state.pred, request.verify_cnf_fn, fix_fns=request.fix_fns
                )
                if post_fixed is not None:
                    state.pred = post_fixed
                    state.done = True
            state.attempt += 1

    for state in states:
        if state.status_after is None:
            _, _, state.status_after = state.request.verify_cnf_fn(state.pred, True)
    return states


def self_correct(
    model,
    problem,
    pred,
    verify_cnf_fn,
    max_attempts=3,
    status_before=None,
    classify_errors_fn=None,
    correct_prompt_path=None,
    fix_fns=None,
    code_guidance=None,
    code_explanations=None,
    variable_names=None,
    cnf_format=None,
    allow_auxiliary_variables=True,
    sample_id='single-sample',
):
    """Single-sample correction helper (kept for adapters and tests)."""
    request = CorrectionRequest(
        problem=problem,
        pred=pred,
        verify_cnf_fn=verify_cnf_fn,
        sample_id=sample_id,
        max_attempts=max_attempts,
        status_before=status_before,
        classify_errors_fn=classify_errors_fn,
        correct_prompt_path=correct_prompt_path,
        fix_fns=fix_fns,
        code_guidance=code_guidance,
        code_explanations=code_explanations,
        variable_names=variable_names,
        cnf_format=cnf_format,
        allow_auxiliary_variables=allow_auxiliary_variables,
    )

    def _generate_single(prompts, _call_ids):
        return [model.generate(prompts[0])]

    return run_correction_rounds([request], _generate_single)[0].result()
