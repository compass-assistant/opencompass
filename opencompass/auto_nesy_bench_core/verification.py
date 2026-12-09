"""Format dispatch and per-sample verifier binding."""

from __future__ import annotations

from functools import partial, wraps
from pathlib import Path

from .dimacs import verify_cnf
from .formula import CNFFormula
from .solver import _run_hard_timeout
from .statistics import CorrectionStatus

PROMPTS_DIR = Path(__file__).resolve().parent / 'prompts'

_CNF_STRUCTURAL_FIELDS = frozenset({
    'num_vars',
    'num_clauses',
    'clauses',
    'raw',
    'primary_num_vars',
    'duplicate_header',
    'clause_before_header',
})

DIMACS_CORRECT_PROMPT = PROMPTS_DIR / 'correct.txt'
NAT_CORRECT_PROMPT = PROMPTS_DIR / 'nat_correct.txt'
PYSAT_CORRECT_PROMPT = PROMPTS_DIR / 'pysat_correct.txt'
CPMPY_CORRECT_PROMPT = PROMPTS_DIR / 'cpmpy_correct.txt'
SYMPY_CORRECT_PROMPT = PROMPTS_DIR / 'sympy_correct.txt'

_VERIFY_TIMEOUT_FORMATS = frozenset({'nat', 'pysat', 'cpmpy', 'sympy'})
_VERIFY_HARD_TIMEOUT_SECONDS = 120


def serialize_verification(verification) -> dict:
    """Return a JSON-safe snapshot of one cached verifier result."""
    cnf, error_message, status = verification
    snapshot = {
        'status': status.name,
        'valid': status == CorrectionStatus.OK,
        'error': error_message or '',
        'dimacs': None,
        'num_vars': None,
        'num_clauses': None,
        'clauses': None,
        'primary_num_vars': None,
        'duplicate_header': False,
        'clause_before_header': False,
        'tseitin_converted': False,
        'metadata': {},
    }
    if cnf is None:
        return snapshot
    snapshot.update({
        'dimacs': cnf.raw,
        'num_vars': cnf.num_vars,
        'num_clauses': cnf.num_clauses,
        'clauses': cnf.clauses,
        'primary_num_vars': cnf.primary_num_vars,
        'duplicate_header': bool(cnf.duplicate_header),
        'clause_before_header': bool(cnf.clause_before_header),
        'tseitin_converted': bool(getattr(cnf, 'tseitin_converted', False)),
        'metadata': {
            name: value
            for name, value in vars(cnf).items()
            if name not in _CNF_STRUCTURAL_FIELDS
            and isinstance(value, (str, int, float, bool, type(None)))
        },
    })
    return snapshot


def deserialize_verification(snapshot) -> tuple:
    """Restore a verification snapshot without parsing or executing its input."""
    if not isinstance(snapshot, dict):
        raise ValueError('verification snapshot must be an object')
    try:
        status = CorrectionStatus[snapshot['status']]
    except (KeyError, TypeError) as exc:
        raise ValueError('verification snapshot has no valid status') from exc
    error_message = snapshot.get('error') or ''
    if status != CorrectionStatus.OK:
        return None, error_message, status
    required = (
        'dimacs', 'num_vars', 'num_clauses', 'clauses', 'primary_num_vars'
    )
    missing = [name for name in required if snapshot.get(name) is None]
    if missing:
        raise ValueError(
            f'valid verification snapshot is missing fields: {missing}'
        )
    cnf = CNFFormula(
        num_vars=snapshot['num_vars'],
        num_clauses=snapshot['num_clauses'],
        clauses=snapshot['clauses'],
        raw=snapshot['dimacs'],
        primary_num_vars=snapshot['primary_num_vars'],
        duplicate_header=bool(snapshot.get('duplicate_header', False)),
        clause_before_header=bool(snapshot.get('clause_before_header', False)),
    )
    cnf.tseitin_converted = bool(snapshot.get('tseitin_converted', False))
    for name, value in snapshot.get('metadata', {}).items():
        setattr(cnf, name, value)
    return cnf, error_message, status


def cached_verification(verify_fn, text, llm_response=True) -> tuple:
    """Read an exact verification already memoized by ``bind_sample_verifier``."""
    cache = getattr(verify_fn, '_verification_cache', None)
    if cache is None:
        raise TypeError('verifier is not a bound memoized sample verifier')
    key = (text, bool(llm_response))
    if key not in cache:
        raise RuntimeError('final prediction has no cached verification result')
    return cache[key]


def resolve_format_handlers(cnf_format: str):
    """Return the verifier, classifier, fixers and correction prompt of a format."""
    if cnf_format == 'nat':
        from . import nat as nat_mod
        return {
            'verify_fn': nat_mod.verify_nat_cnf,
            'classify_fn': nat_mod.classify_nat_error_types,
            'error_codes': nat_mod.NAT_ERROR_TYPE_CODES,
            'fix_fns': [],
            'correct_path': NAT_CORRECT_PROMPT,
            'code_expl': nat_mod._NAT_CODE_EXPLANATIONS,
            'code_guid': nat_mod._NAT_CODE_GUIDANCE,
        }
    if cnf_format == 'pysat':
        from . import pysat_eval as pysat_mod
        return {
            'verify_fn': pysat_mod.verify_pysat_cnf,
            'classify_fn': pysat_mod.classify_pysat_error_types,
            'error_codes': pysat_mod.PYSAT_ERROR_TYPE_CODES,
            'fix_fns': [(pysat_mod.try_import_fix, 'Import fix')],
            'correct_path': PYSAT_CORRECT_PROMPT,
            'code_expl': pysat_mod._PYSAT_CODE_EXPLANATIONS,
            'code_guid': pysat_mod._PYSAT_CODE_GUIDANCE,
        }
    if cnf_format == 'cpmpy':
        from . import cpmpy_eval as cpmpy_mod
        return {
            'verify_fn': cpmpy_mod.verify_cpmpy_cnf,
            'classify_fn': cpmpy_mod.classify_cpmpy_error_types,
            'error_codes': cpmpy_mod.CPMPY_ERROR_TYPE_CODES,
            'fix_fns': [
                (cpmpy_mod.try_import_fix, 'Import fix'),
                (cpmpy_mod.try_boolvar_name_fix, 'Boolean variable name'),
            ],
            'correct_path': CPMPY_CORRECT_PROMPT,
            'code_expl': cpmpy_mod._CPMPY_CODE_EXPLANATIONS,
            'code_guid': cpmpy_mod._CPMPY_CODE_GUIDANCE,
        }
    if cnf_format == 'sympy':
        from . import sympy_eval as sympy_mod
        return {
            'verify_fn': sympy_mod.verify_sympy_cnf,
            'classify_fn': sympy_mod.classify_sympy_error_types,
            'error_codes': sympy_mod.SYMPY_ERROR_TYPE_CODES,
            'fix_fns': [(sympy_mod.try_import_fix, 'Import fix')],
            'correct_path': SYMPY_CORRECT_PROMPT,
            'code_expl': sympy_mod._SYMPY_CODE_EXPLANATIONS,
            'code_guid': sympy_mod._SYMPY_CODE_GUIDANCE,
        }
    from .dimacs import classify_error_types
    return {
        'verify_fn': verify_cnf,
        'classify_fn': classify_error_types,
        'error_codes': None,
        'fix_fns': None,
        'correct_path': None,
        'code_expl': None,
        'code_guid': None,
    }


def bind_sample_verifier(verify_fn, cnf_format: str, variable_names, primary_num_vars):
    """Bind authoritative per-sample mapping/count metadata to a verifier."""
    if cnf_format in {'nat', 'cpmpy', 'sympy'}:
        if variable_names is None:
            raise ValueError(
                f'{cnf_format} evaluation requires an authoritative variable mapping'
            )
        names = tuple(variable_names)
        if primary_num_vars is not None:
            names = names[:primary_num_vars]
        bound = partial(verify_fn, variable_names=names)
    elif cnf_format in {'dimacs', 'pysat'} and primary_num_vars is not None:
        bound = partial(verify_fn, primary_num_vars=primary_num_vars)
    else:
        bound = verify_fn

    if cnf_format in _VERIFY_TIMEOUT_FORMATS:
        inner = bound

        def bound(text, llm_response=True):
            try:
                return _run_hard_timeout(
                    inner,
                    (text, llm_response),
                    timeout=_VERIFY_HARD_TIMEOUT_SECONDS,
                    label=f'{cnf_format} verification',
                )
            except TimeoutError:
                error_message = (
                    '[ERROR]: Verification timed out after '
                    f'{_VERIFY_HARD_TIMEOUT_SECONDS}s — likely a pathological '
                    'prediction triggering unbounded parsing/execution '
                    '(treated as INVALID, not a crash)\n'
                )
                return (
                    CNFFormula(num_vars=None, num_clauses=None, clauses=[], raw=text),
                    error_message,
                    CorrectionStatus.INVALID,
                )
            except RuntimeError as exc:
                error_message = f'[ERROR]: Verification subprocess failed: {exc}\n'
                return (
                    CNFFormula(num_vars=None, num_clauses=None, clauses=[], raw=text),
                    error_message,
                    CorrectionStatus.INVALID,
                )

    cache = {}

    @wraps(verify_fn)
    def memoized(text, llm_response=True):
        key = (text, bool(llm_response))
        if key not in cache:
            cache[key] = bound(text, llm_response)
        return cache[key]

    memoized._verification_cache = cache
    return memoized
