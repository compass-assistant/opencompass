"""Small logging helper shared by the auto-nesy-bench engine."""

import hashlib
import logging

_LOGGER = logging.getLogger('opencompass.auto_nesy_bench')

_LEVELS = {
    'DEBUG': logging.DEBUG,
    'INFO': logging.INFO,
    'WARNING': logging.WARNING,
    'ERROR': logging.ERROR,
    'CRITICAL': logging.CRITICAL,
}


def log(message: str, level: str = 'INFO') -> None:
    """Log one message at the benchmark engine boundary."""
    _LOGGER.log(_LEVELS.get(str(level).upper(), logging.INFO), message)


def auto_nesy_call_id(prompt, sample_id, stage, round_index) -> str:
    """Return a stable id for one logical sample/round/subcall request."""
    material = '\0'.join((
        str(sample_id),
        str(stage),
        str(int(round_index)),
        str(prompt).strip(),
    )).encode('utf-8')
    return 'auto-nesy-bench:' + hashlib.sha256(material).hexdigest()[:32]
