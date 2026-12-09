"""Ordered variable contract for auto-nesy-bench samples."""

from __future__ import annotations

import keyword
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Sequence

_NAT_OPERATOR_NAMES = frozenset({'AND', 'OR', 'NOT'})
_FORMAT_HELPER_NAMES = frozenset(
    {
        'CNF', 'IDPool', 'CardEnc', 'PBEnc', 'sys', 'pysat', 'cnf', 'encoded',
        'cp', 'cpmpy', 'boolvar', 'constraints', 'model', 'solver',
        'Symbol', 'symbols', 'sympy', 'to_cnf', 'And', 'Or', 'Not',
        'expr', 'cnf_expr', 'DimacsMapping', 'DimacsFormula',
        'to_dimacs_formula', '_dimacs_literal', '_EXPECTED_VARIABLE_NAMES',
        '_EXPECTED_VARIABLE_NAME_SET', '_ORIGINAL_SYMBOL_NEW',
        '_validated_symbol_new',
        'CPM_pysat', 'get_variables', 'json',
        '_print_dimacs',
    }
)


def _is_portable_variable_name(name: str) -> bool:
    return (
        name.isascii()
        and name.isidentifier()
        and not keyword.iskeyword(name)
        and name not in _NAT_OPERATOR_NAMES
        and name not in _FORMAT_HELPER_NAMES
        and not (name.startswith('BV') and name[2:].isdigit())
    )


@dataclass(frozen=True)
class VariableSpec:
    """Immutable ordered variable contract for one dataset sample."""

    source_names: tuple[str, ...]
    variable_names: tuple[str, ...]
    mapping_version: int = 1
    primary_num_vars_override: Optional[int] = None

    def __post_init__(self) -> None:
        source_names = tuple(self.source_names)
        variable_names = tuple(self.variable_names)
        object.__setattr__(self, 'source_names', source_names)
        object.__setattr__(self, 'variable_names', variable_names)
        if not source_names:
            raise ValueError('VariableSpec requires at least one variable')
        if len(source_names) != len(variable_names):
            raise ValueError('VariableSpec source and output names must have equal length')
        for label, names in (('source', source_names), ('output', variable_names)):
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError(f'VariableSpec {label} names must be nonempty strings')
        if len(set(source_names)) != len(source_names):
            raise ValueError('VariableSpec source names must be unique')
        if len(set(variable_names)) != len(variable_names):
            raise ValueError('VariableSpec output names must be unique')
        if not all(_is_portable_variable_name(name) for name in variable_names):
            raise ValueError('VariableSpec output names must be portable identifiers')
        if self.mapping_version != 1:
            raise ValueError('Unsupported VariableSpec mapping_version')
        override = self.primary_num_vars_override
        if override is not None:
            if isinstance(override, bool) or not isinstance(override, int):
                raise ValueError('VariableSpec primary_num_vars_override must be an integer')
            if not (1 <= override <= len(variable_names)):
                raise ValueError(
                    'VariableSpec primary_num_vars_override must be between 1 and '
                    f'{len(variable_names)} (got {override})'
                )

    @classmethod
    def from_source_names(
        cls, source_names: Sequence[str], primary_num_vars: Optional[int] = None
    ) -> 'VariableSpec':
        names = tuple(source_names)
        if not names or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ValueError('VariableSpec source names must be nonempty strings')
        output_names = (
            names
            if all(_is_portable_variable_name(name) for name in names)
            else tuple(f'x{i}' for i in range(1, len(names) + 1))
        )
        return cls(
            source_names=names,
            variable_names=output_names,
            primary_num_vars_override=primary_num_vars,
        )

    @property
    def primary_num_vars(self) -> int:
        if self.primary_num_vars_override is not None:
            return self.primary_num_vars_override
        return len(self.variable_names)

    @property
    def uses_aliases(self) -> bool:
        return self.source_names != self.variable_names

    @property
    def name_to_dimacs(self) -> Mapping[str, int]:
        return MappingProxyType(
            {name: index for index, name in enumerate(self.variable_names, start=1)}
        )
