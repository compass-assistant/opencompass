# MintEval runtime provenance

The modules under `runtime/`, `prompts.py`, and `primitives/` are vendored from
the MintEval v0 benchmark repository at commit
`54b9954baf87da643f05261e3f4534a522cd5700`:

- `minteval/engine.py`, `hist.py`, `indicators.py`, `tracking.py`, `data.py`,
  `metrics.py`, `prompts.py`, and `primitives/` are copied byte-for-byte.
- `runtime/sandbox.py` changes only process setup: the child imports `signal`
  before installing its audit hook, imports the vendored `runtime` package
  instead of the official `minteval` package, and writes derived NPZ/Numba
  caches to invocation-owned or temporary directories.  The AST policy,
  memory/CPU/wall limits, safe builtins, audit hook and execution semantics are
  unchanged.
- `pool.py`, `assembler.py`, and `complexity.py` are generation/pool-building
  helpers and are not used by scoring.  Reference programs are executed with
  the same `exec`/`run_backtest` path as `pool.compile_strategy`.

## Dataset acquisition

The loader uses these exact files from MintEval revision
`54b9954baf87da643f05261e3f4534a522cd5700`:

- `minteval-v0-tasks`: `results/tasks/tasks.jsonl`
  (`da9bf5bbe872f5a9575e7497fadf7ac5e4c06692058dfffe092cab2765f1a38e`)
- `minteval-v0-prompts`: `results/tasks/prompts.jsonl`
  (`45bd4758da789699134a0bc249568d8614f51c8f031a0676cc3f5fc9456c77f6`)
- `btcusdt-15m-2022-2023`: `data/prices/BTCUSDT_15m_2022_2023.csv`
  (`e85162e4b747b1017c990626fe49a4be6d23e5d93658383bfcd8426d46f9c62c`)

Their default download URLs are the corresponding `raw.githubusercontent.com`
files at that revision. On a cache miss the loader uses OpenCompass's
`download_url_to_file` helper and writes the files under
`$COMPASS_DATA_CACHE/minteval-v0/`, or
`~/.cache/opencompass/minteval-v0/` when `COMPASS_DATA_CACHE` is unset. The
frozen SHA-256 values are checked before use. Operators may instead set
`MINTEVAL_TASKS_PATH`, `MINTEVAL_PROMPTS_PATH`, and `MINTEVAL_PRICE_FILE` to
existing files; those local overrides take precedence.

The loader also retains each complete task and prompt object as `task_json`
and `prompt_json`, plus the named task diagnostics and `prompts.attempts`.
These fields are diagnostic/provenance copies and are never substituted into
the model-visible `messages` created from the exact frozen prompt.

The benchmark repository does not include an evidenced license file in the
inspected source tree.  Redistribution and licensing require human review.
