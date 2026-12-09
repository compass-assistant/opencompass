# Auto-Formalizing Neuro-Symbolic Predictors (auto-nesy-bench)

## Frozen source and data

The formula-level benchmark is the 18-task `auto-nesy-bench` suite from
`https://github.com/unitn-sml/auto-nesy-bench-code` at commit
`518b0d4f80dfd7690f17a6bd59df476f59f0e3c5`.  The selected scope is exactly the
72 committed files below; SATBench, DCP-Bench-Open and downstream SPL/SL data
are not used:

```
fonesy/data/auto-nesy-bench/inputs_detailed/<task>.txt
fonesy/data/auto-nesy-bench/inputs_non_detailed/<task>.txt
fonesy/data/auto-nesy-bench/targets/<task>.py
fonesy/data/auto-nesy-bench/targets/<task>.dimacs
```

Keep a full checkout, not only those data files.  The `mn-add` and `mn-mul`
oracles import `fonesy.utils.one_hot`, so the checkout root must remain
importable while the loader reads the oracle metadata.  The loader adds a
checkout root automatically when the data directory sits inside it, and also
honors `COMPASSISTANT_BENCHMARK_DIR` as an explicit checkout-root hint.

## Native data path

The configuration resolves the data directory in this order:

1. `AUTO_NESY_BENCH_DATA_DIR`, used unchanged when it is an absolute path.
2. `COMPASSISTANT_BENCHMARK_DIR/fonesy/data/auto-nesy-bench`.
3. The native `COMPASS_DATA_CACHE` resolution of the relative path
   `data/auto-nesy-bench`.

For a standalone checkout:

```bash
git clone https://github.com/unitn-sml/auto-nesy-bench-code
cd auto-nesy-bench-code
git checkout 518b0d4f80dfd7690f17a6bd59df476f59f0e3c5
export AUTO_NESY_BENCH_DATA_DIR="$PWD/fonesy/data/auto-nesy-bench"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export COMPASSISTANT_BENCHMARK_DIR="$PWD"
```

Alternatively, point the native cache root at the checkout's `fonesy`
directory; the configured relative path then resolves through
`get_data_path`:

```bash
export COMPASS_DATA_CACHE="$PWD/fonesy"
```

## Dependencies

The formula-level verifiers and model counter use the SAT/ApproxMC/CPMpy/SymPy
stack pinned by the upstream repository.  Install only that benchmark extra,
not the upstream training stack:

```bash
python -m pip install -e '.[auto-nesy-bench]'
# equivalent direct install
python -m pip install -r requirements/auto_nesy_bench.txt
```

The extra contains `python-sat>=1.9.dev2`, `pyapproxmc==4.1.24`,
`cpmpy>=1.0.0`, `pindakaas~=0.5` and `sympy==1.13.3`.  The upstream
`requirements.txt` also lists training-only packages such as `torch`, `vllm`,
`pysdd`, `libcirkit` and `klaycircuits`; the formula-level evaluation path does
not use them.

## License

The vendored parser, verifier, correction and model-counting engine and the 15
prompt templates are copied from the pinned BSD-3-Clause source.  Its copyright
notice, conditions and disclaimer are retained in
`opencompass/auto_nesy_bench_core/LICENSE`.
