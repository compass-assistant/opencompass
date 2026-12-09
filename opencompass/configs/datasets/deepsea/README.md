# DeepSEA

DeepSEA is a zero-shot multilingual benchmark over MGSM, IndoMMLU, XQuAD,
CrossSum, and WMT24++ for English and twelve Southeast Asian languages.

## Data

The executable data comes from
`https://github.com/google-research/deep-sea` at revision
`75b6de8bbb5b25b29600f7bd46844c08d96adf45`. The five repository files are
`data/mgsm.zip`, `data/indommlu.zip`, `data/xquad.zip`, `data/crosssum.zip`,
and `data/wmt24.zip`. Every archive is password-protected with the public
literal `DeepSEA_Bench_2026` and contains one root `<task>.json` file.

When no override is supplied, each loader caches its encrypted archive at
`${COMPASS_DATA_CACHE:-~/.cache/opencompass}/deepsea/<revision>/<task>.zip`.
If that file is absent, the loader downloads the revision-pinned repository
ZIP with OpenCompass's `download_url` utility. The archive remains encrypted
on disk and is decrypted only in memory by the loader.

Operators can instead point `COMPASSISTANT_DATASET_MANIFEST` at the downloaded
dataset manifest, set `DEEPSEA_MGSM_PATH`, `DEEPSEA_INDOMMLU_PATH`,
`DEEPSEA_XQUAD_PATH`, `DEEPSEA_CROSSSUM_PATH`, and `DEEPSEA_WMT24_PATH` to the
five ZIP files, or set `COMPASS_DATA_CACHE` to the parent of a pre-populated
`deepsea/<revision>/` tree.

## Attribution

The prompt text, parsers, and scoring rules are ported from the DeepSEA
repository above. Portions are Copyright 2026 Google LLC and licensed under
the Apache License, Version 2.0.

The stable configuration is `deepsea_gen.py`. An ordered subset can be supplied
through `DEEPSEA_SUBSET_FILE`; otherwise the complete pinned test splits are
used.
