# DecisionPivot core track

This integration evaluates the 13 generated core families of
[StartLux DecisionPivot](https://huggingface.co/datasets/startlux-models/DecisionPivot)
at the pinned revision `b6a65d303f3f8689d293869aff3db41f944984c6`.
It uses the official chat prompt and reply parser from the pinned
`runner/chat/common.py`, and the deterministic metrics, grouped bootstrap and
13-family pair-accuracy aggregation from `scoring/score.py`.

The 26 `tasks/<family>/{items.jsonl,task.json}` files are loaded from
`COMPASSISTANT_DATASET_MANIFEST` when that environment variable is set, or
from the pinned Hugging Face repository otherwise.  All 7,800 items are
evaluation-only data.  The code is adapted from the Apache-2.0 licensed
DecisionPivot implementation; the generated core items are CC BY 4.0.  The
applicable upstream NOTICE is reproduced in `NOTICE` in this directory,
including Copyright 2026 StartLux Labs.
Alignment and smoke scopes are applied through the native
`reader_cfg.test_range` field, preserving source item order.

`opencompass/configs/models/decisionpivot/decisionpivot_chat.py` provides the
OpenAI-compatible chat model configuration used by
`examples/eval_decisionpivot.py`.
