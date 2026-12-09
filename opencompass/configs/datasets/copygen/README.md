# CopyGen

CopyGen evaluates exact span reproduction on four released test domains:
Contract (141 rows), Literature (145), Code (229), and Random Sequence (250).
It uses the official two-message chat prompt and the official exact-match
scorer; no model judge is involved.

The data is the released test split from
<https://github.com/mbzuai-nlp/CopyGen/tree/4b52d1d702391eadc755a3068b0e72cce0cdd01b/data>.
Place the four files under a `COMPASS_DATA_CACHE` root using this layout:

```text
copygen/contract/test.jsonl
copygen/literature/test.jsonl
copygen/code/test.jsonl
copygen/random_sequence/test.jsonl
```

The evaluation groups are `copygen_contract`, `copygen_literature`,
`copygen_code`, and `copygen_random_sequence`.  The overall CopyGen score is
the equal-weight mean of the four per-domain exact-match rates.  The permanent
`opencompass/configs/summarizers/copygen.py` configuration defines that macro
average for the native summarizer.  The frozen reproduction launcher reuses
the same definition and exports the value produced by the native summarizer.

Use `CopyGenOpenAISDK` for the OpenAI-compatible model entry: it preserves the
official `choices[0].message.content` response semantics, assigns a stable
logical call ID to each request, and leaves completed empty responses as
empty candidates rather than regenerating them.

The frozen protocol requires a zero-temperature request with an unchanged
8192-token output budget and thinking disabled where the endpoint supports
it.  Define the operator-selected model, endpoint, credentials, and timeout in
a portable model config such as:

```python
# For example, save as configs/models/copygen_model.py.
from opencompass.models import CopyGenOpenAISDK

models = [
    dict(
        type=CopyGenOpenAISDK,
        abbr='copygen_model',
        path='<operator-selected-model>',
        openai_api_base='<operator-configured-base-url>',
        key='ENV',  # Reads OPENAI_API_KEY; or use the operator credential.
        timeout=3600,
        retry=99,
        max_workers=128,
        batch_size=128,
        # Keep mode='none' and leave at least 8192 output tokens plus the
        # preprocessor's 100-token reserve after the longest prompt.
        max_seq_len=262144,
        tokenizer_path='gpt-4',
        max_out_len=8192,
        temperature=0.0,
        openai_extra_kwargs={'temperature': 0.0},
        mode='none',
        extra_body={'thinking': {'type': 'disabled'}},
    )
]
```

Omit `extra_body` only when the selected endpoint does not support the
thinking extension.  The dataset configuration already supplies the same
8192-token `max_out_len` to the native inferencer.

```bash
python run.py --models copygen_model --datasets copygen_gen --summarizer copygen
```
