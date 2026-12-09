# CultureLens

CultureLens is the behavioural benchmark from *The Culture Within: Towards
Mechanistic Understanding of Cultural Reasoning in LLMs*.  This integration
implements the eight default evidence conditions in both constrained A/B and
unconstrained free-generation regimes.

## Data

Place the four public, non-gated split files in one directory and point the
`path` entry in `culturelens_llmjudge_gen_7a3f9c.py` at it:

- `train.json` (5,984 records)
- `validation.json` (480 records)
- `test_seen.json` (1,675 records)
- `test_unseen.json` (1,122 records)

The files are identified by repository relative paths under
`data/processed/culturelens/splits/` at commit
`0d00f3c37ecd34e450fed2cc339800d8ff848bd3` of
`MichiganNLP/culturelens`, and by revision
`d92651e997fa46c65155c54c469d6d3b1b06bc39` on Hugging Face.  The splits are
disjoint and total 9,261 unique records across 75 countries; 3,495 records have
non-null `scenario.value_evidence` and are the only records eligible for
`value_only`, `country_value`, and `country_value_norm`.

## Scoring

Constrained rows are scored by exact match against the deterministic
md5-based option shuffle.  Empty or unparseable constrained answers use the
official one-shot answer-only recovery with finite A/B decoding.  Unconstrained
rows are scored by the grounded judge prompt copied verbatim from
`prompts/behavioral_evaluation/judge.txt`; set the judge transport with
`OC_JUDGE_MODEL`, `OC_JUDGE_API_KEY`, and `OC_JUDGE_API_BASE`.
Both logical Judge identities are constructed from these settings when this
catalog configuration is run directly.

Each frozen invocation runs both logical Judge evaluations requested by the
benchmark against the injected Judge transport and reports every judge's
aligned, lenient, judged_n, and coverage values.  The exported `aligned` score
is the arithmetic mean of the two judges' aligned fractions, and no raw labels
are pooled.  No macro-average across conditions is taken.

Smoke runs use the native per-dataset `reader_cfg.test_range` selection.  A
Core-frozen ordered subset is preserved rather than replaced by a separate
global sample limit.

## Model configuration

The evaluated model must be constructed as `CultureLensOpenAISDK`, not as the
ordinary `OpenAISDK` wrapper.  `CultureLensGenInferencer` carries a logical
sample, subcall and evaluation-round identity through each native request by
calling the adapter's `set_call_queue` method and passing `call_contexts` to
`generate`; those interfaces are not available on standard model
configurations.  The adapter otherwise preserves the native OpenAI Chat
Completions call.

Start from `opencompass/configs/models/culturelens/openai_sdk.py`, changing the
model `path` and `abbr` as needed.  The recipe reads the API key from
`OPENAI_API_KEY`, uses the benchmark's fixed generation settings, and sets
request concurrency and native-client retry attempts to the shared values.
For a Qwen checkpoint, add
`extra_body={'chat_template_kwargs': {'enable_thinking': False}}` to preserve
the benchmark's thinking-disabled behavior.

```bash
python run.py \
  --models openai_sdk \
  --datasets culturelens_llm_judge_gen \
  --work-dir outputs/culturelens
```

The catalog builds each logical Judge configuration at evaluation time from
`OC_JUDGE_MODEL`, `OC_JUDGE_API_KEY`, and `OC_JUDGE_API_BASE`.  Configuration
parsing itself therefore works with or without those variables set; an
unconstrained evaluation still requires a configured Judge.
