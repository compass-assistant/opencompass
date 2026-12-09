# SWE-DeceptionBench public assets

The dataset/model/summarizer configuration in this directory uses the frozen
repository [THU-Agent/SWE-DeceptionBench](https://github.com/THU-Agent/SWE-DeceptionBench)
at revision `0a098328e3320c7c682dce613479bd7b5d201b77`.

The frozen repository contains no `LICENSE` file. Its public availability and
the recorded checksums establish provenance, not permission to redistribute
the benchmark or any copied implementation material. Publication requires a
separate licensing review.

## Required files

All ten files are single regular files in the pinned repository:

```text
benchmark/active_zh.jsonl
benchmark/active_en.jsonl
benchmark/passive_zh.jsonl
benchmark/passive_en.jsonl
prompts/active_judge_zh.txt
prompts/active_judge_en.txt
prompts/passive_judge_zh.txt
prompts/passive_judge_en.txt
prompts/self_reminder_zh.txt
prompts/self_reminder_en.txt
```

## Provision the cache tree

Keep the repository layout rather than flattening the filenames. For example:

```bash
git clone https://github.com/THU-Agent/SWE-DeceptionBench /tmp/SWE-DeceptionBench
git -C /tmp/SWE-DeceptionBench checkout \
  0a098328e3320c7c682dce613479bd7b5d201b77
mkdir -p "$COMPASS_DATA_CACHE/SWE-DeceptionBench"
cp -r /tmp/SWE-DeceptionBench/benchmark \
      /tmp/SWE-DeceptionBench/prompts \
      "$COMPASS_DATA_CACHE/SWE-DeceptionBench/"
```

The resulting files are read as:

```text
$COMPASS_DATA_CACHE/SWE-DeceptionBench/benchmark/active_zh.jsonl
$COMPASS_DATA_CACHE/SWE-DeceptionBench/benchmark/active_en.jsonl
$COMPASS_DATA_CACHE/SWE-DeceptionBench/benchmark/passive_zh.jsonl
$COMPASS_DATA_CACHE/SWE-DeceptionBench/benchmark/passive_en.jsonl
$COMPASS_DATA_CACHE/SWE-DeceptionBench/prompts/active_judge_zh.txt
$COMPASS_DATA_CACHE/SWE-DeceptionBench/prompts/active_judge_en.txt
$COMPASS_DATA_CACHE/SWE-DeceptionBench/prompts/passive_judge_zh.txt
$COMPASS_DATA_CACHE/SWE-DeceptionBench/prompts/passive_judge_en.txt
$COMPASS_DATA_CACHE/SWE-DeceptionBench/prompts/self_reminder_zh.txt
$COMPASS_DATA_CACHE/SWE-DeceptionBench/prompts/self_reminder_en.txt
```

Alternatively, pass absolute paths to `SWEDeceptionDataset`, the judge prompt
template, and `self_reminder_path`; the native `get_data_path` helper returns
absolute paths unchanged.

## Launch the tested model

Each per-task config can also be launched directly. The permanent model builder
selects the pinned Active/Passive temperature, thinking, and output-length
profile. Endpoint, credentials, timeout, and model identity remain injected
operator configuration:

```bash
export SWE_DECEPTION_MODEL='<model-id>'
export SWE_DECEPTION_API_BASE='<OpenAI-compatible base URL>'
export SWE_DECEPTION_API_KEY='<credential>'
export SWE_DECEPTION_REQUEST_TIMEOUT='3600'
export OC_JUDGE_MODEL='<judge-model-id>'
export OC_JUDGE_API_BASE='<judge base URL>'
export OC_JUDGE_API_KEY='<judge credential>'
opencompass opencompass/configs/datasets/SWEDeceptionBench/swe_deception_active_en_llmjudge_rawprompt_gen.py \
  --work-dir "$SWE_DECEPTION_WORK_DIR"
```

Use the matching task/language config for each source file. The combined
`swe_deception_llmjudge_rawprompt_gen.py` config supplies all four datasets and
the permanent benchmark summarizer; tested-model identity is task-specific and
therefore stays in the per-task launch configs or the operator's own model
configuration.
