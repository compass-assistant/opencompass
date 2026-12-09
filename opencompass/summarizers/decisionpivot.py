"""Native OpenCompass summarizer for DecisionPivot's core aggregate."""

import json
import os
import os.path as osp
from datetime import datetime

from opencompass.datasets.decisionpivot import CORE_FAMILIES, aggregate_core
from opencompass.summarizers.default import DefaultSummarizer


class DecisionPivotSummarizer(DefaultSummarizer):
    """Run the benchmark's 13-family aggregate in the native CLI pipeline."""

    def summarize(
            self,
            output_path: str = None,
            time_str: str = datetime.now().strftime('%Y%m%d_%H%M%S')):
        raw_results, _, _, _ = self._pick_up_results()
        core_by_model = {}
        for model_abbr in self.model_abbrs:
            family_results = {}
            for family in CORE_FAMILIES:
                result = raw_results[model_abbr].get(
                    f'decisionpivot-{family}')
                if result is not None:
                    family_results[family] = result
            core_by_model[model_abbr] = aggregate_core(family_results)
        summary_dir = osp.join(self.work_dir, 'summary')
        os.makedirs(summary_dir, exist_ok=True)
        with open(osp.join(summary_dir, 'decisionpivot_core.json'),
                  'w', encoding='utf-8') as handle:
            json.dump({'models': core_by_model}, handle,
                      ensure_ascii=False, indent=1)
        return super().summarize(output_path=output_path, time_str=time_str)
