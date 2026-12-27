"""Regression for Arrow serialization of the V8.2 evidence comparison UI."""
import copy
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa

from detection import simple_experiment_ui as ui
from detection.ui_display import arrow_safe_records
from test_baseline_result_ui import Recorder


class ArrowDisplayTests(unittest.TestCase):
    def test_actual_evidence_effect_view_preserves_csv_numbers(self):
        on = {'name': 'on', 'folder': Path('.'), 'config': {}}
        off = {'name': 'off', 'config': {}}
        cost = {
            'api_calls': {'off': 160, 'on': 320, 'delta': 160},
            'prompt_tokens': {'off': 12000, 'on': None, 'delta': None},
            'review_rate': {'off': 151 / 160, 'on': 0.5, 'delta': 0.5 - 151 / 160},
        }
        effect = {
            'metrics': {k: {'off': .8, 'on': .85, 'delta': .05}
                        for k, _ in ui.results.EFFECT_METRICS},
            'paired': {'fixed': 8, 'regressed': 0,
                       'paper_cluster_bootstrap_ci95': [0, .1],
                       'mcnemar_exact_image_level_p': .01},
            'per_class': {'AI': {'fixed': 8, 'regressed': 0}},
            'cost': cost, 'n': 160, 'changed_predictions': 8,
            'off_run': 'off', 'on_run': 'on', 'stage': 'test',
        }
        before = copy.deepcopy(effect)
        fake = Recorder()
        with patch.object(ui, 'st', fake), \
             patch.object(ui.results, 'version_overview', return_value=[]), \
             patch.object(ui.results, 'human_evidence_pairs', return_value=[(on, off)]), \
             patch.object(ui.results, 'evidence_effect', return_value=effect), \
             patch.object(ui.v7, 'load_json', return_value={}):
            ui.agent_effect(on, [on, off], 'test')
        display = next(e[1] for e in fake.events if e[0] == 'dataframe'
                       and isinstance(e[1], pd.DataFrame) and '项目' in e[1])
        # This is the same Arrow conversion that originally failed.
        arrow = pa.Table.from_pandas(display, preserve_index=False)
        self.assertEqual(arrow['关闭'].to_pylist(), ['160', '12000', '94.38%'])
        self.assertEqual(arrow['开启'].to_pylist(), ['320', None, '50.00%'])
        self.assertEqual(arrow['变化'].to_pylist(), ['160', None, '-44.38 pp'])
        export = next(e[2] for e in fake.events if e[0] == 'download_button'
                      and e[3] == 'human_evidence_effect.csv')
        csv = pd.read_csv(io.BytesIO(export))
        self.assertEqual(csv.loc[0, 'api_calls_off'], 160)
        self.assertAlmostEqual(csv.loc[0, 'review_rate_off'], 151 / 160)
        self.assertTrue(pd.isna(csv.loc[0, 'prompt_tokens_on']))
        self.assertEqual(effect, before)

    def test_historical_mixed_records_keep_compatible_columns(self):
        rows = [{'count': 1, 'status': 'ok', 'legacy': 1, 'nested': {'a': 1}},
                {'count': 2, 'status': 'error', 'legacy': '94.38%', 'nested': 'old'},
                {'count': 3, 'status': 'ok', 'legacy': None, 'nested': None}]
        before = copy.deepcopy(rows)
        frame = arrow_safe_records(rows)
        arrow = pa.Table.from_pandas(frame, preserve_index=False)
        self.assertEqual(arrow['legacy'].to_pylist(), ['1', '94.38%', None])
        self.assertTrue(pa.types.is_integer(arrow['count'].type))
        self.assertEqual(rows, before)

    def test_empty_and_already_compatible(self):
        self.assertTrue(arrow_safe_records([]).empty)
        original = pd.DataFrame({'n': [1, 2], 'rate': [0.5, None], 'name': ['a', 'b']})
        pd.testing.assert_frame_equal(original, arrow_safe_records(original))


if __name__ == '__main__':
    unittest.main()
