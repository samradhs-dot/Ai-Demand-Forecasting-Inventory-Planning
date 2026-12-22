"""Real-model and Streamlit tests. Require the packages in requirements.txt.

These tests never substitute another estimator for XGBoost. A missing package
is an explicit skip, not a passing end-to-end result.
"""
import importlib.util
from pathlib import Path
import unittest
import pandas as pd
from generate_data import ROOT

HAS_PACKAGES = all(importlib.util.find_spec(name) is not None
                   for name in ['xgboost','streamlit','plotly'])


@unittest.skipUnless(HAS_PACKAGES, 'Install requirements.txt to run actual XGBoost and Streamlit integration tests.')
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from build_project import build
        cls.manifest = build()

    def test_actual_xgboost_outputs_and_saved_bundle(self):
        from planner import load_bundle, scenario, export_plan
        bundle = load_bundle()
        self.assertEqual(self.manifest['model'],'XGBoost')
        self.assertEqual(self.manifest['forecast_rows'],150)
        self.assertTrue(all(c['passed'] for c in self.manifest['checks']))
        self.assertEqual(len(bundle['backtests']),450)
        self.assertEqual(bundle['metrics'].iloc[0]['model'],'XGBoost')
        low,high = scenario(bundle,.95),scenario(bundle,.99)
        self.assertTrue((high.safety_stock >= low.safety_stock).all())
        self.assertTrue((high.reorder_point >= low.reorder_point).all())
        from io import StringIO
        exported = pd.read_csv(StringIO(export_plan(high).decode('utf-8-sig')))
        self.assertEqual(len(exported),5)
        self.assertTrue(exported.service_level.eq(.99).all())

    def test_streamlit_controls_and_tabs(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT/'app.py'), default_timeout=180).run()
        self.assertEqual(len(at.exception),0)
        self.assertEqual(len(at.error),0)
        self.assertEqual(len(at.tabs),4)
        self.assertEqual([tab.label for tab in at.tabs],
                         ['Inventory Overview','Demand Forecasting','Replenishment Planning','Model Performance'])
        at.slider(key='service').set_value(99).run()
        self.assertEqual(len(at.exception),0)
        self.assertEqual(at.slider(key='service').value,99)
        at.selectbox(key='product').set_value('PC200').run()
        self.assertEqual(len(at.exception),0)
        self.assertTrue(any('Patio Chair Set' in text.value for text in at.subheader))
        at.select_slider(key='display_days').set_value(7).run()
        self.assertEqual(len(at.exception),0)
        self.assertTrue(any('Next 7 days' in metric.label for metric in at.metric))


if __name__ == '__main__':
    unittest.main()
