"""Independent tests. Run: python -m unittest discover -s tests -v"""
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from generate_data import generate
from forecast_model import features, train_and_forecast, forecast_at_origin, wmape
from inventory import calculate_plan
from planner import export_plan


class KnownModel:
    """A deterministic test double, never used to build project results."""
    def fit(self, x, y): return self
    def predict(self, x): return np.array([7.0])


class DataTests(unittest.TestCase):
    def test_generated_data_is_complete_and_reproducible(self):
        a, snapshot_a = generate()
        b, snapshot_b = generate()
        pd.testing.assert_frame_equal(a,b)
        pd.testing.assert_frame_equal(snapshot_a,snapshot_b)
        self.assertEqual(len(a),3655)
        self.assertEqual(a.sku.nunique(),5)
        self.assertFalse(a.duplicated(['sku','date']).any())
        self.assertEqual(a.date.max(),pd.Timestamp('2026-12-21'))
        self.assertTrue(a.groupby('sku').date.apply(lambda s:s.diff().dropna().eq(pd.Timedelta(days=1)).all()).all())


class ForecastTests(unittest.TestCase):
    def test_feature_lags_and_averages_against_known_sequence(self):
        f=features('2026-01-01',0,list(range(1,29)))
        self.assertEqual(f[6:9],[22,15,1])
        self.assertEqual(f[9:],[25,14.5])

    def test_recursive_forecast_uses_predictions_for_future_lags(self):
        history,_=generate()
        sample=history.loc[history.sku=='GB100'].tail(90)
        captured=[]
        class CaptureModel(KnownModel):
            def predict(self,x):
                captured.append(x[0])
                return super().predict(x)
        result=train_and_forecast(sample,model_factory=CaptureModel)
        self.assertEqual(len(result),30)
        self.assertEqual(captured[7][6],7.0)
        self.assertEqual(captured[28][8],7.0)
        self.assertTrue(result.forecast.eq(7).all())

    def test_changing_future_actual_sales_cannot_change_forecasts(self):
        history,_=generate()
        sample=history.loc[history.sku=='GB100'].copy()
        cutoff=sample.date.max()-pd.Timedelta(days=30)
        changed=sample.copy()
        changed.loc[changed.date>cutoff,'demand']=999999
        # Capture training labels as well as predictions, so even a constant
        # predictor cannot hide a leak at the training cutoff.
        labels=[]
        class TrainingCapture(KnownModel):
            def fit(self,x,y):
                labels.append(y.copy())
                return self
        a=forecast_at_origin(sample,cutoff,model_factory=TrainingCapture)
        b=forecast_at_origin(changed,cutoff,model_factory=TrainingCapture)
        pd.testing.assert_frame_equal(a,b)
        np.testing.assert_array_equal(labels[0],labels[1])
        self.assertLess(labels[0].max(),999999)

    def test_negative_predictions_are_clipped_and_nonfinite_rejected(self):
        history,_=generate()
        sample=history.loc[history.sku=='GB100'].tail(90)
        class Negative(KnownModel):
            def predict(self,x):return np.array([-5.0])
        self.assertTrue(train_and_forecast(sample,model_factory=Negative).forecast.eq(0).all())
        class NotFinite(KnownModel):
            def predict(self,x):return np.array([np.nan])
        with self.assertRaises(ValueError):train_and_forecast(sample,model_factory=NotFinite)

    def test_wmape_reference_and_zero_demand(self):
        self.assertAlmostEqual(wmape([10,20],[12,18]),13.333333333)
        self.assertIsNone(wmape([0,0],[1,1]))
        with self.assertRaises(ValueError):wmape([1,2],[1])

    def test_horizon_and_daily_history_validation(self):
        history,_=generate()
        sample=history.loc[history.sku=='GB100'].tail(90)
        for horizon in [0,31,1.5]:
            with self.assertRaises(ValueError):train_and_forecast(sample,horizon,KnownModel)
        with self.assertRaises(ValueError):train_and_forecast(sample.iloc[:-1],model_factory=KnownModel)
        with self.assertRaises(ValueError):train_and_forecast(sample.drop(sample.index[10]),model_factory=KnownModel)


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.snapshot=pd.DataFrame([dict(sku='X',product='Example',lead_time_days=4,
            on_hand=10,on_order=5,backorders=3,order_cost=50,unit_cost=10,annual_holding_rate=.2)])
        self.forecast=pd.DataFrame(dict(sku=['X']*30,date=pd.date_range('2026-01-01',periods=30),forecast=[10.]*30))
        self.history=pd.DataFrame(dict(sku=['X']*365,date=pd.date_range('2025-01-01',periods=365),demand=[10]*365))
        self.error=pd.DataFrame([dict(sku='X',error_std=2)])

    def plan(self,snapshot=None,level=.95):
        return calculate_plan(self.snapshot if snapshot is None else snapshot,
                              self.forecast,self.error,self.history,level)

    def test_hand_calculated_reorder_and_order_quantity(self):
        p=self.plan().iloc[0]
        self.assertEqual(p.safety_stock,7)
        self.assertEqual(p.reorder_point,47)
        self.assertEqual(p.inventory_position,12)
        self.assertEqual(p.eoq,428)
        self.assertEqual(p.recommended_order,428)
        self.assertEqual(p.status,'Shortage risk')

    def test_service_level_monotonicity_and_invalid_values(self):
        self.assertGreaterEqual(self.plan(level=.99).iloc[0].safety_stock,self.plan().iloc[0].safety_stock)
        for invalid in [1,.5,float('nan')]:
            with self.assertRaises(ValueError):self.plan(level=invalid)

    def test_existing_orders_cover_demand_and_zero_stock_alerts(self):
        self.assertEqual(self.plan(self.snapshot.assign(on_order=10000)).iloc[0].recommended_order,0)
        p=self.plan(self.snapshot.assign(on_hand=0,on_order=0,backorders=0)).iloc[0]
        self.assertEqual(p.status,'Out of stock')
        self.assertEqual(p.days_cover,0)
        self.assertGreater(p.recommended_order,0)

    def test_zero_demand_no_divide_by_zero(self):
        self.forecast['forecast']=0.
        self.history['demand']=0
        self.error['error_std']=0.
        p=self.plan(self.snapshot.assign(on_hand=0,on_order=0,backorders=0)).iloc[0]
        self.assertIsNone(p.days_cover)
        self.assertEqual(p.recommended_order,0)

    def test_csv_export_matches_selected_plan_and_service_level(self):
        p=self.plan(level=.99)
        read=pd.read_csv(StringIO(export_plan(p).decode('utf-8-sig')))
        self.assertEqual(read.iloc[0].service_level,.99)
        self.assertEqual(read.iloc[0].recommended_order,p.iloc[0].recommended_order)


if __name__=='__main__':unittest.main()
