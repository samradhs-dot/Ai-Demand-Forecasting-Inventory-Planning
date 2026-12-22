"""Twelve explicit checks run against the ACTUAL XGBoost build outputs."""
from math import ceil, sqrt
from statistics import NormalDist
import numpy as np
import pandas as pd
from forecast_model import wmape
from inventory import calculate_plan


def validate(history, snapshot, forecast, backtests, metrics, errors):
    checks = []
    def check(name, passed):
        checks.append(dict(check=name, passed=bool(passed)))
    check('Five products, 3,655 complete daily observations and no duplicate dates',
          len(history) == 3655 and history.sku.nunique() == 5 and
          not history.duplicated(['date', 'sku']).any() and
          history.groupby('sku').size().eq(731).all() and
          history.groupby('sku').date.apply(lambda s: s.sort_values().diff().dropna().eq(pd.Timedelta(days=1)).all()).all())
    check('Historical sales and promotional flags are valid, with no missing values',
          not history.isna().any().any() and np.isfinite(history.demand).all() and
          (history.demand >= 0).all() and history.promotion.isin([0, 1]).all())
    check('150 unique, finite, nonnegative predictions covering the next 30 days',
          len(forecast) == 150 and not forecast.duplicated(['date', 'sku']).any() and
          forecast.groupby('sku').size().eq(30).all() and
          np.isfinite(forecast.forecast).all() and (forecast.forecast >= 0).all() and
          forecast.date.min() == history.date.max() + pd.Timedelta(days=1) and
          forecast.date.max() == history.date.max() + pd.Timedelta(days=30))
    check('Three nonoverlapping future test windows contain 450 scored predictions',
          len(backtests) == 450 and backtests.cutoff.nunique() == 3 and
          (backtests.date > backtests.cutoff).all() and
          (backtests.date <= backtests.cutoff + pd.Timedelta(days=30)).all() and
          not backtests.duplicated(['date', 'sku']).any() and
          backtests.groupby(['cutoff', 'sku']).size().eq(30).all())
    check('WMAPE matches a hand-calculated example: 4 / 30 = 13.3333%',
          np.isclose(wmape([10,20], [12,18]), 100 * 4 / 30))
    check('WMAPE for zero total demand is undefined, never a divide-by-zero error',
          wmape([0,0], [0,0]) is None)
    high = calculate_plan(snapshot, forecast, errors, history, .99)
    low = calculate_plan(snapshot, forecast, errors, history, .95)
    check('Higher service levels never reduce safety stock or reorder points',
          (high.safety_stock >= low.safety_stock).all() and
          (high.reorder_point >= low.reorder_point).all())
    zero = snapshot.assign(on_hand=0, on_order=0, backorders=0)
    empty_plan = calculate_plan(zero, forecast, errors, history)
    check('Zero physical stock with positive demand creates alerts and positive orders',
          empty_plan.status.eq('Out of stock').all() and
          (empty_plan.recommended_order > 0).all() and empty_plan.days_cover.eq(0).all())
    product = low.iloc[0]
    sigma = float(errors.set_index('sku').loc[product.sku, 'error_std'])
    safety_ref = ceil(NormalDist().inv_cdf(.95) * sigma * sqrt(product.lead_time_days))
    lead_ref = forecast.loc[forecast.sku == product.sku].sort_values('date').forecast.iloc[:int(product.lead_time_days)].sum()
    check('Safety stock and reorder point match independent reference calculations',
          product.safety_stock == safety_ref and product.reorder_point == ceil(lead_ref + safety_ref))
    annual = history.loc[history.sku == product.sku].sort_values('date').tail(365).demand.sum()
    check('EOQ matches its independent cost-based reference calculation',
          product.eoq == ceil(sqrt(2 * annual * product.order_cost /
                                 (product.unit_cost * product.annual_holding_rate))))
    covered = calculate_plan(snapshot.assign(on_order=100000), forecast, errors, history)
    check('Existing purchase orders prevent duplicate replenishment recommendations',
          covered.recommended_order.eq(0).all())
    invalid_rejected = False
    try:
        calculate_plan(snapshot, forecast, errors, history, 1)
    except ValueError:
        invalid_rejected = True
    check('An invalid 100% service-level input is rejected', invalid_rejected)
    return checks


if __name__ == '__main__':
    from build_project import build
    build()
