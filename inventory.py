"""Transparent, illustrative inventory rules; no real purchase orders are placed."""
from math import ceil, sqrt
from statistics import NormalDist
import numpy as np
import pandas as pd


def calculate_plan(snapshot, forecasts, errors, history, service_level=0.95):
    if not 0.5 < service_level < 1:
        raise ValueError('Service level must be between 50% and 100%, exclusively.')
    z = NormalDist().inv_cdf(service_level)
    result = []
    for row in snapshot.to_dict('records'):
        sku = row['sku']
        f = forecasts.loc[forecasts.sku == sku].sort_values('date')
        lead = int(row['lead_time_days'])
        if lead < 1 or lead > len(f):
            raise ValueError('Lead time must be covered by the forecast horizon.')
        if row['unit_cost'] <= 0 or row['annual_holding_rate'] <= 0 or row['order_cost'] < 0:
            raise ValueError('Cost inputs must be valid and holding cost must be positive.')
        if min(row['on_hand'], row['on_order'], row['backorders']) < 0:
            raise ValueError('Stock, orders and backorders must be nonnegative.')
        daily = float(f.forecast.mean())
        sigma = float(errors.set_index('sku').loc[sku, 'error_std'])
        safety = ceil(z * sigma * sqrt(lead))
        lead_demand = float(f.forecast.iloc[:lead].sum())
        reorder = ceil(lead_demand + safety)
        position = int(row['on_hand'] + row['on_order'] - row['backorders'])
        annual = float(history.loc[history.sku == sku].sort_values('date').tail(365).demand.sum())
        eoq = ceil(sqrt(2 * annual * row['order_cost'] / (row['unit_cost'] * row['annual_holding_rate'])))
        replenish = position <= reorder
        quantity = max(eoq, reorder - position) if replenish else 0
        if row['on_hand'] == 0 and daily > 0:
            status = 'Out of stock'
        elif position < lead_demand:
            status = 'Shortage risk'
        elif replenish:
            status = 'Reorder now'
        elif position > float(f.forecast.sum()) + safety:
            status = 'Above 30-day target'
        else:
            status = 'Healthy'
        days_cover = float(row['on_hand'] / daily) if daily > 0 else None
        result.append(dict(**row, daily_forecast=round(daily, 2),
            forecast_30_days=round(float(f.forecast.sum()), 1),
            lead_time_demand=round(lead_demand, 1), safety_stock=safety,
            reorder_point=reorder, inventory_position=position, eoq=eoq,
            recommended_order=quantity, days_cover=round(days_cover, 1) if days_cover is not None else None,
            status=status, service_level=service_level))
    return pd.DataFrame(result)


if __name__ == '__main__':
    from build_project import build
    build()
