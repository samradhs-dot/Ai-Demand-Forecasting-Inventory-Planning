"""Create reproducible, entirely fictional daily sales and inventory data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
PRODUCTS = [
    ('GB100', 'Garden Storage Box', 42, 14, 240, 80, 32, 0.24),
    ('PC200', 'Patio Chair Set', 26, 10, 35, 100, 55, 0.24),
    ('OC300', 'Outdoor Cabinet', 19, 21, 800, 95, 70, 0.24),
    ('DB400', 'Deck Box', 33, 7, 280, 75, 40, 0.24),
    ('GS500', 'Garden Shed', 12, 14, 0, 140, 150, 0.24),
]


def promotion_for_date(date, product_index):
    """A known fictional promotion calendar, available before the forecast date."""
    return int((pd.Timestamp(date).dayofyear + product_index * 11) % 60 < 7)


def generate():
    rng = np.random.default_rng(42)
    dates = pd.date_range(end='2026-12-21', periods=731, freq='D')
    rows = []
    for i, (sku, name, base, *_rest) in enumerate(PRODUCTS):
        for day, date in enumerate(dates):
            promo = promotion_for_date(date, i)
            season = 1 + 0.38 * np.sin(2 * np.pi * (date.dayofyear - 80) / 365.25)
            weekend = 1.15 if date.dayofweek >= 5 else 1.0
            growth = 1 + 0.08 * day / 730
            expected = base * season * weekend * growth * (1.38 if promo else 1)
            demand = max(0, int(round(expected + rng.normal(0, base * 0.10))))
            rows.append((date, sku, name, demand, promo))
    history = pd.DataFrame(rows, columns=['date', 'sku', 'product', 'demand', 'promotion'])
    inventory = pd.DataFrame([
        dict(sku=p[0], product=p[1], lead_time_days=p[3], on_hand=p[4],
             order_cost=p[5], unit_cost=p[6], annual_holding_rate=p[7],
             on_order=0, backorders=0) for p in PRODUCTS
    ])
    return history, inventory


def save_data():
    DATA.mkdir(exist_ok=True)
    history, inventory = generate()
    history.to_csv(DATA / 'sales_history.csv', index=False, date_format='%Y-%m-%d')
    inventory.to_csv(DATA / 'inventory_snapshot.csv', index=False)
    return history, inventory


if __name__ == '__main__':
    h, _ = save_data()
    print(f'Created {len(h):,} synthetic daily records across {h.sku.nunique()} products.')
