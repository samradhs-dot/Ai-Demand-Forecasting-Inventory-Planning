"""XGBoost models and genuine fixed-origin, recursive 30-day backtests.

Training uses past demand only. Forecast windows never consume future actuals.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from generate_data import PRODUCTS, promotion_for_date

MODEL_NAME = 'XGBoost'
FEATURES = ['annual_sin', 'annual_cos', 'weekday', 'weekend', 'promotion',
            'time_index', 'lag_7', 'lag_14', 'lag_28', 'mean_7', 'mean_28']
PRODUCT_INDEX = {p[0]: i for i, p in enumerate(PRODUCTS)}
EPOCH = pd.Timestamp('2024-01-01')


def make_model():
    # Lazy import lets the independent arithmetic/feature tests run without XGBoost.
    from xgboost import XGBRegressor
    return XGBRegressor(
        objective='reg:squarederror', n_estimators=300, max_depth=4,
        learning_rate=0.04, min_child_weight=5, subsample=0.9,
        colsample_bytree=0.9, reg_lambda=4, tree_method='hist',
        n_jobs=2, random_state=42, verbosity=0,
    )


def features(date, promotion, previous):
    """previous ends the day BEFORE the date being predicted."""
    date = pd.Timestamp(date)
    if len(previous) < 28:
        raise ValueError('At least 28 prior daily observations are required.')
    angle = 2 * np.pi * date.dayofyear / 365.25
    return [np.sin(angle), np.cos(angle), date.dayofweek, int(date.dayofweek >= 5),
            int(promotion), (date - EPOCH).days, previous[-7], previous[-14],
            previous[-28], np.mean(previous[-7:]), np.mean(previous[-28:])]


def train_and_forecast(history, horizon=30, model_factory=None):
    if not isinstance(horizon, int) or not 1 <= horizon <= 30:
        raise ValueError('Forecast horizon must be an integer between 1 and 30 days.')
    if history.empty:
        raise ValueError('Sales history is empty.')
    factory = model_factory if model_factory is not None else make_model
    result = []
    for sku, group in history.groupby('sku', sort=True):
        group = group.sort_values('date').copy()
        if sku not in PRODUCT_INDEX:
            raise ValueError(f'Unknown product: {sku}')
        if len(group) < 90:
            raise ValueError(f'{sku}: at least 90 days of history are required.')
        if not group.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
            raise ValueError(f'{sku}: history must have one observation per day without gaps.')
        observed = group.demand.to_numpy(dtype=float)
        if not np.isfinite(observed).all() or (observed < 0).any():
            raise ValueError('Historical demand must be finite and nonnegative.')
        X = [features(group.iloc[j].date, group.iloc[j].promotion, observed[:j])
             for j in range(28, len(group))]
        model = factory()
        model.fit(np.asarray(X, dtype=np.float32), observed[28:])
        previous = observed.tolist()
        origin = group.date.max()
        for date in pd.date_range(origin + pd.Timedelta(days=1), periods=horizon):
            promo = promotion_for_date(date, PRODUCT_INDEX[sku])
            raw = float(model.predict(np.asarray([features(date, promo, previous)], dtype=np.float32))[0])
            if not np.isfinite(raw):
                raise ValueError('The forecasting model returned a non-finite prediction.')
            predicted = max(0.0, raw)
            result.append(dict(date=date, sku=sku, forecast=predicted,
                               promotion=promo, forecast_origin=origin))
            # This value, rather than any future actual sale, supplies later lags.
            previous.append(predicted)
    return pd.DataFrame(result)


def forecast_at_origin(history, cutoff, horizon=30, model_factory=None):
    """The single evaluation boundary: trim all inputs before fitting models."""
    training = history.loc[history.date <= pd.Timestamp(cutoff)].copy()
    return train_and_forecast(training, horizon, model_factory)


def wmape(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Actual and predicted arrays must be finite and have matching shapes.')
    denominator = np.abs(actual).sum()
    return float(np.abs(actual - predicted).sum() / denominator * 100) if denominator else None


def backtest(history):
    """Three nonoverlapping 30-day tests, with an expanding training window."""
    last_date = history.date.max()
    scored = []
    for offset in [90, 60, 30]:
        cutoff = last_date - pd.Timedelta(days=offset)
        training = history.loc[history.date <= cutoff].copy()
        predicted = forecast_at_origin(history, cutoff)
        # Actual target values are introduced ONLY after all 30 days are predicted.
        rows = predicted.merge(history[['date', 'sku', 'demand']],
                               on=['date', 'sku'], validate='one_to_one')
        rows['historical_average'] = rows.sku.map(training.groupby('sku').demand.mean())
        for sku, group in training.groupby('sku'):
            last_week = group.sort_values('date').demand.iloc[-7:].to_numpy()
            mask = rows.sku == sku
            rows.loc[mask, 'seasonal_naive'] = np.resize(last_week, mask.sum())
        rows['cutoff'] = cutoff
        scored.append(rows)
    predictions = pd.concat(scored, ignore_index=True)
    metrics = []
    for label, column in [(MODEL_NAME, 'forecast'), ('Historical average', 'historical_average'),
                          ('Seasonal naive (last week)', 'seasonal_naive')]:
        metrics.append(dict(model=label, wmape=wmape(predictions.demand, predictions[column]),
                            mae=float(mean_absolute_error(predictions.demand, predictions[column]))))
    per_product = []
    for sku, group in predictions.groupby('sku'):
        error = group.demand - group.forecast
        per_product.append(dict(sku=sku, wmape=wmape(group.demand, group.forecast),
            error_std=float(error.std(ddof=1)),
            bias_pct=float((group.forecast - group.demand).sum() / group.demand.sum() * 100)))
    return predictions, pd.DataFrame(metrics), pd.DataFrame(per_product)


if __name__ == '__main__':
    from build_project import build
    build()
