"""Reproduce the entire case study with: python build_project.py"""
import importlib.metadata
import json
import platform
from generate_data import ROOT, save_data
from forecast_model import backtest, train_and_forecast, MODEL_NAME
from inventory import calculate_plan
from evaluate import validate

OUTPUT = ROOT / 'outputs'
SCHEMA_VERSION = 1


def build():
    # Verify the real forecasting library is installed before generating outputs.
    import xgboost
    print('1/4 Generating fictional sales and inventory...', flush=True)
    history, snapshot = save_data()
    print('2/4 Running three chronological 30-day XGBoost backtests...', flush=True)
    tested, metrics, errors = backtest(history)
    print('3/4 Training final XGBoost models and predicting the next 30 days...', flush=True)
    forecast = train_and_forecast(history)
    plan = calculate_plan(snapshot, forecast, errors, history)
    print('4/4 Checking forecast outputs and inventory calculations...', flush=True)
    checks = validate(history, snapshot, forecast, tested, metrics, errors)
    manifest = dict(schema_version=SCHEMA_VERSION, model=MODEL_NAME,
        history_rows=len(history), products=int(history.sku.nunique()),
        forecast_rows=len(forecast), forecast_origin=str(history.date.max().date()),
        checks=checks, metrics=metrics.to_dict('records'),
        versions={'python': platform.python_version()})
    for name in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'streamlit', 'plotly']:
        try:
            manifest['versions'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            manifest['versions'][name] = 'not installed'
    print(metrics.round(3).to_string(index=False))
    for item in checks:
        print(('PASS' if item['passed'] else 'FAIL') + '  ' + item['check'])
    passed = sum(c['passed'] for c in checks)
    print(f'{passed}/{len(checks)} checks passed; {len(forecast)} forecast rows.')
    # Publish a completed bundle only after every validation check passes.
    if not all(c['passed'] for c in checks):
        raise RuntimeError('Validation failed. Outputs have not been published. Review the check messages.')
    OUTPUT.mkdir(exist_ok=True)
    for name, frame in [('forecasts', forecast), ('backtest_predictions', tested),
                        ('model_metrics', metrics), ('product_metrics', errors), ('replenishment_plan', plan)]:
        frame.to_csv(OUTPUT / f'{name}.csv', index=False, date_format='%Y-%m-%d')
    (OUTPUT / 'validation.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    print('Saved validated XGBoost outputs in the outputs folder.', flush=True)
    return manifest


if __name__ == '__main__':
    build()
