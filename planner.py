"""Load validated outputs and build scenario-specific tables and exports."""
import json
import pandas as pd
from generate_data import ROOT
from inventory import calculate_plan


def load_bundle():
    folder = ROOT / 'outputs'
    manifest_path = folder / 'validation.json'
    if not manifest_path.exists():
        raise FileNotFoundError('Run python build_project.py to create the XGBoost outputs first.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('model') != 'XGBoost' or manifest.get('schema_version') != 1:
        raise ValueError('These outputs do not match the final XGBoost project. Run python build_project.py.')
    if len(manifest.get('checks', [])) != 12 or not all(c['passed'] for c in manifest['checks']):
        raise ValueError('The saved validation checks did not all pass. Rebuild and investigate.')
    bundle = {'manifest': manifest}
    paths = dict(history=ROOT / 'data/sales_history.csv', snapshot=ROOT / 'data/inventory_snapshot.csv',
                 forecast=folder / 'forecasts.csv', backtests=folder / 'backtest_predictions.csv',
                 metrics=folder / 'model_metrics.csv', errors=folder / 'product_metrics.csv')
    for name, path in paths.items():
        frame = pd.read_csv(path)
        for column in ['date', 'cutoff', 'forecast_origin']:
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        bundle[name] = frame
    return bundle


def scenario(bundle, service_level=0.95):
    return calculate_plan(bundle['snapshot'], bundle['forecast'], bundle['errors'],
                          bundle['history'], service_level)


def export_plan(plan):
    """This exact helper is used by the dashboard download and its tests."""
    return plan.to_csv(index=False).encode('utf-8-sig')
