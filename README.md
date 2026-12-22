# Demand forecasting and inventory planning

Which products need replenishment today, and how much should a planner order? This Streamlit dashboard uses XGBoost to forecast 30 days of demand for five outdoor products. Inventory rules then turn the forecast into suggested orders for review. All data is synthetic.

## Example decision

The Patio Chair Set has 35 units on hand, about 1.8 days of supply. The supplier needs 10 days to deliver. A planner could check whether an expedited shipment is available.

Raising the cycle service target from 95% to 99% increases safety stock from 16 to 23 units and the reorder point from 206 to 213. The suggested order stays at 408 units because the economic order quantity exceeds the gap to either reorder point. A larger order alone cannot prevent a shortage before delivery.

## Forecast evaluation

Each test uses only earlier dates for training. Three consecutive 30-day windows across five products yield 450 predictions. Within a window, predictions feed subsequent demand features. The model uses calendar patterns, past demand and planned promotions.

| Method | Weighted absolute percentage error | Mean absolute error (units) |
| --- | ---: | ---: |
| XGBoost | 10.33% | 2.40 |
| Repeat last week | 21.98% | 5.11 |
| Historical average | 34.99% | 8.14 |

These results come from a Windows run with Python 3.13.17. WMAPE divides total absolute error by total observed demand. Lower values indicate smaller errors. Synthetic demand has deliberately learnable patterns, and only XGBoost receives promotion information. The comparison cannot establish real-world savings or service improvements.

## Run on Windows

1. Install 64-bit Python 3.13 with the Python launcher.
2. Double-click `setup_windows.bat`. Check that all 14 tests pass with no skips.
3. Double-click `start_windows.bat` and keep the terminal open.
4. Select a product in Demand Forecasting. In Replenishment Planning, change the service target and export the plan as CSV.

## Project structure

- `data/` and `generate_data.py` contain the fictional inputs and their generator.
- `forecast_model.py` and `evaluate.py` cover forecasts and validation.
- `inventory.py` and `planner.py` calculate replenishment recommendations.
- `build_project.py` generates the local outputs. `app.py` runs the dashboard.
- `tests/` covers calculation rules and end-to-end behavior.

## Development

The case study drew on a staffing team's outline. AI generated the implementation. Samradh Ganesh Shetty ran the tests on Windows, checked the dashboard scenarios and verified the CSV export in Excel.
