"""Streamlit dashboard. Launch: python -m streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from generate_data import ROOT
from planner import load_bundle, scenario, export_plan

TEAL, SLATE, LIGHT = '#087E81', '#536F89', '#C6D4DF'
st.set_page_config(page_title='AI Supply Chain Planner', page_icon='📦', layout='wide')


def format_number(value, digits=0):
    return 'N/A' if value is None or pd.isna(value) else f'{value:,.{digits}f}'


def chart_style(fig, height=360):
    fig.update_layout(height=height, template='plotly_white', margin=dict(l=20,r=20,t=30,b=20),
        font=dict(family='Arial', color='#152E40'), paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)', legend=dict(orientation='h', y=1.14, x=0),
        hovermode='x unified')
    return fig


def show_table(frame, columns, labels):
    display = frame[columns].copy().round(2).rename(columns=labels)
    st.dataframe(display, hide_index=True, width='stretch')


def main():
    st.caption('SAMRADH GANESH SHETTY · AI CASE STUDY')
    st.title('AI Supply Chain Planner')
    st.write('Turn demand forecasts into practical replenishment decisions.')
    try:
        if not (ROOT / 'outputs/validation.json').exists():
            with st.spinner('Training XGBoost models, testing forecasts and validating inventory rules…'):
                from build_project import build
                build()
        bundle = load_bundle()
    except Exception as error:
        st.error(f'The project could not finish loading: {error}')
        st.info('Check the terminal for error details.')
        st.stop()

    history, forecasts = bundle['history'], bundle['forecast']
    manifest = bundle['manifest']
    products = bundle['snapshot'].set_index('sku')['product'].to_dict()
    with st.sidebar:
        st.subheader('Planning controls')
        sku = st.selectbox('Product', options=list(products), format_func=lambda value: products[value], key='product')
        service = st.slider('Target cycle service level (%)', min_value=90, max_value=99, value=95,
                            step=1, key='service')
        st.caption('Changing the target recalculates safety stock and reorder points for every product.')
        st.divider()
        st.write('**Sample-data prototype**')
        st.caption(f"Planning date: {manifest['forecast_origin']}\n\n{manifest['history_rows']:,} daily records · 5 products")
        with st.expander('Tools and approach'):
            st.write('Python · XGBoost · Streamlit · Plotly · Pandas · NumPy · Scikit-learn')
            st.write('Developed with AI coding assistance. All sales, inventory and supplier inputs are fictional.')

    plan = scenario(bundle, service / 100)
    selected = plan.loc[plan.sku == sku].iloc[0]
    performance = bundle['errors'].set_index('sku').loc[sku]
    model_row = bundle['metrics'].set_index('model').loc['XGBoost']
    average_row = bundle['metrics'].set_index('model').loc['Historical average']
    seasonal_row = bundle['metrics'].set_index('model').loc['Seasonal naive (last week)']
    st.caption(f"Synthetic planning scenario · Forecast {forecasts.date.min():%b %d, %Y}–{forecasts.date.max():%b %d, %Y} · {service}% target service level")
    overview, forecasting, replenishment, validation = st.tabs([
        'Inventory Overview', 'Demand Forecasting', 'Replenishment Planning', 'Model Performance'])

    with overview:
        a,b,c,d = st.columns(4)
        a.metric('On-hand inventory', format_number(plan.on_hand.sum()), help='Physical units across all five products.')
        b.metric('Shortage alerts', int(plan.status.isin(['Shortage risk','Out of stock']).sum()))
        c.metric('Products to replenish', int((plan.recommended_order > 0).sum()))
        d.metric('Suggested order units', format_number(plan.recommended_order.sum()))
        st.subheader('Where inventory needs attention')
        chart = go.Figure()
        chart.add_bar(y=plan['product'], x=plan.on_hand, name='On-hand stock', orientation='h', marker_color=TEAL)
        chart.add_bar(y=plan['product'], x=plan.reorder_point, name='Reorder point', orientation='h', marker_color=LIGHT)
        chart.update_layout(barmode='group', xaxis_title='Units', yaxis=dict(autorange='reversed'))
        st.plotly_chart(chart_style(chart), width='stretch', key='inventory_chart')
        show_table(plan, ['product','on_hand','forecast_30_days','days_cover','status'],
            dict(product='Product',on_hand='On hand',forecast_30_days='30-day forecast',
                 days_cover='Days of cover',status='Status'))
        st.caption('Status uses inventory position: on hand + on order − backorders. Above-target stock is a review flag, not a proven loss.')

    with forecasting:
        st.subheader(f'{products[sku]}: demand outlook')
        horizon = st.select_slider('Forecast display period (days)', options=[7,14,30], value=30, key='display_days')
        st.caption('The chart display changes here. Inventory planning always uses the full 30-day forecast.')
        actual = history.loc[history.sku == sku].tail(90)
        future = forecasts.loc[forecasts.sku == sku].sort_values('date').head(horizon)
        a,b,c = st.columns(3)
        a.metric(f'Next {horizon} days: units', format_number(future.forecast.sum()))
        b.metric('Daily forecast average', format_number(future.forecast.mean(),1))
        c.metric('Product backtest WMAPE', format_number(performance.wmape,2)+'%')
        chart = go.Figure()
        chart.add_scatter(x=actual.date, y=actual.demand, name='Observed synthetic demand', mode='lines', line=dict(color=SLATE))
        chart.add_scatter(x=future.date, y=future.forecast, name='XGBoost forecast', mode='lines', line=dict(color=TEAL,width=3))
        chart.add_vrect(x0=future.date.min().isoformat(), x1=future.date.max().isoformat(),
                        fillcolor=TEAL,opacity=.06,line_width=0)
        chart.update_layout(yaxis_title='Demand (units/day)', xaxis_title='Date')
        st.plotly_chart(chart_style(chart), width='stretch', key='forecast_chart')
        with st.expander('How the forecast works'):
            st.write('One XGBoost model per product learns from annual seasonality, weekday, planned promotions, a time index, sales 7/14/28 days ago, and averages over the previous 7/28 days.')
            st.write('For future dates, the model uses its own earlier predictions to construct later lag features. It never uses future actual sales. Promotional inputs come from a known fictional calendar.')
            st.write('XGBoost combines decision trees that improve on earlier errors. Its forecasts are clipped at zero. Tree-based forecasts have limited ability to extrapolate new trends beyond the training data.')
        with st.expander('View forecast rows'):
            show_table(future, ['date','forecast','promotion'], dict(date='Date',forecast='Forecast units',promotion='Planned promotion'))

    with replenishment:
        st.subheader('Balance product availability and inventory')
        st.write(f'Use the sidebar to change the service target from 95% to 99%. Current target: **{service}%**.')
        show_table(plan, ['product','lead_time_days','safety_stock','reorder_point','eoq','recommended_order','status'],
            dict(product='Product',lead_time_days='Lead time (days)',safety_stock='Safety stock',
                 reorder_point='Reorder point',eoq='EOQ',recommended_order='Order units',status='Status'))
        st.download_button('Export replenishment plan (CSV)', data=export_plan(plan),
            file_name=f'replenishment_plan_{service}pct.csv', mime='text/csv', key='download_plan')
        left,right = st.columns(2)
        with left:
            st.markdown(f'**{products[sku]}: decision detail**')
            st.write(f'Expected demand over {selected.lead_time_days} supplier lead-time days: **{selected.lead_time_demand:,.1f} units**.')
            st.write(f'Safety stock: **{selected.safety_stock:,} units**. Reorder point: **{selected.reorder_point:,} units**.')
            st.write(f'Inventory position: **{selected.inventory_position:,} units**. Recommended order: **{selected.recommended_order:,} units**.')
            if selected.recommended_order:
                st.write('The inventory position is at or below the reorder point. Suggested quantity is the larger of EOQ and the gap to the reorder point.')
            else:
                st.write('Inventory position is above the reorder point, so the rule recommends no new order.')
        with right:
            st.markdown('**Calculation rules**')
            st.write('Safety stock = z × daily forecast-error standard deviation × √lead time.')
            st.write('Reorder point = expected lead-time demand + safety stock.')
            st.write('EOQ = √(2 × annual demand × order cost ÷ annual holding cost per unit).')
            st.caption('Annual demand uses the latest 365 observed days. Safety stock uses errors from 90 held-out days per product. All unit quantities are rounded up for decisions.')
        with st.expander('Planning assumptions and limits'):
            st.write('Safety stock assumes approximately normal, independent daily errors and fixed lead time. Recursive forecast errors can be correlated, so the nominal service target is an approximation, not a measured guarantee.')
            st.write('No supplier minimums, pallet sizes, capacity constraints or variable lead times are modeled. EOQ is a cost guideline, not a complete optimization. Every recommendation requires planner review; this application places no orders.')

    with validation:
        st.subheader('Does the forecast improve on simple methods?')
        a,b,c = st.columns(3)
        a.metric('XGBoost WMAPE', format_number(model_row.wmape,2)+'%')
        b.metric('Historical average WMAPE', format_number(average_row.wmape,2)+'%')
        c.metric('Repeat-last-week WMAPE', format_number(seasonal_row.wmape,2)+'%')
        baseline = float(average_row.wmape)
        if baseline:
            change = (baseline - float(model_row.wmape)) / baseline * 100
            direction = 'lower' if change >= 0 else 'higher'
            st.write(f'XGBoost has **{abs(change):.1f}% {direction} relative forecasting error** than the historical-average baseline on this synthetic backtest.')
        st.caption('Lower WMAPE is better. It is a forecasting error measure, not a classification accuracy percentage.')
        tested = bundle['backtests'].loc[bundle['backtests'].sku == sku].sort_values('date')
        chart = go.Figure()
        chart.add_scatter(x=tested.date,y=tested.demand,name='Held-out actual demand',mode='lines',line=dict(color=SLATE))
        chart.add_scatter(x=tested.date,y=tested.forecast,name='XGBoost prediction',mode='lines',line=dict(color=TEAL,dash='dash'))
        chart.update_layout(yaxis_title='Demand (units/day)',xaxis_title='Date')
        st.plotly_chart(chart_style(chart),width='stretch',key='validation_chart')
        st.write('**Three chronological 30-day tests:** each model is trained only on dates before its test window. Within each window, later lag features use predictions rather than held-out actual sales. Across five products, 450 product-day predictions are scored.')
        st.write('**WMAPE** = sum of absolute errors ÷ sum of actual demand × 100. Combined WMAPE weights higher-volume products more heavily.')
        show_table(bundle['metrics'], ['model','wmape','mae'],dict(model='Method',wmape='WMAPE (%)',mae='Mean absolute error (units)'))
        with st.expander('Product-level error and bias'):
            show_table(bundle['errors'], ['sku','wmape','bias_pct'],dict(sku='Product code',wmape='WMAPE (%)',bias_pct='Forecast bias (%)'))
            st.caption('Positive bias means overforecasting; negative bias means underforecasting.')
        passed = sum(c['passed'] for c in manifest['checks'])
        st.subheader(f'Automated validation: {passed}/{len(manifest["checks"])} checks passed')
        for check in manifest['checks']:
            st.write(('✓ PASS — ' if check['passed'] else '✗ FAIL — ') + check['check'])
        st.info('Results are from made-up data with deliberately learnable seasonality and promotions. The simple baselines do not use promotional features. No real-world accuracy, cost savings, stockout reduction or time savings have been measured.')
        with st.expander('Environment versions and test windows'):
            st.json(manifest['versions'])
            windows = bundle['backtests'].groupby('cutoff').date.agg(['min','max']).reset_index()
            st.dataframe(windows.rename(columns={'cutoff':'Training through','min':'Test starts','max':'Test ends'}),hide_index=True,width='stretch')

    st.divider()
    st.caption('Prototype using entirely fictional data. Built with Python, XGBoost, Streamlit and Plotly. Recommendations support planner judgment.')


if __name__ == '__main__':
    main()
