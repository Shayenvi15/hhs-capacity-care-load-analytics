import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from statsmodels.tsa.holtwinters import ExponentialSmoothing


st.set_page_config(
    page_title="HHS Capacity & Care Load Analytics",
    page_icon="📊",
    layout="wide"
)


DATA_FILE = Path(__file__).parent / "cleaned_hhs_data.csv"

APPREHENDED = "Children apprehended and placed in CBP custody*"
CBP_CUSTODY = "Children in CBP custody"
CBP_TRANSFERRED = "Children transferred out of CBP custody"
HHS_CARE = "Children in HHS Care"
DISCHARGED = "Children discharged from HHS Care"


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    data = data.sort_values("Date").reset_index(drop=True)

    data["Total System Load"] = (
        data[CBP_CUSTODY] + data[HHS_CARE]
    )

    data["CBP Net Pressure"] = (
        data[APPREHENDED] - data[CBP_TRANSFERRED]
    )

    data["HHS Net Pressure"] = (
        data[CBP_TRANSFERRED] - data[DISCHARGED]
    )

    data["Net Intake Pressure"] = (
        data[APPREHENDED] - data[DISCHARGED]
    )

    data["Load Growth %"] = (
        data["Total System Load"].pct_change() * 100
    )

    data["7-Period Rolling Load"] = (
        data["Total System Load"]
        .rolling(7, min_periods=1)
        .mean()
    )

    data["14-Period Rolling Load"] = (
        data["Total System Load"]
        .rolling(14, min_periods=1)
        .mean()
    )

    data["7-Period Volatility"] = (
        data["Total System Load"]
        .rolling(7, min_periods=3)
        .std()
    )

    data["Discharge Offset Ratio"] = (
        data[DISCHARGED]
        / data[CBP_TRANSFERRED].replace(0, np.nan)
    )

    high_threshold = data["Total System Load"].quantile(0.90)
    elevated_threshold = data["Total System Load"].quantile(0.75)

    data["Pressure Level"] = np.select(
        [
            data["Total System Load"] >= high_threshold,
            data["Total System Load"] >= elevated_threshold
        ],
        [
            "High",
            "Elevated"
        ],
        default="Normal"
    )

    data["Sustained High Load"] = (
        data["Total System Load"]
        .ge(high_threshold)
        .rolling(3, min_periods=3)
        .sum()
        .ge(3)
    )

    data["Sustained Positive Intake"] = (
        data["Net Intake Pressure"]
        .gt(0)
        .rolling(7, min_periods=7)
        .sum()
        .ge(7)
    )

    return data


df = load_data()

st.title("System Capacity & Care Load Analytics")
st.caption(
    "Unaccompanied Children Program | CBP → HHS care pipeline"
)


with st.sidebar:
    st.header("Filters")

    minimum_date = df["Date"].min().date()
    maximum_date = df["Date"].max().date()

    selected_dates = st.date_input(
        "Date range",
        value=[minimum_date, maximum_date],
        min_value=minimum_date,
        max_value=maximum_date
    )

    if isinstance(selected_dates, (list, tuple)) and len(selected_dates) == 2:
        start_date = pd.Timestamp(selected_dates[0])
        end_date = pd.Timestamp(selected_dates[1])
    else:
        start_date = pd.Timestamp(minimum_date)
        end_date = pd.Timestamp(maximum_date)

    granularity = st.selectbox(
        "Trend granularity",
        ["Reporting period", "Weekly", "Monthly"]
    )


view = df[
    (df["Date"] >= start_date) &
    (df["Date"] <= end_date)
].copy()


if view.empty:
    st.warning("No records are available for the selected date range.")
    st.stop()


latest = df.iloc[-1]
peak = df.loc[df["Total System Load"].idxmax()]

high_threshold = df["Total System Load"].quantile(0.90)
elevated_threshold = df["Total System Load"].quantile(0.75)


st.info(
    f"High-load threshold: {high_threshold:,.0f} children "
    f"(90th percentile of historical system load). "
    f"This is an analytical pressure indicator, not an official HHS capacity limit."
)


kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

kpi1.metric(
    "Current System Load",
    f"{latest['Total System Load']:,.0f}"
)

kpi2.metric(
    "CBP Custody",
    f"{latest[CBP_CUSTODY]:,.0f}"
)

kpi3.metric(
    "HHS Care",
    f"{latest[HHS_CARE]:,.0f}"
)

kpi4.metric(
    "Net Intake Pressure",
    f"{latest['Net Intake Pressure']:+,.0f}"
)

kpi5.metric(
    "Historical Peak",
    f"{peak['Total System Load']:,.0f}"
)


plot_data = view.copy()

if granularity == "Weekly":
    plot_data = (
        plot_data
        .set_index("Date")
        .resample("W")
        .mean(numeric_only=True)
        .reset_index()
    )

elif granularity == "Monthly":
    plot_data = (
        plot_data
        .set_index("Date")
        .resample("ME")
        .mean(numeric_only=True)
        .reset_index()
    )


st.subheader("System Load Trends")

trend_fig = go.Figure()

trend_fig.add_trace(
    go.Scatter(
        x=plot_data["Date"],
        y=plot_data["Total System Load"],
        name="Total System Load",
        mode="lines"
    )
)

trend_fig.add_trace(
    go.Scatter(
        x=plot_data["Date"],
        y=plot_data[CBP_CUSTODY],
        name="CBP Custody",
        mode="lines"
    )
)

trend_fig.add_trace(
    go.Scatter(
        x=plot_data["Date"],
        y=plot_data[HHS_CARE],
        name="HHS Care",
        mode="lines"
    )
)

trend_fig.update_layout(
    height=430,
    hovermode="x unified",
    yaxis_title="Children",
    xaxis_title="Date",
    legend_title=""
)

st.plotly_chart(
    trend_fig,
    use_container_width=True
)


left, right = st.columns(2)


with left:
    st.subheader("Inflow and Outflow")

    flow_fig = go.Figure()

    flow_fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=view[APPREHENDED],
            name="Apprehended",
            mode="lines"
        )
    )

    flow_fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=view[CBP_TRANSFERRED],
            name="CBP Transfers",
            mode="lines"
        )
    )

    flow_fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=view[DISCHARGED],
            name="HHS Discharges",
            mode="lines"
        )
    )

    flow_fig.update_layout(
        height=380,
        hovermode="x unified",
        yaxis_title="Children",
        xaxis_title="Date",
        legend_title=""
    )

    st.plotly_chart(
        flow_fig,
        use_container_width=True
    )


with right:
    st.subheader("Rolling System Load")

    rolling_fig = go.Figure()

    rolling_fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=view["Total System Load"],
            name="Observed Load",
            mode="lines",
            opacity=0.35
        )
    )

    rolling_fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=view["7-Period Rolling Load"],
            name="7-Period Average",
            mode="lines"
        )
    )

    rolling_fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=view["14-Period Rolling Load"],
            name="14-Period Average",
            mode="lines"
        )
    )

    rolling_fig.add_hline(
        y=high_threshold,
        line_dash="dash",
        annotation_text="High-load threshold"
    )

    rolling_fig.update_layout(
        height=380,
        hovermode="x unified",
        yaxis_title="Children",
        xaxis_title="Date",
        legend_title=""
    )

    st.plotly_chart(
        rolling_fig,
        use_container_width=True
    )


st.subheader("Pressure Analysis")

pressure_counts = (
    view["Pressure Level"]
    .value_counts()
    .reindex(["Normal", "Elevated", "High"])
    .fillna(0)
)

p1, p2, p3 = st.columns(3)

p1.metric(
    "Normal Periods",
    f"{pressure_counts['Normal']:,.0f}"
)

p2.metric(
    "Elevated Periods",
    f"{pressure_counts['Elevated']:,.0f}"
)

p3.metric(
    "High-Load Periods",
    f"{pressure_counts['High']:,.0f}"
)


pressure_table = df[
    df["Total System Load"] >= high_threshold
][
    [
        "Date",
        "Total System Load",
        CBP_CUSTODY,
        HHS_CARE,
        "CBP Net Pressure",
        "HHS Net Pressure"
    ]
].sort_values(
    "Total System Load",
    ascending=False
).head(15)

st.dataframe(
    pressure_table,
    use_container_width=True,
    hide_index=True
)


st.subheader("Flow Pressure Indicators")

flow1, flow2, flow3 = st.columns(3)

flow1.metric(
    "CBP Net Pressure",
    f"{latest['CBP Net Pressure']:+,.0f}"
)

flow2.metric(
    "HHS Net Pressure",
    f"{latest['HHS Net Pressure']:+,.0f}"
)

flow3.metric(
    "Discharge Offset Ratio",
    f"{latest['Discharge Offset Ratio']:.2f}"
    if pd.notna(latest["Discharge Offset Ratio"])
    else "N/A"
)


st.subheader("Sustained Pressure Periods")

sustained = df[
    df["Sustained High Load"] |
    df["Sustained Positive Intake"]
][
    [
        "Date",
        "Total System Load",
        "Net Intake Pressure",
        "Pressure Level",
        "Sustained High Load",
        "Sustained Positive Intake"
    ]
].sort_values("Date", ascending=False).head(20)

if sustained.empty:
    st.write("No sustained pressure periods were detected in the selected data.")

else:
    st.dataframe(
        sustained,
        use_container_width=True,
        hide_index=True
    )


st.subheader("30-Period System Load Forecast")

daily_load = (
    df
    .set_index("Date")["Total System Load"]
    .asfreq("D")
    .interpolate(method="time")
)

if len(daily_load) >= 60:

    train = daily_load.iloc[:-30]
    test = daily_load.iloc[-30:]

    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        seasonal=None
    ).fit()

    predictions = model.forecast(30)

    mae = np.mean(
        np.abs(test.values - predictions.values)
    )

    rmse = np.sqrt(
        np.mean((test.values - predictions.values) ** 2)
    )

    mape = np.mean(
        np.abs(
            (test.values - predictions.values)
            / test.values
        )
    ) * 100

    final_model = ExponentialSmoothing(
        daily_load,
        trend="add",
        damped_trend=True,
        seasonal=None
    ).fit()

    forecast = final_model.forecast(30)

    forecast_fig = go.Figure()

    history = daily_load.tail(120)

    forecast_fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history.values,
            name="Historical",
            mode="lines"
        )
    )

    forecast_fig.add_trace(
        go.Scatter(
            x=forecast.index,
            y=forecast.values,
            name="Forecast",
            mode="lines"
        )
    )

    forecast_fig.update_layout(
        height=430,
        hovermode="x unified",
        yaxis_title="Children",
        xaxis_title="Date",
        legend_title=""
    )

    st.plotly_chart(
        forecast_fig,
        use_container_width=True
    )

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "Validation MAE",
        f"{mae:,.1f}"
    )

    f2.metric(
        "Validation RMSE",
        f"{rmse:,.1f}"
    )

    f3.metric(
        "Validation MAPE",
        f"{mape:.2f}%"
    )

    st.caption(
        "Forecast generated using Holt's damped-trend exponential smoothing. "
        "Missing calendar dates are interpolated only for the regular time-series forecast."
    )

else:
    st.warning(
        "There are not enough observations to generate a reliable forecast."
    )


st.subheader("Executive Insights")

difference_from_peak = (
    latest["Total System Load"] /
    peak["Total System Load"] - 1
) * 100

if difference_from_peak < 0:
    peak_message = (
        f"{abs(difference_from_peak):.1f}% below"
    )
else:
    peak_message = (
        f"{difference_from_peak:.1f}% above"
    )


st.markdown(
    f"""
- **Historical peak:** {peak['Total System Load']:,.0f} children on
  **{peak['Date'].strftime('%B %d, %Y')}**.
- **Latest observed load:** {latest['Total System Load']:,.0f} children,
  which is **{peak_message}** the historical peak.
- **Current distribution:** {latest[CBP_CUSTODY]:,.0f} children are in
  CBP custody and {latest[HHS_CARE]:,.0f} are in HHS care.
- **CBP pressure:** the current intake-to-transfer balance is
  {latest['CBP Net Pressure']:+,.0f}.
- **HHS pressure:** the current transfer-to-discharge balance is
  {latest['HHS Net Pressure']:+,.0f}.
- **Pressure threshold:** the 90th percentile is used to identify
  unusually high historical system load. It is not an official capacity limit.
"""
)


st.download_button(
    "Download cleaned dataset",
    df.to_csv(index=False).encode("utf-8"),
    "cleaned_hhs_data.csv",
    "text/csv"
)