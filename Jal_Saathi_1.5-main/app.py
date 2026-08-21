"""Jal Saathi — AI-powered water resource management dashboard.

UI layer only: every computation is delegated to the service modules
(``database``, ``models``, ``water_intelligence``, ``notifications``,
``dam_management``). Heavy singletons are cached with ``@st.cache_resource``
so models train once, not on every rerun. All user-supplied text is escaped
before being embedded in HTML.
"""
from __future__ import annotations

import hashlib
import html
from datetime import date, datetime, timezone

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from config import (
    HISTORICAL_CSV,
    PRIMARY_STATES,
    SEVERITY_COLORS,
    SEVERITY_ORDER,
    SEVERITY_RANK,
)
from dam_management import DamManager
from database import WaterDatabase
from models.advanced_models import AdvancedWaterModel
from notifications import AlertRouter
from water_intelligence import MonsoonForecast, WaterManagementAI

st.set_page_config(page_title="Jal Saathi - Water Management", layout="wide", page_icon="💧")

# --------------------------------------------------------------------------- #
# Theme                                                                        #
# --------------------------------------------------------------------------- #
THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;900&display=swap');
    .stApp { background: linear-gradient(135deg,#0a0a0a 0%,#1a1a2e 50%,#16213e 100%); color:#e0e0e0; font-family:'Poppins',sans-serif; }
    .header-bar { background:linear-gradient(90deg,#0f0f23 0%,#1e3a5f 50%,#0a1628 100%); padding:25px 35px;
        display:flex; justify-content:space-between; align-items:center; border-bottom:4px solid #00d4ff;
        box-shadow:0 4px 20px rgba(0,212,255,.3); }
    .header-title { font-size:32px; font-weight:900; color:#00d4ff !important; text-transform:uppercase;
        letter-spacing:4px; text-shadow:0 0 20px rgba(0,212,255,.5); }
    .header-subtitle { font-size:13px; color:#7ec8e3 !important; letter-spacing:3px; }
    section[data-testid="stSidebar"] { background:linear-gradient(180deg,#0f0f23 0%,#1a1a2e 100%);
        border-right:2px solid #00d4ff; }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color:#00d4ff !important; }
    div[data-testid="stMetric"] { background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);
        border:2px solid #00d4ff; border-radius:12px; padding:20px; box-shadow:0 4px 15px rgba(0,212,255,.2); }
    div[data-testid="stMetricLabel"] { color:#7ec8e3 !important; font-size:11px !important;
        text-transform:uppercase; letter-spacing:1px; }
    div[data-testid="stMetricValue"] { color:#00d4ff !important; font-size:28px; font-weight:700; }
    .stButton > button { background:linear-gradient(90deg,#00d4ff 0%,#0099cc 100%); color:#0a0a0a;
        font-weight:700; border-radius:8px; border:none; padding:12px 24px;
        box-shadow:0 4px 15px rgba(0,212,255,.4); transition:all .3s ease; }
    .stButton > button:hover { transform:translateY(-2px); box-shadow:0 6px 25px rgba(0,212,255,.6); }
    .info-card { background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%); border:2px solid #00d4ff;
        border-radius:12px; padding:20px; margin:10px 0; }
    .info-card-header { color:#00d4ff; font-size:14px; text-transform:uppercase; font-weight:700;
        border-bottom:2px solid #00d4ff; padding-bottom:10px; margin-bottom:15px; }
    .mini-dashboard { background:linear-gradient(135deg,#1a1a2e 0%,#0f3460 100%); border:2px solid #00d4ff;
        border-radius:12px; padding:20px; margin:10px 0; }
    .mini-dashboard-header { font-size:14px; font-weight:700; color:#00d4ff;
        border-bottom:1px solid #00d4ff; padding-bottom:8px; margin-bottom:10px; }
    .footer-bar { background:linear-gradient(90deg,#0f0f23 0%,#1e3a5f 100%); color:#7ec8e3; padding:20px;
        text-align:center; font-size:12px; border-top:3px solid #00d4ff; }
    h1,h2,h3,h4 { color:#00d4ff !important; text-transform:uppercase; font-weight:700; }
    h3 { border-bottom:2px solid #00d4ff; padding-bottom:10px; margin-bottom:20px; }
    div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label,
    div[data-testid="stSlider"] label { color:#7ec8e3 !important; }
</style>
"""

NAV_OPTIONS: list[str] = [
    "Dashboard", "Map", "Charts", "Alerts", "Groundwater AI", "Replenishment",
    "Dams", "Applied AI", "IoT", "Delhi", "Water Disputes & Infrastructure",
]


# --------------------------------------------------------------------------- #
# Cached resources (created once per server process)                           #
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading database…")
def get_database() -> WaterDatabase:
    return WaterDatabase()


@st.cache_resource(show_spinner="Loading ML model…")
def get_model(retrain: bool = False) -> AdvancedWaterModel:
    """Loads cached artifacts instantly; pass retrain=True to refit."""
    return AdvancedWaterModel(retrain=retrain)


@st.cache_resource(show_spinner="Loading dam registry…")
def get_dam_manager() -> DamManager:
    return DamManager()


@st.cache_resource
def get_alert_router() -> AlertRouter:
    return AlertRouter(db=get_database())


@st.cache_resource
def get_water_ai() -> WaterManagementAI:
    return WaterManagementAI()


@st.cache_data(show_spinner="Loading datasets…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = pd.read_csv("data/punjab_manipur_data.csv")
    all_states = pd.read_csv("data/india_districts.csv")
    return primary, all_states


@st.cache_data
def load_historical() -> pd.DataFrame:
    return pd.read_csv(HISTORICAL_CSV)


# --------------------------------------------------------------------------- #
# Alert modal                                                                  #
# --------------------------------------------------------------------------- #
@st.dialog("⚠️ JAL SAATHI ALERT", width="large")
def open_alert_modal(title: str, message: str, alert_id: int | None = None) -> None:
    """Native Streamlit modal replacing the broken CSS/JS popup hack."""
    st.markdown(f"### {html.escape(title)}")
    st.write(html.escape(message))
    if alert_id is not None:
        st.caption(f"Dispatch log id: {alert_id}")
    if st.button("ACKNOWLEDGE & CLOSE", width="stretch"):
        if alert_id is not None:
            try:
                get_database().acknowledge_alert(alert_id)
            except Exception:
                st.toast("Could not persist acknowledgement.", icon="⚠️")
        st.rerun()


# --------------------------------------------------------------------------- #
# Shared helpers                                                               #
# --------------------------------------------------------------------------- #
def severity_card(district: str, severity: str, river: str, rainfall: float,
                  groundwater: float, risk_factors: str | None = None) -> str:
    """Build an XSS-safe severity card."""
    palette = {
        "Extreme": ("#1a0000", "#ff0000", "#ff3333"),
        "Severe": ("#1a0d00", "#ff6600", "#ff9933"),
        "High": ("#1a1400", "#ffaa00", "#ffcc00"),
        "Moderate": ("#0d1a00", "#aacc00", "#ccff00"),
        "Low": ("#001a00", "#00aa00", "#00ff00"),
    }
    bg, border, text = palette.get(severity, palette["Low"])
    extra = (f'<div style="font-size:13px;color:#999;margin-top:8px;">Risk: '
             f'{html.escape(str(risk_factors))}</div>') if risk_factors else ""
    return f"""
    <div style="background:{bg};border:3px solid {border};border-radius:10px;padding:18px;margin:12px 0;">
        <div style="font-size:22px;font-weight:bold;color:{text};text-transform:uppercase;letter-spacing:2px;">
            {html.escape(district)}</div>
        <div style="font-size:16px;font-weight:700;color:{text};margin-top:8px;">SEVERITY: {html.escape(severity)}</div>
        <div style="font-size:14px;color:#ccc;margin-top:12px;line-height:1.8;">
            <span style="color:#00d4ff;font-weight:600;">River:</span> {html.escape(river)} &nbsp;|&nbsp;
            <span style="color:#00d4ff;font-weight:600;">Rain:</span> {rainfall}mm &nbsp;|&nbsp;
            <span style="color:#00d4ff;font-weight:600;">GW:</span> {groundwater}m
        </div>{extra}
    </div>"""


def detect_anomalies(district: str, threshold_z: float = 2.0) -> pd.DataFrame:
    """Real z-score anomaly detection over monthly rainfall history."""
    history = load_historical()
    subset = history[history["district"] == district]
    if subset.empty or subset["rainfall"].std(ddof=0) == 0:
        return pd.DataFrame()
    z_scores = (subset["rainfall"] - subset["rainfall"].mean()) / subset["rainfall"].std(ddof=0)
    return subset[z_scores.abs() > threshold_z][["date", "rainfall", "groundwater"]].copy()


def iot_readings(district: str, base_groundwater: float) -> dict[str, float]:
    """Deterministic simulated sensor telemetry for one district/day."""
    seed = int(hashlib.md5(f"{district}|{date.today().isoformat()}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return {
        "groundwater_m": round(float(np.clip(base_groundwater + rng.normal(0, 1.5), 2, 60)), 2),
        "rainfall_mm_24h": round(float(max(0.0, rng.normal(35, 25))), 1),
        "river_level_m": round(float(max(0.5, rng.normal(8.5, 2.0))), 2),
        "battery_pct": round(float(rng.uniform(20, 100)), 0),
    }


# --------------------------------------------------------------------------- #
# Sidebar                                                                      #
# --------------------------------------------------------------------------- #
def render_sidebar(all_states_df: pd.DataFrame) -> tuple[str, pd.DataFrame, list[str], bool]:
    with st.sidebar:
        st.markdown(
            "<div style='text-align:center;padding:10px;'>"
            "<div style='font-size:24px;font-weight:900;color:#00d4ff;letter-spacing:3px;'>JAL SAATHI</div>"
            "<div style='font-size:11px;color:#7ec8e3;letter-spacing:2px;'>WATER RESOURCE MANAGEMENT</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        nav_choice = st.radio("GO TO", NAV_OPTIONS, label_visibility="collapsed")

        st.markdown("---")
        st.markdown("### SELECT STATE")
        all_states = sorted(all_states_df["state"].unique().tolist())
        combined = list(PRIMARY_STATES) + [s for s in all_states if s not in PRIMARY_STATES]
        selected_state = st.selectbox("State", combined, index=0)

        df, _ = load_data()
        if selected_state in PRIMARY_STATES:
            state_df = df[df["state"] == selected_state]
        else:
            st.warning(f"Curated data limited for {selected_state} — showing Punjab sample.")
            state_df = df[df["state"] == "Punjab"]

        st.markdown("---")
        st.markdown("### FILTERS")
        severities = st.multiselect(
            "Filter by Severity", list(SEVERITY_ORDER), default=list(SEVERITY_ORDER)
        )
        high_risk_only = st.checkbox("High Risk Only", value=False)

        st.markdown("---")
        if st.button("REFRESH DATA", width="stretch"):
            st.rerun()
        csv_bytes = state_df.to_csv(index=False).encode()
        st.download_button("EXPORT REPORT (CSV)", csv_bytes,
                           file_name=f"jalsaathi_{selected_state.lower()}_report.csv",
                           mime="text/csv", width="stretch")
    return selected_state, state_df, severities, high_risk_only


# --------------------------------------------------------------------------- #
# Tab renderers                                                                #
# --------------------------------------------------------------------------- #
def tab_dashboard(state_df: pd.DataFrame, selected_state: str,
                  counts: dict[str, int], risk_status: str) -> None:
    st.markdown("### DISTRICT DATA")
    display = state_df[["district", "population", "severity", "river",
                        "avg_rainfall_mm", "groundwater_level_m"]].copy()
    display.columns = ["District", "Population", "Severity", "River", "Rainfall (mm)", "Groundwater (m)"]
    st.dataframe(display, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="info-card"><div class="info-card-header">SEVERITY</div>'
            f"<p><strong>Extreme:</strong> {counts['Extreme']}</p>"
            f"<p><strong>Severe:</strong> {counts['Severe']}</p>"
            f"<p><strong>High:</strong> {counts['High']}</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="info-card"><div class="info-card-header">OVERVIEW</div>'
            f"<p><strong>State:</strong> {html.escape(selected_state)}</p>"
            f"<p><strong>Districts:</strong> {len(state_df)}</p></div>",
            unsafe_allow_html=True,
        )


def tab_map(state_df: pd.DataFrame) -> None:
    center = [float(state_df["lat"].mean()), float(state_df["lon"].mean())]
    zoom = 7 if len(state_df) > 10 else 8
    fmap = folium.Map(location=center, zoom_start=zoom, tiles="cartodbpositron")
    for row in state_df.itertuples():
        folium.CircleMarker(
            [row.lat, row.lon], radius=10,
            color=SEVERITY_COLORS.get(row.severity, "#000000"),
            fill=True, fillOpacity=0.6,
            popup=f"{row.district} — {row.severity}",
        ).add_to(fmap)
    st_folium(fmap, width="stretch", height=500)


def tab_charts(state_df: pd.DataFrame, selected_state: str) -> None:
    counts = state_df["severity"].value_counts()
    fig_pie = px.pie(values=counts.values, names=counts.index,
                     title=f"{selected_state} Severity Distribution", hole=0.3)
    fig_pie.update_layout(paper_bgcolor="#ffffff", font=dict(color="#000000"))
    st.plotly_chart(fig_pie, width="stretch")

    fig_bar = px.bar(state_df, x="district", y="avg_rainfall_mm", color="severity",
                     title=f"{selected_state} Rainfall by District")
    fig_bar.update_layout(paper_bgcolor="#ffffff", font=dict(color="#000000"))
    st.plotly_chart(fig_bar, width="stretch")


def tab_alerts(state_df: pd.DataFrame, selected_state: str) -> None:
    st.markdown("### ALERT NOTIFICATION SYSTEM")
    router = get_alert_router()

    col_type, col_sev = st.columns(2)
    with col_type:
        alert_type = st.selectbox("Alert Type", ["FLOOD WARNING", "DROUGHT ALERT",
                                                 "DAM EMERGENCY", "GROUNDWATER WARNING", "GENERAL ADVISORY"])
    with col_sev:
        alert_severity = st.selectbox("Severity Level", ["LOW", "MODERATE", "HIGH", "CRITICAL", "EMERGENCY"])

    alert_district = st.selectbox("Affected District", state_df["district"].tolist())
    default_msg = f"Urgent: {alert_type} for {alert_district}, {selected_state}. Immediate action required."
    alert_message = st.text_area("Alert Message", value=default_msg)

    st.markdown("#### SEND ALERT TO")
    col_ministry, col_state_govt, col_ndrf = st.columns(3)

    with col_ministry:
        st.markdown("**MINISTRY OF JAL SHAKTI**\n\nEmail: secy-mowr@nic.in\n\nPhone: +91-11-26100695")
        ministry_recipients = st.multiselect(
            "Recipients", ["Secretary", "Joint Secretary (Water)", "Director (CGWB)", "Chairperson (CWC)"],
            default=["Secretary"], key="ms_ministry")
        if st.button("ALERT MINISTRY", key="btn_ministry"):
            receipt = router.dispatch_alert(alert_type, alert_district, selected_state,
                                            alert_message, recipients=["ministry"])
            _persist_and_popup(receipt, alert_type, alert_severity, alert_district, selected_state, alert_message)

    with col_state_govt:
        st.markdown(f"**{selected_state.upper()} STATE GOVERNMENT**")
        if st.button("ALERT STATE GOVERNMENT", key="btn_state"):
            receipt = router.dispatch_alert(alert_type, alert_district, selected_state,
                                            alert_message, recipients=["state"])
            _persist_and_popup(receipt, alert_type, alert_severity, alert_district, selected_state, alert_message)

    with col_ndrf:
        st.markdown("**NDRF TEAMS**\n\nNDRF HQ: +91-11-26166169\n\nEmergency: 1070")
        ndrf_teams = st.multiselect(
            "Teams", ["NDRF Base Hospital", "State Control Room", "District Emergency Ops", "Civil Defence"],
            default=["State Control Room"], key="ms_ndrf")
        if st.button("ALERT NDRF TEAMS", key="btn_ndrf"):
            receipt = router.dispatch_alert(alert_type, alert_district, selected_state,
                                            alert_message, recipients=["ndrf"])
            _persist_and_popup(receipt, alert_type, alert_severity, alert_district, selected_state, alert_message)

    if st.button("DISPATCH TO ALL AGENCIES", key="btn_dispatch_all", type="primary"):
        receipt = router.dispatch_alert(alert_type, alert_district, selected_state,
                                        alert_message, recipients=["ministry", "state", "ndrf"])
        _persist_and_popup(receipt, alert_type, alert_severity, alert_district, selected_state, alert_message)

    st.markdown("---")
    st.markdown("#### ALERT HISTORY (PERSISTED)")
    history = get_database().get_alerts(state=selected_state, limit=20)
    if history.empty:
        st.info("No alerts recorded yet.")
    else:
        st.dataframe(history[["timestamp", "alert_type", "severity", "district", "message"]],
                     width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("#### HIGH RISK DISTRICTS")
    for row in state_df.itertuples():
        st.markdown(severity_card(row.district, row.severity, row.river,
                                  row.avg_rainfall_mm, row.groundwater_level_m),
                    unsafe_allow_html=True)


def _persist_and_popup(receipt: dict, alert_type: str, severity: str,
                       district: str, state: str, message: str) -> None:
    """Save an alert to persistent history and show the dispatch modal."""
    get_database().save_alert(state, district, alert_type, severity, message, sent=True)
    recipients_txt = ", ".join(receipt.get("recipients", [])) or "no matching recipients"
    open_alert_modal(
        f"ALERT DISPATCHED — {receipt['alert_type']}",
        f"District {district}, {state}. Recipients: {recipients_txt}. "
        f"Delivery mode: {type(get_alert_router().backend).__name__}.",
        alert_id=receipt.get("alert_id"),
    )


def tab_groundwater_ai(model: AdvancedWaterModel, state_df: pd.DataFrame) -> None:
    st.markdown("### GROUNDWATER AI PREDICTION")
    district_row = state_df.iloc[0]
    ai_district = st.selectbox("District", state_df["district"].tolist(), key="gw_district")
    if ai_district:
        match = state_df[state_df["district"] == ai_district]
        if not match.empty:
            district_row = match.iloc[0]

    col1, col2 = st.columns(2)
    with col1:
        ai_rain = st.number_input("Rainfall (mm)", value=float(district_row["avg_rainfall_mm"]), key="gw_rain")
        ai_temp = st.number_input("Temperature (°C)", value=25.0)
    with col2:
        ai_gw = st.number_input("GW Level (m)", value=float(district_row["groundwater_level_m"]), key="gw_level")
        ai_hum = st.slider("Humidity (%)", 20, 100, 65, key="gw_hum")
    ai_evap = st.slider("Evaporation (mm)", 800, 2500, 1500, key="gw_evap")

    if st.button("RUN AI PREDICTION"):
        prediction = model.predict_groundwater(ai_rain, ai_gw, ai_temp, ai_hum, ai_evap)
        change = prediction - ai_gw
        st.markdown(
            '<div class="mini-dashboard"><div class="mini-dashboard-header">PREDICTION RESULT</div>'
            f"<h2 style='text-align:center;'>{prediction:.2f} m</h2>"
            f"<p style='text-align:center;'>Change: {change:+.2f} m</p></div>",
            unsafe_allow_html=True,
        )
        flood = model.predict_flood(ai_rain, river_level=10.0, soil_moisture=40.0,
                                    temp=ai_temp, humidity=ai_hum)
        if flood["risk"]:
            st.error(f"FLOOD RISK: HIGH ({flood['confidence']}% confidence)")
            if st.button("VIEW FLOOD ALERT"):
                open_alert_modal("FLOOD ALERT",
                                 f"District {ai_district} has {flood['confidence']}% flood probability. "
                                 "Take precautions.")
        else:
            st.success(f"FLOOD RISK: LOW ({flood['confidence']}% confidence)")
        get_database().save_prediction(
            state=str(state_df["state"].iloc[0]), district=ai_district,
            flood_risk=int(flood["risk"]), groundwater=float(ai_gw),
            predicted_gw=prediction, rainfall=float(ai_rain), temp=float(ai_temp),
            humidity=float(ai_hum),
        )


def tab_replenishment(water_ai: WaterManagementAI, state_df: pd.DataFrame) -> None:
    st.markdown("### REPLENISHMENT & WATER SECURITY")
    sec_district = st.selectbox("Select District", state_df["district"].tolist(), key="sec_district")
    row = state_df[state_df["district"] == sec_district]
    defaults = row.iloc[0] if not row.empty else state_df.iloc[0]

    col1, col2 = st.columns(2)
    with col1:
        sec_area = st.number_input("Area (sq km)", value=100.0, key="sec_area")
        sec_pop = st.number_input("Population", value=int(defaults["population"]), min_value=1, key="sec_pop")
    with col2:
        sec_rain = st.number_input("Annual Rainfall (mm)", value=float(defaults["avg_rainfall_mm"]), key="sec_rain")
        sec_gw = st.number_input("GW Level (m)", value=float(defaults["groundwater_level_m"]), key="sec_gw")

    if st.button("ANALYZE SECURITY"):
        analysis = water_ai.analyze_water_security(
            str(defaults["state"]), sec_district, sec_gw, sec_rain, int(sec_pop))
        score = analysis["security_score"]
        color = ("#ff0000" if score < 40 else "#ff6600" if score < 60
                 else "#ffaa00" if score < 75 else "#00aa00")
        st.markdown(
            '<div class="mini-dashboard"><div class="mini-dashboard-header">WATER SECURITY SCORE</div>'
            f"<h1 style='text-align:center;color:{color};'>{score}/100</h1>"
            f"<p style='text-align:center;font-weight:bold;color:{color};'>"
            f"{analysis['security_level'].upper()}</p></div>",
            unsafe_allow_html=True,
        )
        st.session_state["last_security_analysis"] = analysis

    if st.button("GET AI RECOMMENDATIONS"):
        analysis = st.session_state.get("last_security_analysis") or water_ai.analyze_water_security(
            str(defaults["state"]), sec_district, sec_gw, sec_rain, int(sec_pop))
        for rec in water_ai.get_recommendations(analysis):
            st.markdown(f"- **[{rec['priority'].upper()}]** {rec['action']} ({rec['methods']})")

    st.markdown("### RECHARGE PLAN")
    budget = st.select_slider("Budget", options=["low", "medium", "high"])
    if st.button("GENERATE PLAN"):
        plan = water_ai.suggest_recharge_plan(str(defaults["state"]), sec_district,
                                              float(sec_area), float(sec_rain), budget)
        st.markdown(f"**Total Recharge Potential:** {plan['total_recharge_potential_mld']} MLD")
        for method in plan["recommended_methods"]:
            st.markdown(f"- {method['method']} ({method['cost']}, {method['effectiveness']}) "
                        f"— {method['recharge_potential_mld']} MLD")


def tab_dams(dam_manager: DamManager, selected_state: str) -> None:
    st.markdown("### DAM MANAGEMENT")
    registry = dam_manager.get_all_dams(selected_state)
    if registry.empty:
        registry = dam_manager.get_all_dams()
    registry = registry.sort_values("capacity_mcm", ascending=False)
    dam_names = registry["name"].tolist()
    sel_dam = st.selectbox("Select Dam", dam_names)

    status = dam_manager.get_dam_status(sel_dam)
    if status:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Storage", f"{status['storage_pct']:.1f}%")
        c2.metric("Level (MCM)", f"{status['current_level_mcm']:,.0f}")
        c3.metric("Inflow (cusecs)", f"{status['inflow_cusecs']:,.0f}")
        c4.metric("Outflow (cusecs)", f"{status['outflow_cusecs']:,.0f}")

        if status["status"] == "critical_overflow":
            st.error("DAM STATUS: CRITICAL OVERFLOW RISK *(simulated)*")
            if st.button("DAM EMERGENCY ALERT"):
                open_alert_modal("DAM OVERFLOW WARNING",
                                 f"{sel_dam} dam is at critical overflow level. Evacuate downstream areas.")
                get_database().save_alert(status["state"], sel_dam, "DAM EMERGENCY",
                                          "CRITICAL", "Critical overflow risk detected.")
        elif status["status"] == "critical_low":
            st.error("DAM STATUS: CRITICAL LOW — WATER SCARCITY *(simulated)*")
        else:
            st.success(f"DAM STATUS: {status['status'].upper()} *(simulated)*")

    balance = dam_manager.calculate_water_balance(sel_dam)
    if balance:
        st.markdown(
            f"**{balance['projection_days']}-Day Projection:** {balance['projected_mcm']:,.0f} MCM "
            f"({balance['projected_pct']:.1f}% of capacity)")

    rain = st.slider("Expected Heavy Rain (mm)", 50, 500, 200, key="dam_rain")
    forecast = dam_manager.flood_release_forecast(sel_dam, rain)
    if forecast:
        badge = "🔴 OVERFLOW RISK" if forecast["safety_level"] == "overflow_risk" else "🟢 SAFE"
        st.markdown(
            f"{badge} — Catchment {forecast['catchment_area_km2']:,.0f} km² → storm inflow "
            f"**{forecast['additional_inflow_cusecs']:,.0f} cusecs**, recommended outflow "
            f"**{forecast['recommended_outflow_cusecs']:,.0f} cusecs** ({forecast['action_required']})")
        if forecast["safety_level"] == "overflow_risk" and st.button("RELEASE WATER ALERT"):
            open_alert_modal("DAM RELEASE REQUIRED",
                             f"Release {forecast['recommended_outflow_cusecs']:,.0f} cusecs from "
                             f"{sel_dam} dam ahead of incoming storm.")

    with st.expander("RELEASE SCHEDULE PLANNER"):
        reduction = st.slider("Target storage reduction (%)", 5, 60, 20, key="release_pct")
        schedule = dam_manager.suggest_release_schedule(sel_dam, reduction)
        if schedule:
            st.json(schedule)


def tab_applied_ai(model: AdvancedWaterModel, state_df: pd.DataFrame) -> None:
    st.markdown("### APPLIED AI ANALYTICS")

    st.markdown("#### MODEL PERFORMANCE (REAL HOLD-OUT METRICS)")
    metrics = model.metrics.as_dict()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Groundwater R²", f"{metrics['groundwater_r2']:.3f}" if metrics["groundwater_r2"] is not None else "—")
    m2.metric("Flood Accuracy", f"{metrics['flood_accuracy'] * 100:.1f}%" if metrics["flood_accuracy"] is not None else "—")
    m3.metric("Flood F1", f"{metrics['flood_f1']:.3f}" if metrics["flood_f1"] is not None else "—")
    m4.metric("Training Rows", f"{metrics['trained_rows']:,}")

    if st.button("RETRAIN ON HISTORICAL DATA"):
        with st.spinner("Retraining models…"):
            fresh = AdvancedWaterModel(retrain=True)
        st.success(f"Retrained on {fresh.metrics.trained_rows:,} rows — "
                   f"R²={fresh.metrics.groundwater_r2}, F1={fresh.metrics.flood_f1}")

    st.markdown("---")
    st.markdown("#### FEATURE IMPORTANCE (FITTED GROUNDWATER MODEL)")
    importance = model.feature_importance()
    fig_feat = px.bar(x=list(importance.keys()), y=list(importance.values()),
                      labels={"x": "Feature", "y": "Importance"}, title="Feature Importance")
    fig_feat.update_layout(paper_bgcolor="#ffffff", font=dict(color="#000000"))
    st.plotly_chart(fig_feat, width="stretch")

    st.markdown("---")
    st.markdown("#### ANOMALY DETECTION (Z-SCORE ON HISTORICAL RAINFALL)")
    district = st.selectbox("District", state_df["district"].tolist(), key="anomaly_district")
    if st.button("RUN ANOMALY DETECTION"):
        anomalies = detect_anomalies(district)
        if anomalies.empty:
            st.info(f"No rainfall anomalies beyond 2σ found for {district}.")
        else:
            st.warning(f"Detected {len(anomalies)} anomalous months in {district}:")
            st.dataframe(anomalies, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("#### AI RECOMMENDATIONS ENGINE")
    rec_state = st.selectbox("State", list(PRIMARY_STATES), key="rec_state")
    rec_budget = st.select_slider("Budget Tier", ["low", "medium", "high"], value="medium")
    if st.button("GENERATE RECHARGE RECOMMENDATIONS"):
        plan = get_water_ai().suggest_recharge_plan(rec_state, "Representative District", 100, 800, rec_budget)
        st.success("Recommendations generated")
        for item in plan["recommended_methods"]:
            st.markdown(f"- **{item['method']}**: {item['effectiveness']} effectiveness, "
                        f"{item['cost']} cost, {item['recharge_potential_mld']} MLD")


def tab_iot(state_df: pd.DataFrame) -> None:
    st.markdown("### IOT SENSOR NETWORK *(SIMULATED TELEMETRY)*")
    iot_district = st.selectbox("Select District", state_df["district"].tolist(), key="iot_district")
    row = state_df[state_df["district"] == iot_district]
    base_gw = float(row.iloc[0]["groundwater_level_m"]) if not row.empty else 15.0

    readings = iot_readings(iot_district, base_gw)

    col_map, col_status = st.columns(2)
    with col_map:
        st.markdown("**Sensor Deployment Map**")
        lat = float(row.iloc[0]["lat"]) if not row.empty else 31.5
        lon = float(row.iloc[0]["lon"]) if not row.empty else 75.5
        iot_map = folium.Map(location=[lat, lon], zoom_start=10, tiles="cartodbpositron")
        folium.Marker([lat, lon], popup=f"Rain Gauge — {iot_district}", icon=folium.Icon(color="blue")).add_to(iot_map)
        folium.Marker([lat + 0.05, lon + 0.03], popup=f"Groundwater Sensor — {iot_district}", icon=folium.Icon(color="green")).add_to(iot_map)
        folium.Marker([lat - 0.03, lon + 0.02], popup=f"River Gauge — {iot_district}", icon=folium.Icon(color="red")).add_to(iot_map)
        st_folium(iot_map, width="stretch", height=300)

    with col_status:
        st.markdown("**Live Readings (seeded per day)**")
        r1, r2, r3 = st.columns(3)
        r1.metric("Groundwater", f"{readings['groundwater_m']} m")
        r2.metric("Rainfall 24h", f"{readings['rainfall_mm_24h']} mm")
        r3.metric("River Level", f"{readings['river_level_m']} m")

    st.markdown("---")
    st.markdown("#### THRESHOLD EVALUATION")
    t1, t2 = st.columns(2)
    with t1:
        gw_threshold = st.number_input("GW Critical Level (m)", value=8.0, key="gw_thresh")
        rain_threshold = st.number_input("Rainfall Alert (mm/24h)", value=80.0, key="rain_thresh")
    with t2:
        triggered: list[str] = []
        if readings["groundwater_m"] <= gw_threshold:
            triggered.append(f"GW-001 below critical level ({readings['groundwater_m']} m ≤ {gw_threshold} m)")
        if readings["rainfall_mm_24h"] >= rain_threshold:
            triggered.append(f"RG-042 heavy rainfall ({readings['rainfall_mm_24h']} mm ≥ {rain_threshold} mm)")
        if triggered:
            st.error(f"{len(triggered)} threshold breach(es):")
            for item in triggered:
                st.markdown(f"- {item}")
        else:
            st.success("All sensors within configured thresholds.")

    st.markdown("---")
    st.markdown("#### NETWORK HEALTH")
    seed = int(hashlib.md5(f"network|{date.today()}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    total, offline = 156, int(rng.integers(3, 9))
    warning = int(rng.integers(1, 6))
    online = total - offline - warning
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Total Sensors", total)
    h2.metric("Online", online)
    h3.metric("Offline", offline)
    h4.metric("Warning", warning)


def tab_delhi(df: pd.DataFrame) -> None:
    st.markdown("### DELHI WATER MANAGEMENT")
    delhi_df = df[df["state"] == "Delhi"]
    if delhi_df.empty:
        st.warning("Delhi dataset unavailable.")
        return

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Districts", len(delhi_df))
    d2.metric("Population", f"{delhi_df['population'].sum() / 1e6:.1f}M")
    d3.metric("Avg Rainfall", f"{delhi_df['avg_rainfall_mm'].mean():.0f}mm")
    d4.metric("Avg GW Level", f"{delhi_df['groundwater_level_m'].mean():.1f}m")

    st.markdown("---")
    st.markdown("#### DISTRICT CARDS")
    for row in delhi_df.itertuples():
        st.markdown(severity_card(row.district, row.severity, row.river,
                                  row.avg_rainfall_mm, row.groundwater_level_m,
                                  row.main_risk_factors), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### DELHI MAP")
    delhi_map = folium.Map(location=[28.61, 77.21], zoom_start=11, tiles="cartodbpositron")
    for row in delhi_df.itertuples():
        folium.CircleMarker(
            [row.lat, row.lon], radius=12,
            color=SEVERITY_COLORS.get(row.severity, "#000000"), fill=True, fillOpacity=0.7,
            popup=f"<b>{row.district}</b><br>Severity: {row.severity}<br>GW: {row.groundwater_level_m}m",
        ).add_to(delhi_map)
    st_folium(delhi_map, width="stretch", height=500)

    st.markdown("---")
    st.markdown("#### PROBLEMS & SOLUTIONS")
    problems = [
        ("Yamuna River Pollution", "Industrial waste treatment, STPs upgrade, continuous monitoring."),
        ("Groundwater Depletion", "Rainwater harvesting, wastewater reuse, aquifer recharge."),
        ("Flooding during Monsoon", "Drain improvement, flood channels, early warning systems."),
        ("Water Scarcity", "Desalination plants, recycled water usage, public awareness."),
        ("Sewage Overflow", "STP capacity upgrade, separate stormwater drains, IoT monitoring."),
        ("Infrastructure Aging", "Pipeline replacement, smart meters, leak detection."),
    ]
    for problem, solution in problems:
        st.markdown(
            '<div style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            'border:2px solid #00d4ff;border-radius:10px;padding:15px;margin:10px 0;">'
            f'<div style="font-size:18px;font-weight:bold;color:#ff6b6b;margin-bottom:8px;">PROBLEM: {problem}</div>'
            f'<div style="font-size:14px;color:#e0e0e0;"><span style="color:#00d4ff;font-weight:600;">SOLUTIONS:</span> {solution}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### YAMUNA QUALITY SNAPSHOT")
    q1, q2, q3 = st.columns(3)
    q1.metric("BOD", "8.5 mg/L", "Above safe limit", delta_color="inverse")
    q2.metric("Dissolved Oxygen", "4.2 mg/L", "Below ideal", delta_color="inverse")
    q3.metric("Coliform", "5000 MPN/100ml", "High contamination", delta_color="inverse")


def tab_disputes(selected_state: str) -> None:
    st.markdown("### WATER DISPUTES & FUTURE INFRASTRUCTURE")

    disputes = pd.DataFrame([
        {"states": "Punjab vs Haryana", "issue": "Satluj-Yamuna Link Canal", "status": "Pending Supreme Court"},
        {"states": "Karnataka vs Tamil Nadu", "issue": "Cauvery Water Sharing", "status": "CWC Monitoring"},
        {"states": "Andhra Pradesh vs Telangana", "issue": "Godavari Water Allocation", "status": "Bipartite Talks"},
        {"states": "Maharashtra vs Gujarat", "issue": "Narmada Dam Levels", "status": "Resolved"},
        {"states": "West Bengal vs Jharkhand", "issue": "Damodar River Water", "status": "Negotiations"},
        {"states": "Delhi vs Haryana", "issue": "Yamuna Pollution & Flow", "status": "NGT Monitoring"},
    ])
    st.markdown("#### INTER-STATE DISPUTES")
    st.dataframe(disputes, width="stretch", hide_index=True)

    indus = pd.DataFrame([
        {"project": "Kishenganga (NHPC)", "river": "Jhelum", "capacity": "330 MW", "status": "Operational"},
        {"project": "Ratle (GHPC)", "river": "Chenab", "capacity": "850 MW", "status": "Under Construction"},
        {"project": "Baglihar (JKSPDC)", "river": "Chenab", "capacity": "450 MW", "status": "Operational"},
        {"project": "Salal (NHPC)", "river": "Chenab", "capacity": "690 MW", "status": "Operational"},
        {"project": "Tehri (THDC)", "river": "Bhagirathi", "capacity": "1000 MW", "status": "Operational"},
        {"project": "Shahpur Kandi (PSPCL)", "river": "Ravi", "capacity": "206 MW", "status": "Under Construction"},
    ])
    st.markdown("#### INDUS WATER TREATY PROJECTS")
    st.dataframe(indus, width="stretch", hide_index=True)

    i1, i2, i3 = st.columns(3)
    i1.metric("Eastern Rivers (India)", "14.5 MAF")
    i2.metric("Western Rivers (Pakistan)", "33 MAF")
    i3.metric("India Utilization Target", "80%")

    st.markdown("---")
    st.markdown("#### AI DISASTER RISK ASSESSMENT *(REFERENCE MATRIX)*")
    risk_matrix = {
        "Punjab": {"flood": "Medium", "drought": "Low", "overall": 45},
        "Delhi": {"flood": "High", "drought": "Medium", "overall": 65},
        "Manipur": {"flood": "Extreme", "drought": "Low", "overall": 80},
    }
    assessment = risk_matrix.get(selected_state, risk_matrix["Punjab"])
    a1, a2, a3 = st.columns(3)
    a1.metric("Flood Risk", assessment["flood"])
    a2.metric("Drought Risk", assessment["drought"])
    a3.metric("Overall Score", f"{assessment['overall']}/100")
    if assessment["overall"] > 60 and st.button("DISPATCH DISASTER ALERT"):
        open_alert_modal(
            f"DISASTER RISK ALERT — {selected_state}",
            f"Flood risk: {assessment['flood']}, overall score {assessment['overall']}/100. "
            "Take immediate preventive measures.")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="header-bar"><div><div class="header-title">JAL SAATHI</div>'
        '<div class="header-subtitle">WATER RESOURCE MANAGEMENT SYSTEM</div></div>'
        '<div style="text-align:right;color:#fff;"><div style="font-size:12px;">DEVELOPED BY TEAM GIT HAPPENS</div>'
        '<div style="font-size:12px;">AI-POWERED SOLUTIONS</div></div></div>',
        unsafe_allow_html=True,
    )

    _, all_states_df = load_data()
    selected_state, raw_state_df, severities, high_risk_only = render_sidebar(all_states_df)

    state_df = raw_state_df[raw_state_df["severity"].isin(severities)] if severities else raw_state_df
    if high_risk_only:
        state_df = state_df[state_df["severity"].isin(["Extreme", "Severe", "High"])]
    state_df = state_df.assign(_rank=state_df["severity"].map(SEVERITY_RANK)).sort_values("_rank").drop(columns="_rank")

    counts = {level: int((state_df["severity"] == level).sum()) for level in SEVERITY_ORDER}
    risk_status = ("EXTREME" if counts["Extreme"] else "SEVERE" if counts["Severe"]
                   else "HIGH" if counts["High"] else "NORMAL")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("TOTAL POPULATION", f"{state_df['population'].sum():,.0f}")
    k2.metric("AVG RAINFALL", f"{state_df['avg_rainfall_mm'].mean():.0f} mm")
    k3.metric("GROUNDWATER LEVEL", f"{state_df['groundwater_level_m'].mean():.1f} m")
    k4.metric("RISK STATUS", risk_status)

    if risk_status in ("EXTREME", "SEVERE") and st.button("TRIGGER ALERT"):
        open_alert_modal(
            f"{risk_status} FLOOD WARNING",
            f"High flood risk detected in {selected_state}. Immediate action required. "
            f"{counts['Extreme'] + counts['Severe']} districts at severe risk.")

    st.markdown("---")

    tabs = st.tabs([label.upper() for label in NAV_OPTIONS])
    with tabs[0]:
        tab_dashboard(state_df, selected_state, counts, risk_status)
    with tabs[1]:
        tab_map(state_df)
    with tabs[2]:
        tab_charts(state_df, selected_state)
    with tabs[3]:
        tab_alerts(state_df, selected_state)
    with tabs[4]:
        tab_groundwater_ai(get_model(), state_df)
    with tabs[5]:
        tab_replenishment(get_water_ai(), state_df)
    with tabs[6]:
        tab_dams(get_dam_manager(), selected_state)
    with tabs[7]:
        tab_applied_ai(get_model(), state_df)
    with tabs[8]:
        tab_iot(state_df)
    with tabs[9]:
        df, _ = load_data()
        tab_delhi(df)
    with tabs[10]:
        tab_disputes(selected_state)

    st.markdown("<div class='footer-bar'>JAL SAATHI | Water Resource Management System | "
                "Developed by Team Git Happens | Version 2.0</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
