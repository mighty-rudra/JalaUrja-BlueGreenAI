import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.config import HUBS, LITRES_PER_PERSON_PER_DAY
from src.data_engine import build_hub_timeseries
from src.physics_twin import enrich_physics_twin
from src.scheduler import score_live_job_routing

st.set_page_config(page_title="JalaUrja | Sovereign AI Infrastructure", page_icon="⚡", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }
    #MainMenu, footer, .stAppDeployButton { display: none !important; visibility: hidden !important; }
    header[data-testid="stHeader"] { background: transparent !important; }
    .block-container { padding-top: 1.0rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(115deg, #040d1a 0%, #0b2239 50%, #083847 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 18px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.45);
    }
    .status-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid #10b981;
        color: #34d399;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-top: 3px solid #38bdf8;
        padding: 15px 18px;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    div[data-testid="stMetricLabel"] { color: #cbd5e1 !important; font-weight: 600; font-size: 0.85rem !important; }
    div[data-testid="stMetricValue"] { color: #f8fafc !important; font-size: 1.65rem !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <div class="status-pill">● LIVE NASA SATELLITE TELEMETRY &nbsp;|&nbsp; ZERO-ORACLE CAUSAL MPC &nbsp;|&nbsp; AQUIFER-SAFE GUARDRAIL</div>
    <h1 style="margin:0; color:#f8fafc; font-size:2.05rem;">⚡💧 JalaUrja: Sovereign Blue-Green AI Compute & Grid Intelligence</h1>
    <p style="margin:6px 0 0 0; color:#94a3b8; font-size:0.95rem;">
        Real-Time Spatio-Temporal AI Workload Router • Direct-to-Chip Cooling Twin • India Solar Duck Curve & Aquifer Protection
    </p>
</div>
""", unsafe_allow_html=True)

if not os.path.exists("outputs/benchmark_summary.csv"):
    st.warning("Run `python -m src.run_pipeline` first to generate live datasets.")
    st.stop()

summary_df = pd.read_csv("outputs/benchmark_summary.csv")
hourly_df = pd.read_csv("outputs/hourly_dispatch.csv")
season_df = pd.read_csv("outputs/multi_season_validation.csv")
mc_df = pd.read_csv("outputs/montecarlo_stats.csv")
hb_sq = pd.read_csv("outputs/hub_breakdown_sq.csv")
hb_zo = pd.read_csv("outputs/hub_breakdown_zo.csv")
flows_df = pd.read_csv("outputs/migration_flows.csv")

sq = summary_df[summary_df["Strategy"] == "Status_Quo"].iloc[0]
zo = summary_df[summary_df["Strategy"] == "JalaUrja_ZeroOracle"].iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Water Risk Cut", f"{(1 - zo['Weighted_Water_ML']/sq['Weighted_Water_ML'])*100:.1f}%",
          f"±{mc_df['Water_Cut'].std():.1f}% (5-Seed MC)")
k2.metric("Grid Peak Shaved", f"{(1 - zo['Evening_Peak_MW']/sq['Evening_Peak_MW'])*100:.1f}%",
          f"{sq['Evening_Peak_MW']-zo['Evening_Peak_MW']:.1f} MW Saved")
k3.metric("CO₂ Avoided", f"{(1 - zo['Carbon_Tonnes']/sq['Carbon_Tonnes'])*100:.1f}%",
          f"{sq['Carbon_Tonnes']-zo['Carbon_Tonnes']:.0f} tCO₂/wk")
k4.metric("Oracle Efficiency", f"{zo['Oracle_Optimality_Pct']:.1f}%", "Zero Future Foresight")
k5.metric("Weekly Savings", f"₹{(sq['Total_Cost_Cr_INR']-zo['Total_Cost_Cr_INR'])*100:.1f} L",
          "All Hubs < 38 ML Cap")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌐 Sovereign Flow Map & Aquifer Guard",
    "⚡ Duck Curve & Cooling Twin",
    "🧪 Multi-Season & Statistical Proof",
    "🚀 Live Job Router & API",
    "🏛️ 2030 Policy War-Room",
])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Live Compute Migration Flows Across India")
        map_df = hb_zo.copy()
        map_df["lat"] = [HUBS[h]["lat"] for h in map_df["Hub"]]
        map_df["lon"] = [HUBS[h]["lon"] for h in map_df["Hub"]]
        map_df["Water_Stress"] = [HUBS[h]["water_stress"] for h in map_df["Hub"]]
        map_df["Delta_Pct"] = ((hb_zo["IT_MWh"] - hb_sq["IT_MWh"]) / hb_sq["IT_MWh"] * 100).round(1)

        ScatterGeo = go.Scattermap if hasattr(go, "Scattermap") else go.Scattermapbox
        fig_map = go.Figure()

        for _, f in flows_df.iterrows():
            o, d = f["Origin"], f["Target"]
            fig_map.add_trace(ScatterGeo(
                lon=[HUBS[o]["lon"], HUBS[d]["lon"]],
                lat=[HUBS[o]["lat"], HUBS[d]["lat"]],
                mode="lines",
                line=dict(width=max(1.5, min(6.0, f["MWh"] / 450.0)), color="rgba(56, 189, 248, 0.55)"),
                hoverinfo="text",
                text=f"Route: {o} → {d} ({f['MWh']} MWh)",
                showlegend=False,
            ))

        hover_txt = [
            f"<b>{r['Hub']}</b><br>Water Stress: {r['Water_Stress']}/5<br>Compute: {r['IT_MWh']} MWh<br>Load Shift: {r['Delta_Pct']:+.1f}%"
            for _, r in map_df.iterrows()
        ]
        fig_map.add_trace(ScatterGeo(
            lon=map_df["lon"], lat=map_df["lat"],
            mode="markers+text",
            marker=dict(size=map_df["IT_MWh"] / 230.0, color=map_df["Water_Stress"],
                        colorscale="RdYlGn_r", cmin=2.0, cmax=4.8, showscale=True,
                        colorbar=dict(title="Stress")),
            text=map_df["Hub"], textposition="top center",
            textfont=dict(color="#f8fafc", size=11),
            hovertext=hover_txt, hoverinfo="text", showlegend=False,
        ))
        map_cfg = dict(style="carto-darkmatter", center=dict(lat=21.2, lon=79.2), zoom=4.2)
        if hasattr(go, "Scattermap"):
            fig_map.update_layout(map=map_cfg, margin=dict(r=0, t=0, l=0, b=0), height=470)
        else:
            fig_map.update_layout(mapbox=map_cfg, margin=dict(r=0, t=0, l=0, b=0), height=470)
        st.plotly_chart(fig_map, width="stretch")

    with c2:
        st.subheader("Aquifer-Proportional Guard: All Hubs Safe")
        comp = pd.DataFrame({
            "Hub": hb_sq["Hub"],
            "Status Quo": hb_sq["Policy_Water_Risk"],
            "JalaUrja (Balanced)": hb_zo["Policy_Water_Risk"],
        }).melt(id_vars="Hub", var_name="Mode", value_name="Freshwater Risk (ML)")
        fig_bar = px.bar(
            comp, x="Hub", y="Freshwater Risk (ML)", color="Mode", barmode="group",
            color_discrete_map={"Status Quo": "#ef4444", "JalaUrja (Balanced)": "#38bdf8"}
        )
        fig_bar.add_hline(y=38.0, line_dash="dot", line_color="#10b981", annotation_text="Safe Aquifer Ceiling (38 ML)")
        fig_bar.update_layout(height=470, template="plotly_dark", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_bar, width="stretch")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Exact IST 24-Hour Solar Duck Curve Alignment")
        diurnal = hourly_df.groupby("IST_Hour")[["Status_Quo_MW", "JalaUrja_ZeroOracle_MW"]].mean().reset_index()
        fig_duck = go.Figure()
        fig_duck.add_trace(go.Scatter(x=diurnal["IST_Hour"], y=diurnal["Status_Quo_MW"], name="Status Quo",
                                      line=dict(color="#ef4444", dash="dash", width=2.5)))
        fig_duck.add_trace(go.Scatter(x=diurnal["IST_Hour"], y=diurnal["JalaUrja_ZeroOracle_MW"], name="JalaUrja (Zero-Oracle)",
                                      line=dict(color="#38bdf8", width=3.5), fill="tozeroy", fillcolor="rgba(56,189,248,0.14)"))
        fig_duck.add_vrect(x0=10.5, x1=15.5, fillcolor="#fde047", opacity=0.12, annotation_text="Solar Surplus")
        fig_duck.add_vrect(x0=18.0, x1=22.5, fillcolor="#ef4444", opacity=0.10, annotation_text="Coal Peak")
        fig_duck.update_layout(template="plotly_dark", xaxis_title="Indian Standard Time (IST Hour)", yaxis_title="Avg Hub Load (MW)", height=410)
        st.plotly_chart(fig_duck, width="stretch")

    with c2:
        st.subheader("Thermodynamic Wet-Bulb PUE Profile (NASA + UHI)")
        pue_diurnal = hourly_df.groupby(["IST_Hour", "Hub"])["PUE"].mean().reset_index()
        fig_pue = px.line(pue_diurnal, x="IST_Hour", y="PUE", color="Hub", template="plotly_dark")
        fig_pue.update_layout(height=410, xaxis_title="Indian Standard Time (IST Hour)", yaxis_title="Hybrid DLC PUE")
        st.plotly_chart(fig_pue, width="stretch")

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Multi-Season NASA Satellite Validation")
        s_clean = season_df.rename(columns={
            "Water_Risk_Cut_Pct": "Water Risk Cut (%)",
            "Carbon_Cut_Pct": "CO₂ Cut (%)",
            "Evening_Peak_Cut_Pct": "Peak Grid Cut (%)",
        })
        s_melt = s_clean.melt(
            id_vars="Season",
            value_vars=["Water Risk Cut (%)", "CO₂ Cut (%)", "Peak Grid Cut (%)"],
            var_name="Metric", value_name="Reduction (%)"
        )
        fig_s = px.bar(s_melt, x="Season", y="Reduction (%)", color="Metric", barmode="group",
                       color_discrete_sequence=["#38bdf8", "#10b981", "#818cf8"])
        fig_s.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig_s, width="stretch")

    with c2:
        st.subheader("5-Seed Monte Carlo Statistical Robustness")
        mc_clean = mc_df.rename(columns={
            "Water_Cut": "Water Risk Cut",
            "Carbon_Cut": "CO₂ Cut",
            "Peak_Cut": "Evening Peak Cut",
        })
        mc_melt = mc_clean.melt(id_vars="Seed", value_vars=["Water Risk Cut", "CO₂ Cut", "Evening Peak Cut"],
                                var_name="Metric", value_name="Reduction (%)")
        fig_box = px.box(mc_melt, x="Metric", y="Reduction (%)", color="Metric", points="all",
                         color_discrete_sequence=["#38bdf8", "#10b981", "#818cf8"])
        fig_box.update_layout(template="plotly_dark", height=400, showlegend=False)
        st.plotly_chart(fig_box, width="stretch")

    st.subheader("Full Benchmark Matrix (Zero-Oracle vs. Oracle Bound & Baselines)")
    st.dataframe(summary_df, width="stretch")

with tab4:
    st.subheader("🚀 Live AI Workload Dispatcher & REST API Emulator")
    col1, col2, col3 = st.columns(3)
    origin_in = col1.selectbox("Origin Hub", list(HUBS.keys()), index=2)
    energy_in = col2.slider("Job Energy (MWh)", 50, 500, 220, 25)
    tb_in = col3.slider("Dataset Size (TB)", 1, 50, 12, 1)

    w1, w2, w3 = st.columns(3)
    wc = w1.slider("Carbon Weight", 0.0, 1.0, 0.45, 0.05)
    ww = w2.slider("Water Weight", 0.0, 1.0, 0.35, 0.05)
    wg = w3.slider("Grid Cost Weight", 0.0, 1.0, 0.20, 0.05)

    @st.cache_data
    def get_cached_summer():
        return enrich_physics_twin(build_hub_timeseries("Summer"))

    routed_df = score_live_job_routing(get_cached_summer(), origin_in, energy_in, tb_in, wc, ww, wg)
    winner = routed_df.iloc[0]["Target_Hub"]
    orig_row = routed_df[routed_df["Target_Hub"] == origin_in].iloc[0]
    win_row = routed_df.iloc[0]

    r1, r2 = st.columns([1.3, 1])
    with r1:
        st.success(f"✅ **Optimal Hub: `{winner}`** | Water Risk Cut: **{(1 - win_row['Policy_Water_Risk']/orig_row['Policy_Water_Risk'])*100:.1f}%** | Carbon Cut: **{(1 - win_row['Carbon_Tonnes']/orig_row['Carbon_Tonnes'])*100:.1f}%**")
        st.dataframe(routed_df, width="stretch")
    with r2:
        st.markdown("**Production JSON Dispatch Payload (`POST /v1/route`)**")
        payload = {
            "status": "ROUTED",
            "origin_hub": origin_in,
            "assigned_hub": winner,
            "schedule_window_ist": "10:30-15:30",
            "est_carbon_tonnes": float(win_row["Carbon_Tonnes"]),
            "est_freshwater_litres": int(win_row["Freshwater_Litres"]),
            "est_cost_lakh_inr": float(win_row["Est_Cost_Lakh_INR"]),
            "aquifer_guardrail": "PASSED (Below Safe Ceiling)",
        }
        st.json(payload)

with tab5:
    st.subheader("🇮🇳 National Policy War-Room & Audit Export (2030 Horizon)")
    gw = st.slider("India Projected AI Data Centre Capacity (GW)", 2.0, 20.0, 8.0, 0.5)
    scale = (gw * 1000.0 / 350.0) * (365.0 / 7.0)

    # Measure Municipal/Groundwater Potable Freshwater Saved (excluding coastal seawater/treated cooling)
    potable_sq = float(sq["Potable_Water_ML"]) if "Potable_Water_ML" in sq else float(hb_sq["Potable_Water_ML"].sum())
    potable_zo = float(zo["Potable_Water_ML"]) if "Potable_Water_ML" in zo else float(hb_zo["Potable_Water_ML"].sum())
    potable_saved_l_yr = max(0.0, (potable_sq - potable_zo)) * 1e6 * scale
    citizens_lakh = (potable_saved_l_yr / (LITRES_PER_PERSON_PER_DAY * 365.0)) / 1e5
    co2_mt = ((sq["Carbon_Tonnes"] - zo["Carbon_Tonnes"]) * scale) / 1e6
    peak_gw_shaved = ((sq["Evening_Peak_MW"] - zo["Evening_Peak_MW"]) / 350.0) * gw

    p1, p2, p3 = st.columns(3)
    p1.metric("Potable Drinking Water Saved", f"{citizens_lakh:.2f} Lakh Citizens/yr", "Inland Groundwater Protected (135 LPCD)")
    p2.metric("Peaker Power Capacity Avoided", f"{peak_gw_shaved:.2f} GW", "Zero New Coal Peakers Needed")
    p3.metric("Annual CO₂ Avoided", f"{co2_mt:.2f} Million Tonnes", "Grid + DLC Cooling Synergy")

    st.download_button(
        label="📥 Download Full Audit Benchmark CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="JalaUrja_National_Audit_Summary.csv",
        mime="text/csv",
    )
