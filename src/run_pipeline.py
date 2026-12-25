import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.data_engine import build_hub_timeseries, generate_workloads
from src.physics_twin import enrich_physics_twin
from src.scheduler import run_status_quo, run_zero_oracle_scheduler, run_milp_oracle
from src.config import HUBS, SEASONS, HORIZON_HOURS, LITRES_PER_PERSON_PER_DAY

OUT_DIR = "outputs"

def composite_gain(m, sq):
    w_cut = 1 - m["Weighted_Water_ML"] / sq["Weighted_Water_ML"]
    c_cut = 1 - m["Carbon_Tonnes"] / sq["Carbon_Tonnes"]
    p_cut = 1 - m["Evening_Peak_MW"] / sq["Evening_Peak_MW"]
    return 0.35 * w_cut + 0.45 * c_cut + 0.20 * p_cut

def generate_pro_figures(summary_df, hb_sq, hb_zo, season_df, d_sq, d_zo, hub_summer):
    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "grid.color": "#e2e8f0",
    })
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    metrics = ["Carbon_Tonnes", "Weighted_Water_ML", "Evening_Peak_MW"]
    labels = ["CO2 Emissions", "Freshwater Risk", "Evening Grid Peak"]
    strats = ["Status_Quo", "Carbon_Only", "JalaUrja_ZeroOracle", "JalaUrja_OracleBound"]
    colors = ["#ef4444", "#f59e0b", "#0284c7", "#0f766e"]
    x = np.arange(len(metrics))
    w = 0.19
    base = summary_df[summary_df["Strategy"] == "Status_Quo"].iloc[0]

    for idx, (s, c) in enumerate(zip(strats, colors)):
        row = summary_df[summary_df["Strategy"] == s].iloc[0]
        vals = [row[m] / base[m] * 100 for m in metrics]
        bars = axes[0, 0].bar(x + (idx - 1.5) * w, vals, w, label=s.replace("_", " "), color=c)
        for b in bars:
            axes[0, 0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.0f}%", ha="center", fontsize=7.5, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[0, 0].set_ylim(0, 118)
    axes[0, 0].set_ylabel("% of Status Quo (Lower is Better)", fontweight="bold")
    axes[0, 0].set_title("A. Zero-Oracle Real-Time Performance vs. Theoretical Bound", fontsize=12, fontweight="bold", pad=10)
    axes[0, 0].legend(frameon=False, fontsize=8.5, ncol=2)
    axes[0, 0].spines[["top", "right"]].set_visible(False)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.6)

    hubs = hb_sq["Hub"].values
    xh = np.arange(len(hubs))
    axes[0, 1].bar(xh - 0.18, hb_sq["Policy_Water_Risk"], 0.35, label="Status Quo", color="#ef4444", alpha=0.88)
    axes[0, 1].bar(xh + 0.18, hb_zo["Policy_Water_Risk"], 0.35, label="JalaUrja (Anti-Dumping <=30%)", color="#0284c7", alpha=0.92)
    axes[0, 1].axhline(38.0, color="#10b981", linestyle=":", linewidth=1.8, label="Safe Aquifer Ceiling")
    axes[0, 1].set_xticks(xh)
    axes[0, 1].set_xticklabels(hubs, rotation=20, fontweight="bold")
    axes[0, 1].set_ylabel("Policy-Weighted Freshwater Risk (ML)", fontweight="bold")
    axes[0, 1].set_title("B. Balanced Regional Aquifer De-Risking (No Single-City Dumping)", fontsize=12, fontweight="bold", pad=10)
    axes[0, 1].legend(frameon=False, fontsize=8.5)
    axes[0, 1].spines[["top", "right"]].set_visible(False)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.6)

    xs = np.arange(len(season_df))
    axes[1, 0].bar(xs - 0.25, season_df["Water_Risk_Cut_Pct"], 0.24, label="Water Risk Cut %", color="#0284c7")
    axes[1, 0].bar(xs, season_df["Carbon_Cut_Pct"], 0.24, label="CO2 Cut %", color="#10b981")
    axes[1, 0].bar(xs + 0.25, season_df["Evening_Peak_Cut_Pct"], 0.24, label="Evening Peak Cut %", color="#6366f1")
    axes[1, 0].set_xticks(xs)
    axes[1, 0].set_xticklabels(season_df["Season"], fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Improvement vs. Status Quo (%)", fontweight="bold")
    axes[1, 0].set_title("C. Multi-Season NASA Satellite Validation (2026)", fontsize=12, fontweight="bold", pad=10)
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].spines[["top", "right"]].set_visible(False)
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.6)

    sq_24 = np.sum([d_sq[h] for h in HUBS], axis=0).reshape(7, 24).mean(axis=0)
    zo_24 = np.sum([d_zo[h] for h in HUBS], axis=0).reshape(7, 24).mean(axis=0)
    ist_hrs = hub_summer["Mumbai"]["IST_Hour"].values[:24]
    order = np.argsort(ist_hrs)
    axes[1, 1].plot(ist_hrs[order], sq_24[order], "--", linewidth=2.2, color="#ef4444", label="Status Quo Fleet Load (MW)")
    axes[1, 1].plot(ist_hrs[order], zo_24[order], "-", linewidth=2.8, color="#0284c7", label="JalaUrja Zero-Oracle Load (MW)")
    axes[1, 1].axvspan(10.5, 15.5, color="#fde047", alpha=0.25, label="IST Solar Surplus (10:30-15:30)")
    axes[1, 1].axvspan(18.0, 22.5, color="#fca5a5", alpha=0.20, label="IST Coal Peak Ramp (18:00-22:30)")
    axes[1, 1].set_xlabel("Indian Standard Time (IST Hour)", fontweight="bold")
    axes[1, 1].set_ylabel("National Fleet IT Load (MW)", fontweight="bold")
    axes[1, 1].set_title("D. Exact IST Solar-Window Shifting & Peak Shaving", fontsize=12, fontweight="bold", pad=10)
    axes[1, 1].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1, 1].spines[["top", "right"]].set_visible(False)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("JalaUrja: Zero-Oracle Blue-Green AI Infrastructure Scheduling Across India", fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUT_DIR, "executive_publication_figures.png"), dpi=220)
    plt.close()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("\n================ JALA-URJA SOVEREIGN BLUE-GREEN AI ENGINE ================")

    hub_summer = enrich_physics_twin(build_hub_timeseries("Summer"))
    inf_mw, jobs_df = generate_workloads(seed=42, num_batch_jobs=90)

    print("[1/5] Baseline 1: Status Quo (Origin-Fixed ASAP)...")
    m_sq, d_sq = run_status_quo(hub_summer, inf_mw, jobs_df)

    print("[2/5] Baseline 2: Carbon-Only Oracle (Big-Tech Standard)...")
    m_co, d_co = run_milp_oracle(hub_summer, inf_mw, jobs_df, m_sq, 1.0, 0.0, 0.05, "CarbonOnly")

    print("[3/5] PRODUCTION: JalaUrja Zero-Oracle (Anti-Dumping + Noisy Forecast + Ckpt)...")
    m_zo, d_zo = run_zero_oracle_scheduler(hub_summer, inf_mw, jobs_df, 0.45, 0.35, 0.20)

    print("[4/5] Theoretical Upper Bound: JalaUrja Full-Foresight Oracle...")
    m_or, d_or = run_milp_oracle(hub_summer, inf_mw, jobs_df, m_sq, 0.45, 0.35, 0.20, "JointOracle")

    opt_ratio = (composite_gain(m_zo, m_sq) / max(1e-6, composite_gain(m_or, m_sq))) * 100.0

    rows = []
    for label, m in [
        ("Status_Quo", m_sq), ("Carbon_Only", m_co),
        ("JalaUrja_ZeroOracle", m_zo), ("JalaUrja_OracleBound", m_or)
    ]:
        row = {k: v for k, v in m.items() if k not in ("Hub_Breakdown", "Flows")}
        row["Strategy"] = label
        row["Oracle_Optimality_Pct"] = round(opt_ratio, 1) if label == "JalaUrja_ZeroOracle" else (100.0 if "OracleBound" in label else 0.0)
        rows.append(row)
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(OUT_DIR, "benchmark_summary.csv"), index=False)

    m_sq["Hub_Breakdown"].to_csv(os.path.join(OUT_DIR, "hub_breakdown_sq.csv"), index=False)
    m_zo["Hub_Breakdown"].to_csv(os.path.join(OUT_DIR, "hub_breakdown_zo.csv"), index=False)
    pd.DataFrame(m_zo["Flows"]).to_csv(os.path.join(OUT_DIR, "migration_flows.csv"), index=False)

    hourly_rows = []
    for h in HUBS:
        for t in range(HORIZON_HOURS):
            hourly_rows.append({
                "Hub": h, "Hour": t, "IST_Hour": round(hub_summer[h]["IST_Hour"].iloc[t], 1),
                "Status_Quo_MW": round(d_sq[h][t], 2),
                "JalaUrja_ZeroOracle_MW": round(d_zo[h][t], 2),
                "Carbon_g_kWh": round(hub_summer[h]["Carbon_g_kWh"].iloc[t], 1),
                "WetBulb_C": round(hub_summer[h]["WetBulb_C"].iloc[t], 2),
                "PUE": round(hub_summer[h]["PUE"].iloc[t], 3),
            })
    pd.DataFrame(hourly_rows).to_csv(os.path.join(OUT_DIR, "hourly_dispatch.csv"), index=False)

    print("[5/5] Multi-Season NASA Validation & 5-Seed Monte Carlo Confidence Intervals...")
    season_rows = []
    for s_name in SEASONS:
        h_s = enrich_physics_twin(build_hub_timeseries(s_name))
        msq_s, _ = run_status_quo(h_s, inf_mw, jobs_df)
        mzo_s, _ = run_zero_oracle_scheduler(h_s, inf_mw, jobs_df, 0.45, 0.35, 0.20)
        season_rows.append({
            "Season": s_name,
            "Water_Risk_Cut_Pct": round((1 - mzo_s["Weighted_Water_ML"] / msq_s["Weighted_Water_ML"]) * 100, 2),
            "Carbon_Cut_Pct": round((1 - mzo_s["Carbon_Tonnes"] / msq_s["Carbon_Tonnes"]) * 100, 2),
            "Evening_Peak_Cut_Pct": round((1 - mzo_s["Evening_Peak_MW"] / msq_s["Evening_Peak_MW"]) * 100, 2),
            "Cost_Saved_Cr_Week": round(msq_s["Total_Cost_Cr_INR"] - mzo_s["Total_Cost_Cr_INR"], 3),
        })
    season_df = pd.DataFrame(season_rows)
    season_df.to_csv(os.path.join(OUT_DIR, "multi_season_validation.csv"), index=False)

    mc_rows = []
    for sd in [11, 22, 42, 77, 108]:
        inf_m, j_m = generate_workloads(seed=sd, num_batch_jobs=90)
        ms, _ = run_status_quo(hub_summer, inf_m, j_m)
        mz, _ = run_zero_oracle_scheduler(hub_summer, inf_m, j_m, 0.45, 0.35, 0.20)
        mc_rows.append({
            "Seed": sd,
            "Water_Cut": (1 - mz["Weighted_Water_ML"] / ms["Weighted_Water_ML"]) * 100,
            "Carbon_Cut": (1 - mz["Carbon_Tonnes"] / ms["Carbon_Tonnes"]) * 100,
            "Peak_Cut": (1 - mz["Evening_Peak_MW"] / ms["Evening_Peak_MW"]) * 100,
        })
    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(os.path.join(OUT_DIR, "montecarlo_stats.csv"), index=False)

    generate_pro_figures(summary_df, m_sq["Hub_Breakdown"], m_zo["Hub_Breakdown"], season_df, d_sq, d_zo, hub_summer)

    print("\n================ BENCHMARK SUMMARY (SUMMER 7-DAY) ================")
    cols = ["Strategy", "Carbon_Tonnes", "Weighted_Water_ML", "Evening_Peak_MW", "Total_Cost_Cr_INR", "Oracle_Optimality_Pct"]
    print(summary_df[cols].to_string(index=False))

    print("\n================ 5-SEED MONTE CARLO ROBUSTNESS (MEAN +/- STD) ================")
    for col in ["Water_Cut", "Carbon_Cut", "Peak_Cut"]:
        print(f"    - {col:12s}: {mc_df[col].mean():.2f}% +/- {mc_df[col].std():.2f}%")

    print(f"\n[ANTI-DUMPING GUARDRAIL] Max single-hub batch share: {m_zo['Max_Hub_Job_Share_Pct']}% (Cap <= 30.0%)")
    print(f"[SUCCESS] All outputs & publication figures saved in '{OUT_DIR}/'!")

if __name__ == "__main__":
    main()
