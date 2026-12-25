import numpy as np
import pandas as pd
import pulp
from src.config import (
    HUBS, HORIZON_HOURS, MIGRATION_ENERGY_MWH_PER_TB,
    MIGRATION_COST_INR_PER_TB, CHECKPOINT_OVERHEAD_FRAC
)

def evaluate_schedule(dispatch_it_mw: dict, hub_data: dict, migration_mwh: float, migration_inr: float) -> dict:
    total_it_mwh, total_fac_mwh = 0.0, 0.0
    total_carbon_t, total_water_ml, total_potable_ml, total_weighted_water_ml = 0.0, 0.0, 0.0, 0.0
    total_tariff_inr = migration_inr
    eve_peaks, hub_breakdown = [], []

    for h, df in hub_data.items():
        it_mw = dispatch_it_mw[h]
        fac_mw = it_mw * df["PUE"].values
        water_ml_hr = (it_mw * 1000.0 * df["WUE_L_kWh"].values) / 1e6
        potable_ml_hr = water_ml_hr * HUBS[h]["freshwater_reliance"]
        carbon_t_hr = (fac_mw * 1000.0 * df["Carbon_g_kWh"].values) / 1e6
        tariff_hr = fac_mw * 1000.0 * df["Tariff_INR_kWh"].values
        pwf = df["Policy_Water_Factor"].values

        ist_hr = df["IST_Hour"].values
        eve_mask = (ist_hr >= 18.0) & (ist_hr <= 22.5)
        eve_peaks.append(fac_mw[eve_mask].mean())

        total_it_mwh += it_mw.sum()
        total_fac_mwh += fac_mw.sum()
        total_carbon_t += carbon_t_hr.sum()
        total_water_ml += water_ml_hr.sum()
        total_potable_ml += potable_ml_hr.sum()
        total_weighted_water_ml += (water_ml_hr * pwf).sum()
        total_tariff_inr += tariff_hr.sum()

        hub_breakdown.append({
            "Hub": h,
            "IT_MWh": round(it_mw.sum(), 1),
            "Facility_MWh": round(fac_mw.sum(), 1),
            "Carbon_Tonnes": round(carbon_t_hr.sum(), 1),
            "Water_ML": round(water_ml_hr.sum(), 2),
            "Potable_Water_ML": round(potable_ml_hr.sum(), 2),
            "Policy_Water_Risk": round((water_ml_hr * pwf).sum(), 2),
        })

    total_carbon_t += (migration_mwh * 1000.0 * 675.0) / 1e6
    return {
        "Total_IT_MWh": round(total_it_mwh, 1),
        "Total_Facility_MWh": round(total_fac_mwh, 1),
        "Avg_Fleet_PUE": round(total_fac_mwh / total_it_mwh, 3),
        "Carbon_Tonnes": round(total_carbon_t, 2),
        "Water_ML": round(total_water_ml, 2),
        "Potable_Water_ML": round(total_potable_ml, 2),
        "Weighted_Water_ML": round(total_weighted_water_ml, 2),
        "Evening_Peak_MW": round(float(np.sum(eve_peaks)), 2),
        "Total_Cost_Cr_INR": round(total_tariff_inr / 1e7, 3),
        "Migration_MWh": round(migration_mwh, 2),
        "Hub_Breakdown": pd.DataFrame(hub_breakdown),
    }

def run_status_quo(hub_data: dict, inference_mw: dict, jobs_df: pd.DataFrame) -> tuple:
    dispatch = {h: inference_mw[h].copy() for h in HUBS}
    for _, job in jobs_df.iterrows():
        h = job["origin"]
        rem = job["energy_mwh"]
        safe_cap = HUBS[h]["capacity_mw"] * HUBS[h]["safe_cap_ratio"]
        for t in range(int(job["arrival"]), int(job["deadline"]) + 1):
            if rem <= 1e-6:
                break
            avail = max(0.0, safe_cap - dispatch[h][t])
            alloc = min(rem, job["max_power_mw"], avail)
            dispatch[h][t] += alloc
            rem -= alloc
    metrics = evaluate_schedule(dispatch, hub_data, 0.0, 0.0)
    metrics["Jobs_Migrated"] = 0
    metrics["Total_Batch_Jobs"] = len(jobs_df)
    metrics["Checkpoint_Overhead_MWh"] = 0.0
    return metrics, dispatch

def run_zero_oracle_scheduler(
    hub_data: dict, inference_mw: dict, jobs_df: pd.DataFrame,
    w_carbon: float = 0.45, w_water: float = 0.35, w_grid: float = 0.20,
) -> tuple:
    """
    ZERO-ORACLE CAUSAL MPC SCHEDULER:
    - Zero future job knowledge
    - Causal Top-K Forecasted Solar-Cost Ranker over [t..deadline]
    - Aquifer-Proportional Job Caps + 88% Substation Safety + 3% Checkpoint Overhead
    """
    hub_names = list(HUBS.keys())
    safe_caps = {h: HUBS[h]["capacity_mw"] * HUBS[h]["safe_cap_ratio"] for h in hub_names}
    hub_max_jobs = {h: int(np.ceil(HUBS[h]["max_job_share"] * len(jobs_df))) for h in hub_names}
    hub_job_counts = {h: 0 for h in hub_names}

    dispatch = {h: inference_mw[h].copy() for h in hub_names}
    reserved_ledger = {h: inference_mw[h].copy() for h in hub_names}

    arrivals_by_hour = {t: [] for t in range(HORIZON_HOURS)}
    for _, row in jobs_df.iterrows():
        arrivals_by_hour[int(row["arrival"])].append(row.to_dict())

    active_queues = {h: [] for h in hub_names}
    mig_mwh, mig_inr, migrated_count, ckpt_overhead_mwh = 0.0, 0.0, 0, 0.0
    flow_records = {}

    # Precompute hourly forecasted step cost per hub (using noisy forecast, NOT future truth)
    fcst_cost = {}
    for h in hub_names:
        df = hub_data[h]
        c_f = df["Carbon_Fcst"].values * df["PUE_Fcst"].values / 750.0
        w_f = df["WUE_Fcst"].values * df["Policy_Water_Factor"].values / 3.2
        g_f = df["Tariff_Fcst"].values * df["Strain_Fcst"].values * df["PUE_Fcst"].values / 9.5
        fcst_cost[h] = w_carbon * c_f + w_water * w_f + w_grid * g_f

    for t in range(HORIZON_HOURS):
        for job in arrivals_by_hour[t]:
            d = int(job["deadline"])
            best_hub, best_score = job["origin"], float("inf")

            for h in hub_names:
                if hub_job_counts[h] >= hub_max_jobs[h]:
                    continue
                rem_slots = safe_caps[h] - reserved_ledger[h][t:d + 1]
                max_possible = np.minimum(rem_slots, job["max_power_mw"]).sum()
                if max_possible < job["energy_mwh"] * 1.12:
                    continue

                win_len = d - t + 1
                hrs_needed = int(np.ceil(job["energy_mwh"] / job["max_power_mw"]))
                step_cost = fcst_cost[h][t:d + 1]
                best_k_cost = np.sort(step_cost)[:min(hrs_needed, win_len)].mean()
                mig_pen = 0.0 if h == job["origin"] else (job["dataset_tb"] * 0.0030)
                bal_pen = 0.06 * (hub_job_counts[h] / max(1, hub_max_jobs[h]))
                total_score = best_k_cost + mig_pen + bal_pen

                if total_score < best_score:
                    best_score = total_score
                    best_hub = h

            hub_job_counts[best_hub] += 1
            if best_hub != job["origin"]:
                migrated_count += 1
                mig_mwh += job["dataset_tb"] * MIGRATION_ENERGY_MWH_PER_TB
                mig_inr += job["dataset_tb"] * MIGRATION_COST_INR_PER_TB
                key = (job["origin"], best_hub)
                flow_records[key] = flow_records.get(key, 0.0) + job["energy_mwh"]

            job["target_hub"] = best_hub
            job["rem_mwh"] = job["energy_mwh"]
            job["was_running"] = False
            active_queues[best_hub].append(job)
            avg_rate = (job["energy_mwh"] * 1.25) / max(1, (d - t + 1))
            reserved_ledger[best_hub][t:d + 1] += avg_rate

        # Causal Top-K Forecasted Solar-Cost Dispatch
        for h in hub_names:
            cap_left = max(0.0, safe_caps[h] - dispatch[h][t])
            active_queues[h].sort(key=lambda x: x["deadline"])

            still_active = []
            for job in active_queues[h]:
                if job["rem_mwh"] <= 1e-6:
                    continue
                d = int(job["deadline"])
                hrs_left = d - t + 1
                hrs_needed = int(np.ceil(job["rem_mwh"] / job["max_power_mw"]))
                min_needed_now = max(0.0, job["rem_mwh"] - (hrs_left - 1) * job["max_power_mw"])

                win_costs = fcst_cost[h][t:d + 1]
                if hrs_left <= 1 or len(win_costs) == 0:
                    alloc = min(cap_left, job["max_power_mw"], job["rem_mwh"])
                else:
                    k_idx = min(len(win_costs) - 1, max(0, hrs_needed - 1))
                    threshold = np.sort(win_costs)[k_idx]
                    if min_needed_now > 1e-6:
                        alloc = min(cap_left, job["max_power_mw"], min_needed_now if win_costs[0] > threshold else job["rem_mwh"])
                    elif win_costs[0] <= threshold + 1e-6:
                        alloc = min(cap_left, job["max_power_mw"], job["rem_mwh"])
                    else:
                        alloc = 0.0

                if alloc > 1e-4:
                    dispatch[h][t] += alloc
                    cap_left -= alloc
                    job["rem_mwh"] = max(0.0, job["rem_mwh"] - alloc)
                    job["was_running"] = True
                else:
                    if job["was_running"] and job["rem_mwh"] > 1e-4 and hrs_left > 1:
                        overhead = min(job["max_power_mw"], job["rem_mwh"]) * CHECKPOINT_OVERHEAD_FRAC
                        ckpt_overhead_mwh += overhead
                        job["rem_mwh"] += overhead
                    job["was_running"] = False

                if job["rem_mwh"] > 1e-6:
                    still_active.append(job)
            active_queues[h] = still_active

    metrics = evaluate_schedule(dispatch, hub_data, mig_mwh, mig_inr)
    metrics["Jobs_Migrated"] = migrated_count
    metrics["Total_Batch_Jobs"] = len(jobs_df)
    metrics["Checkpoint_Overhead_MWh"] = round(ckpt_overhead_mwh, 2)
    metrics["Max_Hub_Job_Share_Pct"] = round(max(hub_job_counts.values()) / len(jobs_df) * 100, 1)
    metrics["Flows"] = [{"Origin": k[0], "Target": k[1], "MWh": round(v, 1)} for k, v in flow_records.items()]
    return metrics, dispatch

def run_milp_oracle(
    hub_data: dict, inference_mw: dict, jobs_df: pd.DataFrame,
    ref_metrics: dict, w_carbon: float, w_water: float, w_grid: float, name: str
) -> tuple:
    hub_names = list(HUBS.keys())
    job_ids = jobs_df["job_id"].tolist()
    hub_max_jobs = {h: int(np.ceil(HUBS[h]["max_job_share"] * len(jobs_df))) for h in hub_names}

    prob = pulp.LpProblem(f"Oracle_{name}", pulp.LpMinimize)
    y = pulp.LpVariable.dicts("assign", (job_ids, hub_names), cat="Binary")
    p, job_meta = {}, {}

    for _, row in jobs_df.iterrows():
        j = row["job_id"]
        job_meta[j] = row
        for h in hub_names:
            for t in range(int(row["arrival"]), int(row["deadline"]) + 1):
                p[(j, h, t)] = pulp.LpVariable(f"p_{j}_{h}_{t}", lowBound=0, upBound=row["max_power_mw"])

    for j in job_ids:
        row = job_meta[j]
        a, d = int(row["arrival"]), int(row["deadline"])
        prob += pulp.lpSum(y[j][h] for h in hub_names) == 1
        prob += pulp.lpSum(p[(j, h, t)] for h in hub_names for t in range(a, d + 1)) == row["energy_mwh"]
        for h in hub_names:
            for t in range(a, d + 1):
                prob += p[(j, h, t)] <= row["max_power_mw"] * y[j][h]

    for h in hub_names:
        prob += pulp.lpSum(y[j][h] for j in job_ids) <= hub_max_jobs[h]
        safe_cap = HUBS[h]["capacity_mw"] * HUBS[h]["safe_cap_ratio"]
        for t in range(HORIZON_HOURS):
            active = [p[(j, h, t)] for j in job_ids if (j, h, t) in p]
            if active:
                prob += inference_mw[h][t] + pulp.lpSum(active) <= safe_cap

    ref_c = max(ref_metrics["Carbon_Tonnes"], 1.0)
    ref_w = max(ref_metrics["Weighted_Water_ML"], 1.0)
    ref_cost = max(ref_metrics["Total_Cost_Cr_INR"] * 1e7, 1.0)

    c_terms, w_terms, g_terms = [], [], []
    for h in hub_names:
        df = hub_data[h]
        for t in range(HORIZON_HOURS):
            active = [p[(j, h, t)] for j in job_ids if (j, h, t) in p]
            it_t = inference_mw[h][t] + (pulp.lpSum(active) if active else 0.0)
            c_terms.append(it_t * df["PUE"].iloc[t] * 1000.0 * df["Carbon_g_kWh"].iloc[t] / 1e6)
            w_terms.append(it_t * 1000.0 * df["WUE_L_kWh"].iloc[t] * df["Policy_Water_Factor"].iloc[t] / 1e6)
            g_terms.append(it_t * df["PUE"].iloc[t] * 1000.0 * df["Tariff_INR_kWh"].iloc[t] * df["Grid_Strain"].iloc[t])

    mig_e, mig_c = [], []
    for j in job_ids:
        row = job_meta[j]
        for h in hub_names:
            if h != row["origin"]:
                mig_e.append(row["dataset_tb"] * MIGRATION_ENERGY_MWH_PER_TB * y[j][h])
                mig_c.append(row["dataset_tb"] * MIGRATION_COST_INR_PER_TB * y[j][h])

    prob += (
        w_carbon * ((pulp.lpSum(c_terms) + pulp.lpSum(mig_e) * 0.675) / ref_c)
        + w_water * (pulp.lpSum(w_terms) / ref_w)
        + w_grid * ((pulp.lpSum(g_terms) + pulp.lpSum(mig_c)) / ref_cost)
    )
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=45))

    dispatch = {h: inference_mw[h].copy() for h in hub_names}
    mig_mwh, mig_inr, mig_cnt = 0.0, 0.0, 0
    for j in job_ids:
        row = job_meta[j]
        a, d = int(row["arrival"]), int(row["deadline"])
        for h in hub_names:
            if pulp.value(y[j][h]) > 0.5:
                if h != row["origin"]:
                    mig_cnt += 1
                    mig_mwh += row["dataset_tb"] * MIGRATION_ENERGY_MWH_PER_TB
                    mig_inr += row["dataset_tb"] * MIGRATION_COST_INR_PER_TB
                for t in range(a, d + 1):
                    dispatch[h][t] += pulp.value(p[(j, h, t)])

    metrics = evaluate_schedule(dispatch, hub_data, mig_mwh, mig_inr)
    metrics["Jobs_Migrated"] = mig_cnt
    metrics["Total_Batch_Jobs"] = len(job_ids)
    metrics["Checkpoint_Overhead_MWh"] = 0.0
    return metrics, dispatch

def score_live_job_routing(hub_data: dict, origin: str, energy_mwh: float, dataset_tb: float, w_c: float, w_w: float, w_g: float) -> pd.DataFrame:
    rows = []
    for h, df in hub_data.items():
        solar_mask = (df["IST_Hour"] >= 10.5) & (df["IST_Hour"] <= 15.5)
        avg_pue = df["PUE"].values[solar_mask].mean()
        avg_wue = df["WUE_L_kWh"].values[solar_mask].mean()
        avg_ci = df["Carbon_g_kWh"].values[solar_mask].mean()
        avg_tar = df["Tariff_INR_kWh"].values[solar_mask].mean()
        pwf = df["Policy_Water_Factor"].iloc[0]

        mig_kwh = 0.0 if h == origin else dataset_tb * MIGRATION_ENERGY_MWH_PER_TB * 1000.0
        mig_inr = 0.0 if h == origin else dataset_tb * MIGRATION_COST_INR_PER_TB

        carbon_t = (energy_mwh * avg_pue * 1000.0 * avg_ci + mig_kwh * 675.0) / 1e6
        water_litres = energy_mwh * 1000.0 * avg_wue
        water_risk = (water_litres / 1e6) * pwf
        cost_lakh = (energy_mwh * avg_pue * 1000.0 * avg_tar + mig_inr) / 1e5

        score = w_c * (carbon_t / 150.0) + w_w * (water_risk / 0.8) + w_g * (cost_lakh / 12.0)
        rows.append({
            "Target_Hub": h,
            "Midday_PUE": round(avg_pue, 3),
            "Carbon_Tonnes": round(carbon_t, 2),
            "Freshwater_Litres": int(water_litres),
            "Policy_Water_Risk": round(water_risk, 3),
            "Est_Cost_Lakh_INR": round(cost_lakh, 2),
            "Composite_Score": round(score, 4),
        })
    return pd.DataFrame(rows).sort_values("Composite_Score")
