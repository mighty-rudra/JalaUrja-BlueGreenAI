import numpy as np
from src.data_engine import build_hub_timeseries, generate_workloads
from src.physics_twin import enrich_physics_twin
from src.scheduler import run_status_quo, run_zero_oracle_scheduler
from src.config import HUBS

def test_zero_oracle_and_anti_dumping():
    hub_data = enrich_physics_twin(build_hub_timeseries("Summer"))
    inf_mw, jobs_df = generate_workloads(seed=42, num_batch_jobs=40)

    m_sq, _ = run_status_quo(hub_data, inf_mw, jobs_df)
    m_zo, d_zo = run_zero_oracle_scheduler(hub_data, inf_mw, jobs_df)

    # 1. 100% SLA Completion
    assert m_zo["Total_IT_MWh"] >= m_sq["Total_IT_MWh"] - 1.0

    # 2. 88% Substation Safety Cap
    for h in HUBS:
        assert np.all(d_zo[h] <= HUBS[h]["capacity_mw"] * HUBS[h]["safe_cap_ratio"] + 1e-4)

    # 3. Aquifer-Proportional Anti-Dumping Cap (Max hub <= 28-30%)
    assert m_zo["Max_Hub_Job_Share_Pct"] <= 30.0

    # 4. Every Hub stays below Safe Aquifer Ceiling (38 ML)
    assert m_zo["Hub_Breakdown"]["Policy_Water_Risk"].max() <= 38.0

    # 5. Strictly Beats Status Quo on Water, Carbon, & Peak
    assert m_zo["Weighted_Water_ML"] < m_sq["Weighted_Water_ML"]
    assert m_zo["Carbon_Tonnes"] < m_sq["Carbon_Tonnes"]
    assert m_zo["Evening_Peak_MW"] < m_sq["Evening_Peak_MW"]
