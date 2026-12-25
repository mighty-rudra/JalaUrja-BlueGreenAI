import os
import requests
import numpy as np
import pandas as pd
from src.config import HUBS, SEASONS, HORIZON_HOURS, get_grid_profile

CACHE_DIR = "data"

def fetch_or_load_weather(hub_name: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"weather_{hub_name}_{start}_{end}.csv")
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    params = {
        "parameters": "T2M,RH2M,ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    print(f"[Satellite Telemetry] Pulling NASA POWER ({start}..{end}) for {hub_name}...")
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    raw = r.json()["properties"]["parameter"]

    df = pd.DataFrame({
        "Temp_C": raw["T2M"],
        "RH_pct": raw["RH2M"],
        "Solar_Wm2": raw["ALLSKY_SFC_SW_DWN"],
    })
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df = df.replace(-999.0, np.nan).interpolate().bfill().ffill().iloc[:HORIZON_HOURS]
    df.to_csv(cache_path)
    return df

def build_hub_timeseries(season: str = "Summer", forecast_noise_seed: int = 99) -> dict:
    """
    Builds exact IST (+5.5h) synchronized telemetry + noisy 24h forecast signals
    (so the Zero-Oracle engine never uses perfect future weather).
    """
    start, end = SEASONS[season]
    rng = np.random.default_rng(forecast_noise_seed)
    hub_data = {}

    for hub, info in HUBS.items():
        df = fetch_or_load_weather(hub, info["lat"], info["lon"], start, end).copy()
        ist_decimal = (df.index.hour.values + 5.5) % 24.0
        df["IST_Hour"] = ist_decimal
        df["Temp_UHI_C"] = df["Temp_C"] + info["uhi_offset_c"]

        carbon, tariff, strain = get_grid_profile(hub, df["Solar_Wm2"].values, ist_decimal)
        df["Carbon_g_kWh"] = carbon
        df["Tariff_INR_kWh"] = tariff
        df["Grid_Strain"] = strain

        # Realistic imperfect forecast (+/- 8% error) for Zero-Oracle controller
        df["Solar_Fcst_Wm2"] = np.clip(df["Solar_Wm2"].values * rng.normal(1.0, 0.08, len(df)), 0.0, 1100.0)
        df["Temp_Fcst_C"] = df["Temp_UHI_C"].values + rng.normal(0.0, 1.2, len(df))
        fcst_c, fcst_t, fcst_s = get_grid_profile(hub, df["Solar_Fcst_Wm2"].values, ist_decimal)
        df["Carbon_Fcst"] = fcst_c
        df["Tariff_Fcst"] = fcst_t
        df["Strain_Fcst"] = fcst_s
        hub_data[hub] = df
    return hub_data

def generate_workloads(seed: int = 42, num_batch_jobs: int = 90) -> tuple:
    """
    Generates Realistic Hyperscale AI Fleet Mix (~45-50% Flexible Batch AI Training):
    1) Non-migratable Real-Time Inference (IST diurnal traffic)
    2) Migratable Batch AI Training / Fine-tuning jobs with dataset TB sizes
    """
    rng = np.random.default_rng(seed)
    hub_names = list(HUBS.keys())
    origin_probs = [HUBS[h]["origin_share"] for h in hub_names]

    inference_mw = {}
    for h in hub_names:
        scale = 0.55 + HUBS[h]["origin_share"] * 2.1
        t = np.arange(HORIZON_HOURS)
        ist_hr = (t + 5.5) % 24.0
        diurnal = 20.0 + 13.0 * np.sin((ist_hr - 9.0) * np.pi / 12.0)
        noise = rng.normal(0, 1.2, size=HORIZON_HOURS)
        inference_mw[h] = np.clip(diurnal * scale * 0.72 + noise, 10.0, 55.0)

    jobs = []
    for j in range(num_batch_jobs):
        origin = rng.choice(hub_names, p=origin_probs)
        arrival = int(rng.integers(0, HORIZON_HOURS - 28))
        slack = int(rng.integers(14, 28))
        deadline = min(HORIZON_HOURS - 1, arrival + slack)
        energy_mwh = float(rng.integers(120, 260))
        max_power_mw = 28.0
        dataset_tb = float(rng.integers(4, 38))
        jobs.append({
            "job_id": f"AI_Train_{j:03d}",
            "origin": origin,
            "arrival": arrival,
            "deadline": deadline,
            "energy_mwh": energy_mwh,
            "max_power_mw": max_power_mw,
            "dataset_tb": dataset_tb,
        })
    return inference_mw, pd.DataFrame(jobs)
