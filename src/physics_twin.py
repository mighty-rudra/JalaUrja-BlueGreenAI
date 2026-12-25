import numpy as np
from src.config import HUBS

def calc_wet_bulb_stull(T_c: np.ndarray, RH_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) empirical Wet-Bulb Temperature (deg C)."""
    RH = np.clip(RH_pct, 5.0, 99.0)
    return (
        T_c * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
        + np.arctan(T_c + RH)
        - np.arctan(RH - 1.676331)
        + 0.00391838 * (RH ** 1.5) * np.arctan(0.023101 * RH)
        - 4.686035
    )

def calc_dlc_hybrid_pue_wue(Tw_c: np.ndarray) -> tuple:
    """
    Modern Hyperscale AI Cooling Physics:
    Hybrid Direct-to-Chip Liquid Cooling (DLC) + Adiabatic Evaporative Loop.
    """
    pue = 1.12 + 0.015 * np.maximum(0.0, Tw_c - 17.0) + 0.0010 * (np.maximum(0.0, Tw_c - 22.0) ** 2)
    wue = 0.65 + 0.13 * np.maximum(0.0, Tw_c - 15.0)
    return pue, wue

def enrich_physics_twin(hub_data: dict) -> dict:
    for hub, df in hub_data.items():
        tw_true = calc_wet_bulb_stull(df["Temp_UHI_C"].values, df["RH_pct"].values)
        pue_true, wue_true = calc_dlc_hybrid_pue_wue(tw_true)
        df["WetBulb_C"] = tw_true
        df["PUE"] = pue_true
        df["WUE_L_kWh"] = wue_true

        tw_fcst = calc_wet_bulb_stull(df["Temp_Fcst_C"].values, df["RH_pct"].values)
        pue_fcst, wue_fcst = calc_dlc_hybrid_pue_wue(tw_fcst)
        df["PUE_Fcst"] = pue_fcst
        df["WUE_Fcst"] = wue_fcst
        df["Policy_Water_Factor"] = HUBS[hub]["water_stress"] * HUBS[hub]["freshwater_reliance"]
    return hub_data
