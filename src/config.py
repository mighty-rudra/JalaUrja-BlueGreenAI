import numpy as np

# India's Top 6 Hyperscale AI Hubs (NASA Coordinates + UHI + Aquifer-Proportional Caps)
HUBS = {
    "Mumbai": {
        "lat": 19.0760, "lon": 72.8777,
        "water_stress": 3.2,
        "freshwater_reliance": 0.65,
        "base_carbon": 710.0,
        "capacity_mw": 150.0,
        "safe_cap_ratio": 0.88,
        "max_job_share": 0.24,         # Aquifer-Proportional Cap (24%)
        "base_tariff_inr": 7.8,
        "origin_share": 0.30,
        "uhi_offset_c": 1.8,
    },
    "Hyderabad": {
        "lat": 17.3850, "lon": 78.4867,
        "water_stress": 4.3,
        "freshwater_reliance": 1.00,
        "base_carbon": 680.0,
        "capacity_mw": 150.0,
        "safe_cap_ratio": 0.88,
        "max_job_share": 0.16,         # Strict Deccan Aquifer Cap (16%)
        "base_tariff_inr": 7.2,
        "origin_share": 0.25,
        "uhi_offset_c": 1.6,
    },
    "Noida_NCR": {
        "lat": 28.5355, "lon": 77.3910,
        "water_stress": 4.7,
        "freshwater_reliance": 1.00,
        "base_carbon": 745.0,
        "capacity_mw": 150.0,
        "safe_cap_ratio": 0.88,
        "max_job_share": 0.16,         # Strict Yamuna/NCR Aquifer Cap (16%)
        "base_tariff_inr": 7.5,
        "origin_share": 0.25,
        "uhi_offset_c": 2.2,
    },
    "Chennai": {
        "lat": 13.0827, "lon": 80.2707,
        "water_stress": 4.1,
        "freshwater_reliance": 0.70,
        "base_carbon": 640.0,
        "capacity_mw": 150.0,
        "safe_cap_ratio": 0.88,
        "max_job_share": 0.22,         # Coastal Cap (22%)
        "base_tariff_inr": 7.4,
        "origin_share": 0.08,
        "uhi_offset_c": 1.5,
    },
    "Bengaluru": {
        "lat": 12.9716, "lon": 77.5946,
        "water_stress": 3.8,
        "freshwater_reliance": 0.95,
        "base_carbon": 580.0,
        "capacity_mw": 150.0,
        "safe_cap_ratio": 0.88,
        "max_job_share": 0.20,         # Protects Cauvery/Bengaluru Lakes (20%)
        "base_tariff_inr": 7.1,
        "origin_share": 0.07,
        "uhi_offset_c": 1.2,
    },
    "Visakhapatnam": {
        "lat": 17.6868, "lon": 83.2185,
        "water_stress": 2.4,
        "freshwater_reliance": 0.50,
        "base_carbon": 610.0,
        "capacity_mw": 150.0,
        "safe_cap_ratio": 0.88,
        "max_job_share": 0.28,         # Coastal Green Corridor Cap (28%)
        "base_tariff_inr": 6.5,
        "origin_share": 0.05,
        "uhi_offset_c": 1.0,
    },
}

SEASONS = {
    "Summer":  ("20260510", "20260516"),
    "Monsoon": ("20260810", "20260816"),
    "Winter":  ("20260110", "20260116"),
}

HORIZON_HOURS = 168
MIGRATION_ENERGY_MWH_PER_TB = 0.06
MIGRATION_COST_INR_PER_TB = 450.0
CHECKPOINT_OVERHEAD_FRAC = 0.03
LITRES_PER_PERSON_PER_DAY = 135.0
MAX_HUB_JOB_SHARE = 0.28

def get_grid_profile(hub_name: str, solar_wm2: np.ndarray, ist_decimal: np.ndarray) -> tuple:
    base_c = HUBS[hub_name]["base_carbon"]
    base_t = HUBS[hub_name]["base_tariff_inr"]
    solar_norm = np.clip(solar_wm2 / 850.0, 0.0, 1.0)
    evening_peak = np.where((ist_decimal >= 18.0) & (ist_decimal <= 22.5), 1.0, 0.0)

    carbon_g_kwh = base_c * (1.0 - 0.34 * solar_norm + 0.18 * evening_peak)
    tariff_inr = base_t * (1.0 - 0.24 * solar_norm + 0.30 * evening_peak)
    grid_strain = 1.0 - 0.35 * solar_norm + 0.70 * evening_peak
    return carbon_g_kwh, tariff_inr, grid_strain
