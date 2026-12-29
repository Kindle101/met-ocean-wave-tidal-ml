import os
import numpy as np
import pandas as pd
from wave_power_ml_model import generate_sw_uk_metocean_data, train_surrogate_model

RHO = 1025.0  # Seawater density (kg/m^3)
G = 9.81      # Gravitational acceleration (m/s^2)


def load_cco_buoy_csv(filepath: str) -> pd.DataFrame:
    """
    Parse real wave buoy time-series CSV exported from the UK Channel Coastal
    Observatory (CCO) portal (e.g., Looe Bay or Start Bay wave buoys).
    Expected standard CCO columns: Hs (m), Tp (s), Tz (s), WindSpeed (m/s).
    """
    raw = pd.read_csv(filepath, comment="#")
    raw.columns = [c.strip().lower() for c in raw.columns]

    # Map common CCO header variations
    hs_col = next(c for c in raw.columns if c.startswith("hs"))
    tp_col = next(c for c in raw.columns if c.startswith("tp"))
    wind_col = next((c for c in raw.columns if "wind" in c), None)

    df = pd.DataFrame()
    df["significant_wave_height_m"] = pd.to_numeric(raw[hs_col], errors="coerce")
    df["peak_period_s"] = pd.to_numeric(raw[tp_col], errors="coerce")
    df["wind_speed_ms"] = (
        pd.to_numeric(raw[wind_col], errors="coerce")
        if wind_col
        else 4.8 * (df["significant_wave_height_m"] ** 0.7)
    )

    # Filter CCO sentinel error values (e.g., 9999 or <= 0)
    df = df[
        (df["significant_wave_height_m"] > 0)
        & (df["significant_wave_height_m"] < 25)
        & (df["peak_period_s"] > 1)
        & (df["peak_period_s"] < 30)
    ].dropna()

    df["energy_period_s"] = 0.86 * df["peak_period_s"]
    coeff = (RHO * (G ** 2)) / (64.0 * np.pi) / 1000.0
    df["wave_power_kw_per_m"] = (
        coeff * (df["significant_wave_height_m"] ** 2) * df["energy_period_s"]
    )
    return df.reset_index(drop=True)


if __name__ == "__main__":
    csv_path = "data/looe_bay_buoy.csv"
    if os.path.exists(csv_path):
        print(f"Loading real Channel Coastal Observatory data from {csv_path}...")
        buoy_df = load_cco_buoy_csv(csv_path)
    else:
        print("No local CCO CSV found at data/looe_bay_buoy.csv — running SW UK synthetic benchmark...")
        buoy_df = generate_sw_uk_metocean_data()

    train_surrogate_model(buoy_df)
