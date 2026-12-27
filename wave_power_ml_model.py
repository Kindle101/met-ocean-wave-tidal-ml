import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Physical constants for seawater (North Atlantic / South West UK)
RHO = 1025.0  # Seawater density (kg/m^3)
G = 9.81      # Gravitational acceleration (m/s^2)


def generate_sw_uk_metocean_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Simulate hourly metocean wave buoy observations representative of
    South West UK / Plymouth coastal waters (e.g., Looe Bay / Start Bay).
    """
    rng = np.random.default_rng(seed)

    # Wind speed (m/s) following a Rayleigh/Weibull-like coastal distribution
    wind_speed = rng.weibull(2.0, n_samples) * 9.5

    # Significant wave height Hs (m) correlated with local wind + Atlantic swell
    swell_component = rng.gamma(shape=2.2, scale=0.45, size=n_samples)
    hs = np.clip(0.035 * (wind_speed ** 1.45) + swell_component, 0.25, 8.5)

    # Peak wave period Tp (s) and Energy period Te (s)
    tp = np.clip(4.2 + 2.6 * np.sqrt(hs) + rng.normal(0, 0.8, n_samples), 3.5, 18.0)
    te = 0.86 * tp  # Standard JONSWAP spectral relationship (Te ≈ 0.86 * Tp)

    # Theoretical deep-water wave energy flux per metre of wave crest (kW/m)
    # P = (rho * g^2 / (64 * pi)) * Hs^2 * Te / 1000
    coeff = (RHO * (G ** 2)) / (64.0 * np.pi) / 1000.0
    wave_power_kw_m = coeff * (hs ** 2) * te

    return pd.DataFrame({
        "wind_speed_ms": np.round(wind_speed, 2),
        "significant_wave_height_m": np.round(hs, 3),
        "peak_period_s": np.round(tp, 2),
        "energy_period_s": np.round(te, 2),
        "wave_power_kw_per_m": np.round(wave_power_kw_m, 2),
    })


def train_surrogate_model(df: pd.DataFrame) -> None:
    """Train and evaluate an ML surrogate model for wave power estimation."""
    features = ["wind_speed_ms", "significant_wave_height_m", "peak_period_s"]
    target = "wave_power_kw_per_m"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("=== South West UK Coastal Wave Power Surrogate Model ===")
    print(f"Mean Significant Wave Height (Hs): {df['significant_wave_height_m'].mean():.2f} m")
    print(f"Mean Wave Energy Flux:            {df['wave_power_kw_per_m'].mean():.2f} kW/m")
    print(f"Surrogate Model MAE:              {mae:.2f} kW/m")
    print(f"Surrogate Model R² Score:         {r2:.4f}")


if __name__ == "__main__":
    metocean_df = generate_sw_uk_metocean_data()
    train_surrogate_model(metocean_df)
