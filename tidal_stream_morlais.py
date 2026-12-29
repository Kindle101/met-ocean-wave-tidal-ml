import numpy as np
import pandas as pd

RHO = 1025.0  # Seawater density (kg/m^3)


def simulate_morlais_tidal_array(
    rotor_diameter: float = 20.0,
    cp: float = 0.42,
    cut_in: float = 1.0,
    rated_speed: float = 2.7,
    wake_decay_k: float = 0.075,
    downstream_spacings_d: float = 10.0,
) -> pd.DataFrame:
    """
    Model spring-neap tidal current power extraction and Jensen wake velocity
    deficit for a horizontal-axis tidal stream turbine (Morlais site benchmark).
    """
    swept_area = np.pi * ((rotor_diameter / 2.0) ** 2)
    rated_power_mw = (0.5 * RHO * swept_area * cp * (rated_speed ** 3)) / 1e6

    # 14-day spring-neap tidal cycle (hourly steps)
    hours = np.arange(0, 14 * 24)
    # Semidiurnal M2 (~12.42h) + Spring-Neap envelope (~354h)
    envelope = 2.15 + 0.85 * np.cos(2.0 * np.pi * hours / 354.0)
    current_speed = np.abs(envelope * np.cos(2.0 * np.pi * hours / 12.42))

    # Turbine power curve with cut-in and rated pitch control
    raw_power_mw = (0.5 * RHO * swept_area * cp * (current_speed ** 3)) / 1e6
    lead_power_mw = np.where(
        current_speed < cut_in,
        0.0,
        np.minimum(raw_power_mw, rated_power_mw),
    )

    # Jensen wake model velocity deficit at downstream spacing x = N * D
    ct = 0.82  # Thrust coefficient
    x_dist = downstream_spacings_d * rotor_diameter
    deficit = (1.0 - np.sqrt(1.0 - ct)) / ((1.0 + (2.0 * wake_decay_k * x_dist / rotor_diameter)) ** 2)
    wake_speed = current_speed * (1.0 - deficit)

    raw_wake_power_mw = (0.5 * RHO * swept_area * cp * (wake_speed ** 3)) / 1e6
    wake_power_mw = np.where(
        wake_speed < cut_in,
        0.0,
        np.minimum(raw_wake_power_mw, rated_power_mw),
    )

    return pd.DataFrame({
        "hour": hours,
        "freestream_speed_ms": np.round(current_speed, 3),
        "lead_turbine_mw": np.round(lead_power_mw, 3),
        "wake_speed_ms": np.round(wake_speed, 3),
        "downstream_turbine_mw": np.round(wake_power_mw, 3),
    })


if __name__ == "__main__":
    df = simulate_morlais_tidal_array()
    print("=== Morlais Tidal Stream Array & Wake Benchmark (14-Day Spring-Neap) ===")
    print(f"Peak Spring Current Speed:      {df['freestream_speed_ms'].max():.2f} m/s")
    print(f"Rated Turbine Capacity:         {df['lead_turbine_mw'].max():.2f} MW")
    print(f"Mean Lead Turbine Output:       {df['lead_turbine_mw'].mean():.2f} MW")
    print(f"Mean Downstream Output (10D):   {df['downstream_turbine_mw'].mean():.2f} MW")
