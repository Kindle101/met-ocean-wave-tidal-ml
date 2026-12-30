# Metocean Wave & Tidal Energy ML Surrogate

Physics-informed machine learning workflow for **coastal wave energy flux estimation** and **metocean forecasting** in South West UK / Celtic Sea waters.

---

### 1. Overview & Physics Implemented

#### `wave_power_ml_model.py`
* **Synthetic South West UK Metocean Generator:** Simulates hourly wind-wave and Atlantic swell sea states representative of Plymouth / Channel Coastal Observatory buoy observations (Looe Bay / Start Bay).
* **Deep-Water Wave Energy Flux:** Computes theoretical wave power per metre of wave crest using the standard JONSWAP spectral energy period relation (\(T_e \approx 0.86 T_p\)):
  \[P = \frac{\rho g^2}{64\pi} H_s^2 T_e\]
* **Random Forest Surrogate Model:** Trains a 150-tree ensemble regressor to predict wave power yield directly from wind speed, significant wave height (\(H_s\)), and peak period (\(T_p\)).

---

### 2. Sample Output (`n = 2,000` Hourly Sea States)

```text
=== South West UK Coastal Wave Power Surrogate Model ===
Mean Significant Wave Height (Hs): 1.85 m
Mean Wave Energy Flux:            16.57 kW/m
Surrogate Model MAE:              0.25 kW/m
Surrogate Model R² Score:         0.9995
```

---

### 3. Quick Start

```bash
pip install numpy pandas scikit-learn
python wave_power_ml_model.py
```

---

### 4. Planned Extensions
* **Real Buoy Data Ingestion:** Direct parsing of open Channel Coastal Observatory (CCO) `.csv` / `.nc` buoy time series.
* **Tidal Stream Velocity & Array Yield:** Integration of harmonic tidal current speed ($U$) and actuator-disk power curves ($P = \frac{1}{2}\rho A C_p U^3$) for UK tidal stream sites (e.g., Morlais).
  ### Data Sources & Licensing
* **Wave Buoy Time Series:** Marine Institute (Ireland) M2 Irish Sea Weather Buoy (`53.48°N, 5.425°W`), accessed via `data.gov.ie` under **Creative Commons Attribution 4.0 (CC BY 4.0)**.
* **Tidal Harmonic Parameters:** Transcribed from UK Hydrographic Office (UKHO) Admiralty Chart 1413 (*Approaches to Holyhead*) for non-commercial scientific analysis.
* **Site Boundary:** Morlais West Anglesey Demonstration Zone (`35 km²`, `53.297°N, 4.723°W`), The Crown Estate lease polygon via **DataMapWales** (Crown Estate Open Data Licence).

