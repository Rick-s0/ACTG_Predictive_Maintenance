# Self-Healing Machines: Predictive Maintenance for a Connected Fleet

An end-to-end predictive maintenance and anomaly detection project built on the **NASA C-MAPSS Turbofan Engine Degradation** benchmark, developed for **Tata Elxsi TELIPORT Season 4 (Case Study 1)**.

The project focuses on ingesting multi-sensor engine telemetry, handling multi-regime operating conditions and multiple fault modes, predicting **Remaining Useful Life (RUL)**, and flagging early degradation via an unsupervised Health Index to enable automated maintenance triage.

---

## Problem Statement

Connected industrial fleets (trucks, buses, turbines, compressors) continuously stream operational and sensor data. Traditional reactive or fixed-interval servicing causes unplanned downtime and unnecessary maintenance costs.

The goal is a lightweight, closed-loop predictive maintenance pipeline:

```text
Sensor Telemetry (21 Sensors + 3 Op Settings)
        │
        ▼
Data Engineering (Regime Clustering, Variance Filtering, Scaling, Rolling Features)
        │
        ├──► Anomaly Detection (Isolation Forest Health Index)
        │
        ├──► RUL Prediction (Random Forest / Stacked LSTM / CNN-LSTM Hybrid)
        │
        ▼
Rule-Based Triage Agent (Non-LLM) ──► Automated Maintenance Work Order
```

---

## Dataset

This project uses the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)** run-to-failure dataset (`data.nasa.gov/dataset/cmapss-jet-engine-simulated-data`), which includes 3 operational settings (altitude, Mach number, throttle) and 21 sensor channels per cycle.

| Subset | Operating Regimes | Fault Modes | Train Engines | Test Engines | Notebook |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FD001** | 1 (Sea Level) | 1 (HPC Degradation) | 100 | 100 | `Set1_code.ipynb` |
| **FD002** | 6 (Multi-Regime) | 1 (HPC Degradation) | 260 | 259 | `Set2_Code.ipynb` |
| **FD003** | 1 (Sea Level) | 2 (HPC + Fan Degradation) | 100 | 100 | `tata-3.ipynb` |

---

## Methodology & Key Engineering Highlights

### 1. Single-Regime Analysis & Sequence Modeling (`Set1_code.ipynb` — FD001)
* Loaded and parsed `train_FD001.txt` (20,631 rows) and `test_FD001.txt` (13,096 rows).
* Computed cycle-level ground-truth RUL targets (`max_cycles - time_cycles`) and visualized all 21 sensor trajectories to identify monotonic degradation trends versus constant/noisy channels.
* Set up a **TensorFlow/Keras LSTM** sequence-modeling pipeline with `MinMaxScaler` normalization and `EarlyStopping`.

### 2. Multi-Regime Preprocessing & Anomaly Detection (`Set2_Code.ipynb` — FD002)
In FD002, changing flight conditions cause massive jumps in raw sensor readings that mask true physical wear. To isolate degradation:
* **Operating Regime Clustering:** Applied **K-Means (`n_clusters=6`)** on the three operational settings (`op_setting_1`, `op_setting_2`, `op_setting_3`) to segment all 53,759 training cycles into 6 distinct flight regimes.
* **Within-Regime Variance Filtering:** Calculated sensor standard deviations inside a single regime (Regime 0) to prove which channels carry no degradation signal. Dropped 7 flatline sensors (`s_1`, `s_5`, `s_6`, `s_10`, `s_16`, `s_18`, `s_19`), retaining 14 informative sensors.
* **Regime-Specific Normalization:** Applied `MinMaxScaler` independently within each regime so sensor readings reflect health state rather than flight altitude or throttle.
* **Piecewise Linear RUL Clipping & Rolling Features:** Clipped target RUL values at **130 cycles** and generated per-engine rolling-window features (`window_size = 5`: mean, standard deviation, slope), expanding the dataset to 70 total columns.
* **Baseline & Health Index:** Trained a `RandomForestRegressor` (`n_estimators=100`, `max_depth=10`) for RUL prediction and an `IsolationForest` (`n_estimators=100`, `contamination=0.01`) on healthy early-life readings (`time_cycles <= 30`) to flag permanent degradation ahead of failure.

### 3. Multi-Fault Sequence Modeling (`tata-3.ipynb` — FD003)
* **Leakage-Free Preprocessing:** Loaded `train_FD003.txt` (24,720 rows, 100 engines), dropped the 7 flatline sensors, clipped RUL at 130 cycles, engineered rolling-window features (`window_size = 5`: mean, std, slope → 56 features), and fit `MinMaxScaler` strictly on the training set before transforming test data.
* **30-Cycle Sequence Generation:** Structured engine trajectories into 30-cycle sliding windows (`X_train: (21820, 30, 56)`, `X_test: (100, 30, 56)`).
* **Deep Learning Architectures:** Trained and compared two models using MSE loss, Adam optimizer, `validation_split=0.2`, and `EarlyStopping(patience=10, restore_best_weights=True)`:
  * **Stacked LSTM:** `LSTM(50, return_sequences=True)` → `Dropout(0.2)` → `LSTM(50)` → `Dropout(0.2)` → `Dense(1)`
  * **CNN-LSTM Hybrid:** `Conv1D(64, kernel_size=3, activation='relu')` → `MaxPooling1D(2)` → `LSTM(50)` → `Dropout(0.2)` → `Dense(1)`

### 4. Evaluation Metrics
Models are evaluated using **RMSE** and the official **NASA Asymmetric Scoring Function**, which penalizes late predictions (overestimating RUL) more heavily than early predictions:
* Early prediction ($d < 0$): $e^{-d/13} - 1$
* Late prediction ($d \ge 0$): $e^{d/10} - 1$

---

## Results

| Subset | Model | RMSE (Cycles) | NASA Asymmetric Score | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **FD001** | LSTM (`Set1_code.ipynb`) | *TBD* | *TBD* | Single regime, 1 fault mode |
| **FD002** | Random Forest Baseline (`Set2_Code.ipynb`) | **27.86** | **4096.17** | 6 regimes, 1 fault mode |
| **FD003** | Stacked LSTM (`tata-3.ipynb`) | **14.51** | *TBD* | ~25 ms/step (47 epochs) |
| **FD003** | CNN-LSTM Hybrid (`tata-3.ipynb`) | **14.63** | **373.68** | ~10 ms/step (~2.5× faster) |

* **Anomaly Detection (FD002 Engine 1):** The Isolation Forest Health Index cleanly separates early healthy operation from late-stage degradation, crossing below the `0` anomaly threshold well ahead of engine failure to provide an early warning window.
* **CNN-LSTM vs. Stacked LSTM (FD003):** The CNN-LSTM hybrid achieved nearly identical RMSE to the Stacked LSTM while converging earlier and training ~2.5× faster per epoch.

---

## Repository Structure

```text
├── Case Study 1_ACTG_Predictive_Maintenance.pdf   # Competition brief & evaluation rubric
├── Set1_code.ipynb                                # FD001 EDA & LSTM RUL modeling
├── Set2_Code.ipynb                                # FD002 regime clustering, RF baseline & Isolation Forest
├── tata-3.ipynb                                   # FD003 Stacked LSTM & CNN-LSTM Hybrid modeling
└── README.md
```

---

## Getting Started

### Prerequisites
* Python 3.10+
* Core libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`

### Installation & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyter
   ```
3. Download the NASA C-MAPSS dataset from Kaggle or NASA Open Data and update `DATA_DIR` in the notebooks to point to your local `CMAPSSData` folder.
4. Launch Jupyter Notebook and run `Set1_code.ipynb`, `Set2_Code.ipynb`, or `tata-3.ipynb`.

---

## Roadmap

* [ ] Add final FD001 LSTM benchmark metrics and FD003 Stacked LSTM NASA Score.
* [ ] Implement a lightweight, rule-based **Triage Agent** (Python) to classify severity and auto-generate maintenance work orders from RUL + Health Index thresholds.
* [ ] Integrate **MLflow** for experiment tracking and model versioning.
* [ ] Build a **Streamlit** monitoring dashboard with a simulated retraining trigger.
* [ ] Extend multi-regime, multi-fault modeling to **FD004**.
