# Factory Reallocation & Shipping Optimization Recommendation System

Portfolio-grade machine learning, geospatial simulation, and interactive dark-mode Streamlit Control Deck for **Nassau Candy Distributor** (`10,194` orders across `59` US states & Canadian provinces and `5` manufacturing facilities).

---

## Architecture & Project Structure

```text
UM-P2/
├── data/
│   └── Nassau Candy Distributor.csv   # Raw dataset (10,194 rows, 18 columns)
├── models/
│   ├── best_model.joblib              # Best regressor (Random Forest Regressor)
│   ├── scaler.joblib                  # StandardScaler for numeric features
│   ├── encoders.joblib                # LabelEncoders for categorical features
│   ├── kmeans_model.joblib            # K-Means (k=4) route clustering model
│   ├── feature_list.json              # Ordered feature schema
│   └── metrics.json                   # Model comparison & date-shift audit stats
├── outputs/
│   ├── factory_simulations.csv        # 770 5-factory simulation scenarios
│   ├── top_recommendations.csv        # 154 ranked optimal factory assignments
│   ├── route_clusters.csv             # 53 K-Means clustered routes
│   └── kpi_summary.json               # Executive KPI summary
├── train_pipeline.py                  # End-to-end preprocessing, ML, clustering & simulation
├── app.py                             # Premium dark-mode Streamlit Control Deck
├── analysis_notebook.ipynb            # Concise EDA & modeling walkthrough
├── Research_Paper.md                  # Technical methodology & findings
├── Executive_Summary.md               # Non-technical stakeholder brief
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## Key Results & Metrics

### 1. Shifted `Ship Date` Anomaly Fix
Raw `Ship Date - Order Date` clustered at three systematic offsets (**904**, **1,269**, and **1,635** days; mean **1,320.84 days**). Subtracting the nearest cluster anchor recovers true `Lead_Time_Days` (**0–11 days**, mean **3.961 days**, std **1.758 days**).

### 2. Regression Model Comparison (80/20 Split)
| Model | RMSE (Days) | MAE (Days) | $R^2$ |
| :--- | :---: | :---: | :---: |
| Linear Regression (Baseline) | 1.2196 | 1.0026 | 0.5140 |
| **Random Forest Regressor (Best)** | **0.9573** | **0.7677** | **0.7006** |
| Gradient Boosting Regressor | 0.9763 | 0.7887 | 0.6885 |

### 3. Optimization Impact (Balanced 50/50 Priority)
- **Active Combinations Evaluated**: `154` (`770` total 5-factory simulations)
- **Recommended Reallocations**: `112` (`72.73%` coverage)
- **Avg Lead Time Reduction**: `21.19%`
- **Avg Distance Saved**: `1,372.35 km`
- **Avg Freight-Adjusted Margin Impact**: `+12.71%`
- **Clustered Routes**: `53` (`25` flagged as congested/slow)

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Training & Simulation Pipeline
```bash
python train_pipeline.py
```

### 3. Launch the Dark-Mode Streamlit Control Deck
```bash
streamlit run app.py
```
