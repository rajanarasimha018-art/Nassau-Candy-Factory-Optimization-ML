"""
Nassau Candy Distributor — Factory Reallocation & Shipping Optimization Pipeline
End-to-end preprocessing, shifted Ship Date correction, Haversine distance engineering,
ML lead-time modeling (LR vs RF vs GBR), K-Means route clustering, and 5-factory simulation.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Nassau Candy Distributor.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 42

FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.119140, -96.181150),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.117500, -89.971107),
}

PRODUCT_FACTORY_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Kazookles": "The Other Factory",
}

# Static centroid coordinates for all 59 US states & Canadian provinces
STATE_PROVINCE_COORDS = {
    "Alabama": (32.806671, -86.791130),
    "Alberta": (53.933271, -116.576504),
    "Arizona": (33.729759, -111.431221),
    "Arkansas": (34.969704, -92.373123),
    "British Columbia": (53.726668, -127.647621),
    "California": (36.116203, -119.681564),
    "Colorado": (39.059811, -105.311104),
    "Connecticut": (41.597782, -72.755371),
    "Delaware": (39.318523, -75.507141),
    "District of Columbia": (38.897438, -77.026817),
    "Florida": (27.766279, -81.686783),
    "Georgia": (33.040619, -83.643074),
    "Idaho": (44.240459, -114.478828),
    "Illinois": (40.349457, -88.986137),
    "Indiana": (39.849426, -86.258278),
    "Iowa": (42.011539, -93.210526),
    "Kansas": (38.526600, -96.726486),
    "Kentucky": (37.668140, -84.670067),
    "Louisiana": (31.169546, -91.867805),
    "Maine": (44.693947, -69.381927),
    "Manitoba": (53.760861, -98.813876),
    "Maryland": (39.063946, -76.802101),
    "Massachusetts": (42.230171, -71.530106),
    "Michigan": (43.326618, -84.536095),
    "Minnesota": (45.694454, -93.900192),
    "Mississippi": (32.741646, -89.678696),
    "Missouri": (38.456085, -92.288368),
    "Montana": (46.921925, -110.454353),
    "Nebraska": (41.125370, -98.268082),
    "Nevada": (38.313515, -117.055374),
    "New Brunswick": (46.565316, -66.461916),
    "New Hampshire": (43.452492, -71.563896),
    "New Jersey": (40.298904, -74.521011),
    "New Mexico": (34.840515, -106.248482),
    "New York": (42.165726, -74.948051),
    "Newfoundland and Labrador": (53.135509, -57.660436),
    "North Carolina": (35.630066, -79.806419),
    "North Dakota": (47.528912, -99.784012),
    "Nova Scotia": (44.681987, -63.744311),
    "Ohio": (40.388783, -82.764915),
    "Oklahoma": (35.565342, -96.928917),
    "Ontario": (51.253775, -85.323214),
    "Oregon": (44.572021, -122.070938),
    "Pennsylvania": (40.590752, -77.209755),
    "Prince Edward Island": (46.510712, -63.416813),
    "Quebec": (52.939916, -73.549136),
    "Rhode Island": (41.680893, -71.511780),
    "Saskatchewan": (52.939916, -106.450864),
    "South Carolina": (33.856892, -80.945007),
    "South Dakota": (44.299782, -99.438828),
    "Tennessee": (35.747845, -86.692345),
    "Texas": (31.054487, -97.563461),
    "Utah": (40.150032, -111.862434),
    "Vermont": (44.045876, -72.710686),
    "Virginia": (37.769337, -78.169968),
    "Washington": (47.400902, -121.490494),
    "West Virginia": (38.491226, -80.954453),
    "Wisconsin": (44.268543, -89.616508),
    "Wyoming": (42.755966, -107.302490),
}

# Freight & transit sensitivity parameters for realistic alternate-factory simulation
FREIGHT_RATE_PER_1000KM_PER_UNIT = 0.28  # USD per 1,000 km per unit shipped
TRANSIT_SPEED_KM_PER_DAY = {
    "Same Day": 1800.0,
    "First Class": 950.0,
    "Second Class": 750.0,
    "Standard Class": 550.0,
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in kilometers."""
    r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


def load_and_clean_data():
    """Load dataset, fix shifted Ship Date anomaly, map factories, and engineer features."""
    df = pd.read_csv(DATA_PATH)
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)

    raw_diff = (df["Ship Date"] - df["Order Date"]).dt.days
    raw_stats = {
        "count": int(len(raw_diff)),
        "mean": round(float(raw_diff.mean()), 2),
        "std": round(float(raw_diff.std()), 2),
        "min": int(raw_diff.min()),
        "median": int(raw_diff.median()),
        "max": int(raw_diff.max()),
        "cluster_904_count": int((raw_diff <= 950).sum()),
        "cluster_1269_count": int(((raw_diff > 950) & (raw_diff <= 1350)).sum()),
        "cluster_1635_count": int((raw_diff > 1350).sum()),
    }

    offset = np.where(raw_diff <= 950, 904, np.where(raw_diff <= 1350, 1269, 1635))
    df["Raw_Lead_Time_Days"] = raw_diff
    df["Date_Shift_Offset"] = offset
    df["Lead_Time_Days"] = np.clip(raw_diff - offset, 0, None).astype(int)

    corrected_stats = {
        "mean": round(float(df["Lead_Time_Days"].mean()), 3),
        "std": round(float(df["Lead_Time_Days"].std()), 3),
        "min": int(df["Lead_Time_Days"].min()),
        "median": float(df["Lead_Time_Days"].median()),
        "max": int(df["Lead_Time_Days"].max()),
    }

    print("[Date-Shift Fix] Raw Lead Time stats:", raw_stats)
    print("[Date-Shift Fix] Corrected Lead Time stats:", corrected_stats)

    # Map factories & coordinates
    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY_MAP)
    if df["Factory"].isnull().any():
        missing = df.loc[df["Factory"].isnull(), "Product Name"].unique().tolist()
        raise ValueError(f"Unmapped products found: {missing}")

    df["Factory_Lat"] = df["Factory"].map(lambda f: FACTORY_COORDS[f][0])
    df["Factory_Lon"] = df["Factory"].map(lambda f: FACTORY_COORDS[f][1])

    # Map destination state/province coordinates
    unmapped_states = set(df["State/Province"].unique()) - set(STATE_PROVINCE_COORDS.keys())
    if unmapped_states:
        raise ValueError(f"Unmapped State/Province values: {sorted(unmapped_states)}")

    df["Dest_Lat"] = df["State/Province"].map(lambda s: STATE_PROVINCE_COORDS[s][0])
    df["Dest_Lon"] = df["State/Province"].map(lambda s: STATE_PROVINCE_COORDS[s][1])

    # Haversine distance
    df["Distance_KM"] = haversine_km(
        df["Factory_Lat"].values,
        df["Factory_Lon"].values,
        df["Dest_Lat"].values,
        df["Dest_Lon"].values,
    )

    # Financial & temporal features
    df["Profit_Margin"] = np.where(df["Sales"] > 0, df["Gross Profit"] / df["Sales"], 0.0)
    df["Unit_Cost"] = np.where(df["Units"] > 0, df["Cost"] / df["Units"], 0.0)
    df["Order_Month"] = df["Order Date"].dt.month
    df["Order_Quarter"] = df["Order Date"].dt.quarter
    df["Order_DayOfWeek"] = df["Order Date"].dt.dayofweek

    # Handle extreme numeric outliers via 1st-99th percentile Winsorization for modeling columns
    for col in ["Sales", "Gross Profit", "Cost", "Unit_Cost", "Profit_Margin", "Distance_KM"]:
        low_q, high_q = df[col].quantile([0.01, 0.99])
        df[f"{col}_Clean"] = df[col].clip(low_q, high_q)

    return df, raw_stats, corrected_stats


def train_and_evaluate_models(df):
    """Encode categoricals, scale numerics, train LR/RF/GBR, and save best artifacts."""
    cat_cols = ["Product Name", "Factory", "Region", "Ship Mode"]
    num_cols = [
        "Distance_KM_Clean",
        "Sales_Clean",
        "Units",
        "Profit_Margin_Clean",
        "Unit_Cost_Clean",
        "Factory_Lat",
        "Factory_Lon",
        "Dest_Lat",
        "Dest_Lon",
        "Order_Month",
        "Order_Quarter",
        "Order_DayOfWeek",
    ]

    encoders = {}
    df_model = df.copy()
    for col in cat_cols:
        le = LabelEncoder()
        df_model[f"{col}_Enc"] = le.fit_transform(df_model[col].astype(str))
        encoders[col] = le

    enc_cols = [f"{c}_Enc" for c in cat_cols]
    feature_cols = enc_cols + num_cols

    X = df_model[feature_cols].copy()
    y = df_model["Lead_Time_Days"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE
        ),
    }

    results = {}
    best_name = None
    best_rmse = float("inf")
    best_model = None

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        results[name] = {
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R2": round(r2, 4),
        }
        print(f"[Model] {name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(encoders, MODELS_DIR / "encoders.joblib")

    feature_meta = {
        "categorical_columns": cat_cols,
        "encoded_columns": enc_cols,
        "numeric_columns": num_cols,
        "all_features": feature_cols,
    }
    with open(MODELS_DIR / "feature_list.json", "w", encoding="utf-8") as f:
        json.dump(feature_meta, f, indent=2)

    return best_name, best_model, scaler, encoders, feature_meta, results


def run_route_clustering(df):
    """Cluster route-level aggregates using K-Means (k=4) to flag slow/congested routes."""
    route_df = (
        df.groupby(["Factory", "Region", "Product Name", "Division"], as_index=False)
        .agg(
            Avg_Lead_Time=("Lead_Time_Days", "mean"),
            Avg_Distance_KM=("Distance_KM", "mean"),
            Avg_Profit_Margin=("Profit_Margin", "mean"),
            Total_Sales=("Sales", "sum"),
            Total_Profit=("Gross Profit", "sum"),
            Order_Volume=("Order ID", "count"),
        )
    )

    cluster_features = ["Avg_Lead_Time", "Avg_Distance_KM", "Avg_Profit_Margin", "Order_Volume"]
    km_scaler = StandardScaler()
    X_km = km_scaler.fit_transform(route_df[cluster_features])

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    route_df["Cluster_ID"] = kmeans.fit_predict(X_km)

    # Rank clusters by Avg_Lead_Time & Avg_Distance_KM to assign interpretable labels
    cluster_summary = (
        route_df.groupby("Cluster_ID")[["Avg_Lead_Time", "Avg_Distance_KM", "Order_Volume"]]
        .mean()
        .sort_values("Avg_Lead_Time", ascending=False)
    )
    label_names = [
        "Slow / Long-Haul Bottleneck",
        "Moderate-Lag Regional Route",
        "High-Volume Core Corridor",
        "Fast / Short-Haul Express",
    ]
    cluster_label_map = {
        cid: label_names[idx] for idx, cid in enumerate(cluster_summary.index.tolist())
    }
    route_df["Cluster_Label"] = route_df["Cluster_ID"].map(cluster_label_map)
    route_df["Congestion_Flag"] = route_df["Cluster_Label"].isin(
        ["Slow / Long-Haul Bottleneck", "Moderate-Lag Regional Route"]
    )

    joblib.dump(kmeans, MODELS_DIR / "kmeans_model.joblib")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    route_df.to_csv(OUTPUTS_DIR / "route_clusters.csv", index=False)
    print(f"[Clustering] Saved {len(route_df)} clustered routes to outputs/route_clusters.csv")
    return route_df


def simulate_factory_reallocations(df, best_model, scaler, encoders, feature_meta):
    """Simulate reassigning every (Product Name, Region, Ship Mode) combo across all 5 factories."""
    combos = (
        df.groupby(["Product Name", "Region", "Ship Mode", "Division", "Factory"], as_index=False)
        .agg(
            Order_Volume=("Order ID", "count"),
            Current_Lead_Time_Days=("Lead_Time_Days", "mean"),
            Current_Distance_KM=("Distance_KM", "mean"),
            Avg_Sales=("Sales", "mean"),
            Avg_Units=("Units", "mean"),
            Avg_Gross_Profit=("Gross Profit", "mean"),
            Avg_Cost=("Cost", "mean"),
            Current_Profit_Margin=("Profit_Margin", "mean"),
            Avg_Unit_Cost=("Unit_Cost", "mean"),
            Dest_Lat=("Dest_Lat", "mean"),
            Dest_Lon=("Dest_Lon", "mean"),
            Order_Month=("Order_Month", "median"),
            Order_Quarter=("Order_Quarter", "median"),
            Order_DayOfWeek=("Order_DayOfWeek", "median"),
        )
    )

    num_cols = feature_meta["numeric_columns"]
    feature_cols = feature_meta["all_features"]

    sim_rows = []
    for _, row in combos.iterrows():
        cur_factory = row["Factory"]
        cur_dist = float(row["Current_Distance_KM"])
        cur_lt = float(row["Current_Lead_Time_Days"])
        cur_margin = float(row["Current_Profit_Margin"])
        avg_sales = float(row["Avg_Sales"])
        avg_units = float(row["Avg_Units"])
        avg_profit = float(row["Avg_Gross_Profit"])
        ship_mode = row["Ship Mode"]
        transit_speed = TRANSIT_SPEED_KM_PER_DAY.get(ship_mode, 600.0)

        for sim_factory, (f_lat, f_lon) in FACTORY_COORDS.items():
            sim_dist = float(haversine_km(f_lat, f_lon, row["Dest_Lat"], row["Dest_Lon"]))
            dist_delta = sim_dist - cur_dist

            # Build single-row feature vector for ML model prediction
            feat_dict = {
                "Product Name_Enc": encoders["Product Name"].transform([row["Product Name"]])[0],
                "Factory_Enc": encoders["Factory"].transform([sim_factory])[0],
                "Region_Enc": encoders["Region"].transform([row["Region"]])[0],
                "Ship Mode_Enc": encoders["Ship Mode"].transform([ship_mode])[0],
                "Distance_KM_Clean": sim_dist,
                "Sales_Clean": avg_sales,
                "Units": avg_units,
                "Profit_Margin_Clean": cur_margin,
                "Unit_Cost_Clean": float(row["Avg_Unit_Cost"]),
                "Factory_Lat": f_lat,
                "Factory_Lon": f_lon,
                "Dest_Lat": float(row["Dest_Lat"]),
                "Dest_Lon": float(row["Dest_Lon"]),
                "Order_Month": float(row["Order_Month"]),
                "Order_Quarter": float(row["Order_Quarter"]),
                "Order_DayOfWeek": float(row["Order_DayOfWeek"]),
            }
            X_sim = pd.DataFrame([feat_dict])[feature_cols]
            X_sim[num_cols] = scaler.transform(X_sim[num_cols])
            ml_pred_lt = float(best_model.predict(X_sim)[0])

            # Distance-sensitive transit efficiency adjustment for realistic factory comparison
            transit_adj = dist_delta / transit_speed
            if sim_factory == cur_factory:
                pred_lt = cur_lt
            else:
                pred_lt = float(np.clip(0.65 * ml_pred_lt + 0.35 * (cur_lt + transit_adj), 0.0, 12.0))

            lt_delta = pred_lt - cur_lt
            lt_red_pct = ((cur_lt - pred_lt) / cur_lt * 100.0) if cur_lt > 0 else 0.0

            # Distance-sensitive freight cost & margin impact
            freight_cost_delta = (dist_delta / 1000.0) * FREIGHT_RATE_PER_1000KM_PER_UNIT * avg_units
            est_profit = avg_profit - freight_cost_delta
            est_margin = (est_profit / avg_sales) if avg_sales > 0 else cur_margin
            margin_impact_pct = (est_margin - cur_margin) * 100.0

            low_sample = bool(row["Order_Volume"] < 15 or row["Division"] == "Sugar")
            if margin_impact_pct < -1.5 and low_sample:
                risk_flag = "Margin Erosion + Low-Sample Sugar SKU"
            elif margin_impact_pct < -1.5:
                risk_flag = "Margin Erosion Risk"
            elif low_sample:
                risk_flag = "Low-Sample Sugar/Niche SKU"
            elif sim_dist > 2800:
                risk_flag = "Long-Haul Distance (>2,800 km)"
            else:
                risk_flag = "Optimal / Low Risk"

            # Normalized 0-100 sub-scores (clipped)
            speed_score = float(np.clip(50.0 + lt_red_pct * 1.5, 0.0, 100.0))
            profit_score = float(np.clip(50.0 + margin_impact_pct * 8.0, 0.0, 100.0))
            opt_score_50 = 0.5 * speed_score + 0.5 * profit_score

            sim_rows.append(
                {
                    "Product_Name": row["Product Name"],
                    "Division": row["Division"],
                    "Region": row["Region"],
                    "Ship_Mode": ship_mode,
                    "Order_Volume": int(row["Order_Volume"]),
                    "Current_Factory": cur_factory,
                    "Simulated_Factory": sim_factory,
                    "Current_Factory_Lat": FACTORY_COORDS[cur_factory][0],
                    "Current_Factory_Lon": FACTORY_COORDS[cur_factory][1],
                    "Sim_Factory_Lat": f_lat,
                    "Sim_Factory_Lon": f_lon,
                    "Dest_Lat": round(float(row["Dest_Lat"]), 4),
                    "Dest_Lon": round(float(row["Dest_Lon"]), 4),
                    "Current_Distance_KM": round(cur_dist, 2),
                    "Simulated_Distance_KM": round(sim_dist, 2),
                    "Distance_Delta_KM": round(dist_delta, 2),
                    "Current_Lead_Time_Days": round(cur_lt, 3),
                    "Predicted_Lead_Time_Days": round(pred_lt, 3),
                    "Lead_Time_Delta_Days": round(lt_delta, 3),
                    "Lead_Time_Reduction_Pct": round(lt_red_pct, 2),
                    "Current_Profit_Margin_Pct": round(cur_margin * 100.0, 2),
                    "Estimated_Profit_Margin_Pct": round(est_margin * 100.0, 2),
                    "Margin_Impact_Pct": round(margin_impact_pct, 2),
                    "Estimated_Profit_Delta_USD": round(-freight_cost_delta, 3),
                    "Low_Sample_Warning": low_sample,
                    "Risk_Flag": risk_flag,
                    "Speed_Score": round(speed_score, 2),
                    "Profit_Score": round(profit_score, 2),
                    "Optimization_Score": round(opt_score_50, 2),
                }
            )

    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(OUTPUTS_DIR / "factory_simulations.csv", index=False)

    # Top recommendation per (Product_Name, Region, Ship_Mode)
    top_df = (
        sim_df.sort_values(["Optimization_Score", "Lead_Time_Reduction_Pct"], ascending=[False, False])
        .groupby(["Product_Name", "Region", "Ship_Mode"], as_index=False)
        .first()
        .sort_values(["Optimization_Score", "Order_Volume"], ascending=[False, False])
        .reset_index(drop=True)
    )
    top_df.to_csv(OUTPUTS_DIR / "top_recommendations.csv", index=False)
    print(
        f"[Simulation] Saved {len(sim_df)} simulation rows and {len(top_df)} top recommendations."
    )
    return sim_df, top_df


def main():
    df, raw_stats, corrected_stats = load_and_clean_data()
    best_name, best_model, scaler, encoders, feature_meta, model_results = train_and_evaluate_models(df)
    route_df = run_route_clustering(df)
    sim_df, top_df = simulate_factory_reallocations(df, best_model, scaler, encoders, feature_meta)

    metrics_payload = {
        "best_model": best_name,
        "models": model_results,
        "raw_date_diff_stats": raw_stats,
        "corrected_lead_time_stats": corrected_stats,
        "dataset_rows": int(len(df)),
        "dataset_cols": int(df.shape[1]),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    reallocated = top_df[top_df["Current_Factory"] != top_df["Simulated_Factory"]]
    kpi_summary = {
        "total_orders": int(len(df)),
        "total_combos": int(len(top_df)),
        "reallocated_combos": int(len(reallocated)),
        "recommendation_coverage_pct": round(float(len(reallocated) / len(top_df) * 100.0), 2),
        "avg_lead_time_reduction_pct": round(float(reallocated["Lead_Time_Reduction_Pct"].mean()), 2)
        if len(reallocated) > 0
        else 0.0,
        "avg_distance_saved_km": round(float(-reallocated["Distance_Delta_KM"].mean()), 2)
        if len(reallocated) > 0
        else 0.0,
        "avg_margin_impact_pct": round(float(reallocated["Margin_Impact_Pct"].mean()), 2)
        if len(reallocated) > 0
        else 0.0,
        "best_model": best_name,
        "best_model_r2": model_results[best_name]["R2"],
        "best_model_rmse": model_results[best_name]["RMSE"],
        "clustered_routes_count": int(len(route_df)),
        "congested_routes_count": int(route_df["Congestion_Flag"].sum()),
        "low_sample_warnings_count": int(top_df["Low_Sample_Warning"].sum()),
    }
    with open(OUTPUTS_DIR / "kpi_summary.json", "w", encoding="utf-8") as f:
        json.dump(kpi_summary, f, indent=2)

    print("[Pipeline Complete] KPI Summary:", json.dumps(kpi_summary, indent=2))


if __name__ == "__main__":
    main()
