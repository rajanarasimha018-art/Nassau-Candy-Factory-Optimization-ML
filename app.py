"""
Nassau Candy Distributor — Factory Reallocation & Shipping Optimization Control Deck
Premium Dark-Mode Streamlit Dashboard
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Nassau Candy | Factory & Shipping Control Deck",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.119140, -96.181150),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.117500, -89.971107),
}

# ---------------------------------------------------------------------------
# Dark-Mode Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
        overflow: visible;
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.3;
        white-space: normal;
        word-wrap: break-word;
        overflow-wrap: break-word;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        margin-top: 8px;
        margin-bottom: 0;
        line-height: 1.45;
        white-space: normal;
        word-wrap: break-word;
        overflow-wrap: break-word;
    }
    .kpi-card {
        background: #131a26;
        border: 1px solid #243044;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-delta-pos {
        font-size: 0.82rem;
        color: #34d399;
        margin-top: 6px;
        font-weight: 500;
    }
    .kpi-delta-warn {
        font-size: 0.82rem;
        color: #fbbf24;
        margin-top: 6px;
        font-weight: 500;
    }
    .kpi-delta-info {
        font-size: 0.82rem;
        color: #38bdf8;
        margin-top: 6px;
        font-weight: 500;
    }
    .section-card {
        background: #131a26;
        border: 1px solid #243044;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 14px;
    }
    div[data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #111827;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #1f2937;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 600;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1e293b;
        color: #38bdf8;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_artifacts():
    sim_df = pd.read_csv(OUTPUTS_DIR / "factory_simulations.csv")
    route_df = pd.read_csv(OUTPUTS_DIR / "route_clusters.csv")
    with open(OUTPUTS_DIR / "kpi_summary.json", "r", encoding="utf-8") as f:
        kpi_summary = json.load(f)
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return sim_df, route_df, kpi_summary, metrics


def apply_dark_plotly_layout(fig, height=420, title=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131a26",
        plot_bgcolor="#0f1520",
        font=dict(color="#e2e8f0", family="Inter, sans-serif"),
        height=height,
        margin=dict(l=24, r=24, t=48 if title else 24, b=24),
        title=dict(text=title, font=dict(size=15, color="#f8fafc")) if title else dict(text=""),
        legend=dict(bgcolor="rgba(19,26,38,0.7)", bordercolor="#243044", borderwidth=1),
    )
    return fig


def rescore_simulations(df, speed_weight_pct):
    """Dynamically re-score all 5-factory simulations based on slider weight (0-100)."""
    w_speed = speed_weight_pct / 100.0
    w_profit = 1.0 - w_speed
    scored = df.copy()
    scored["Dynamic_Score"] = (
        w_speed * scored["Speed_Score"] + w_profit * scored["Profit_Score"]
    ).round(2)
    return scored


# ---------------------------------------------------------------------------
# Load Data
# ---------------------------------------------------------------------------
sim_raw, route_df, kpi_summary, metrics = load_artifacts()

# ---------------------------------------------------------------------------
# Sidebar Control Deck
# ---------------------------------------------------------------------------
if "speed_weight" not in st.session_state:
    st.session_state["speed_weight"] = 50
if "preset" not in st.session_state:
    st.session_state["preset"] = "Balanced (50/50)"
if "sel_product" not in st.session_state:
    st.session_state["sel_product"] = "All Products"
if "sel_region" not in st.session_state:
    st.session_state["sel_region"] = "All Regions"
if "sel_ship_mode" not in st.session_state:
    st.session_state["sel_ship_mode"] = "All Ship Modes"


def apply_preset():
    preset = st.session_state["preset"]
    if preset == "Max Speed (90/10)":
        st.session_state["speed_weight"] = 90
    elif preset == "Profit First (10/90)":
        st.session_state["speed_weight"] = 10
    else:
        st.session_state["speed_weight"] = 50


def reset_all_filters():
    st.session_state["preset"] = "Balanced (50/50)"
    st.session_state["speed_weight"] = 50
    st.session_state["sel_product"] = "All Products"
    st.session_state["sel_region"] = "All Regions"
    st.session_state["sel_ship_mode"] = "All Ship Modes"


with st.sidebar:
    st.markdown("### 🎛️ Control Deck")
    st.caption("Configure optimization weights & hierarchical filters")

    st.radio(
        "Scenario Preset",
        ["Balanced (50/50)", "Max Speed (90/10)", "Profit First (10/90)"],
        key="preset",
        on_change=apply_preset,
    )

    speed_weight = st.slider(
        "Optimization Priority (Profit ↔ Speed)",
        min_value=0,
        max_value=100,
        key="speed_weight",
        help="0 = Max Profit Stability | 100 = Max Shipping Speed",
    )
    st.caption(f"Weighting: **{speed_weight}% Speed** / **{100 - speed_weight}% Profit**")

    st.divider()
    st.markdown("#### Hierarchical Filters")

    products = ["All Products"] + sorted(sim_raw["Product_Name"].unique().tolist())
    sel_product = st.selectbox("Product SKU", products, key="sel_product")

    regions = ["All Regions"] + sorted(sim_raw["Region"].unique().tolist())
    sel_region = st.selectbox("Destination Region", regions, key="sel_region")

    ship_modes = ["All Ship Modes"] + sorted(sim_raw["Ship_Mode"].unique().tolist())
    sel_ship_mode = st.selectbox("Ship Mode", ship_modes, key="sel_ship_mode")

    st.button("↺ Reset Filters", on_click=reset_all_filters, use_container_width=True)

    st.divider()
    st.markdown("#### Model Snapshot")
    st.caption(
        f"Best Regressor: **{metrics['best_model']}**\n\n"
        f"Test R²: **{metrics['models'][metrics['best_model']]['R2']:.4f}** | "
        f"RMSE: **{metrics['models'][metrics['best_model']]['RMSE']:.4f} d**"
    )

# ---------------------------------------------------------------------------
# Dynamic Filtering & Re-Scoring
# ---------------------------------------------------------------------------
sim_scored = rescore_simulations(sim_raw, speed_weight)

filtered_sim = sim_scored.copy()
if sel_product != "All Products":
    filtered_sim = filtered_sim[filtered_sim["Product_Name"] == sel_product]
if sel_region != "All Regions":
    filtered_sim = filtered_sim[filtered_sim["Region"] == sel_region]
if sel_ship_mode != "All Ship Modes":
    filtered_sim = filtered_sim[filtered_sim["Ship_Mode"] == sel_ship_mode]

# Best recommended factory per (Product_Name, Region, Ship_Mode) under current slider
dyn_top = (
    filtered_sim.sort_values(["Dynamic_Score", "Lead_Time_Reduction_Pct"], ascending=[False, False])
    .groupby(["Product_Name", "Region", "Ship_Mode"], as_index=False)
    .first()
    .sort_values(["Dynamic_Score", "Order_Volume"], ascending=[False, False])
    .reset_index(drop=True)
)

reallocated_dyn = dyn_top[dyn_top["Current_Factory"] != dyn_top["Simulated_Factory"]]
coverage_pct = (len(reallocated_dyn) / len(dyn_top) * 100.0) if len(dyn_top) > 0 else 0.0
avg_lt_red = (
    reallocated_dyn["Lead_Time_Reduction_Pct"].mean() if len(reallocated_dyn) > 0 else 0.0
)
avg_margin_imp = (
    reallocated_dyn["Margin_Impact_Pct"].mean() if len(reallocated_dyn) > 0 else 0.0
)
# Scenario confidence blends model R2 and sample adequacy (>=15 orders)
sample_adequacy = (
    (~dyn_top["Low_Sample_Warning"]).mean() if len(dyn_top) > 0 else 0.0
)
confidence_score = (
    0.70 * metrics["models"][metrics["best_model"]]["R2"] + 0.30 * sample_adequacy
) * 100.0

# ---------------------------------------------------------------------------
# Hero Header & KPI Cards
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
    <p class="hero-title">🏭 Nassau Candy Distributor — Factory Reallocation & Shipping Control Deck</p>
    <p class="hero-subtitle">
        ML-driven 5-factory lead-time simulation, Haversine freight economics, and K-Means route bottleneck diagnostics across 10,194 historical orders.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">Lead Time Reduction</div>
        <div class="kpi-value">{avg_lt_red:.1f}%</div>
        <div class="kpi-delta-pos">Across {len(reallocated_dyn)} reallocated routes</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
with k2:
    margin_cls = "kpi-delta-pos" if avg_margin_imp >= 0 else "kpi-delta-warn"
    margin_sign = "+" if avg_margin_imp >= 0 else ""
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">Profit Impact Stability</div>
        <div class="kpi-value">{margin_sign}{avg_margin_imp:.2f}%</div>
        <div class="{margin_cls}">Avg freight-adjusted margin delta</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">Scenario Confidence</div>
        <div class="kpi-value">{confidence_score:.1f}%</div>
        <div class="kpi-delta-info">Model R² ({metrics['models'][metrics['best_model']]['R2']:.2f}) + sample adequacy</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">Recommendation Coverage</div>
        <div class="kpi-value">{coverage_pct:.1f}%</div>
        <div class="kpi-delta-info">{len(reallocated_dyn)} of {len(dyn_top)} active combos</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4 Core Modules (Tabs)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🗺️ Factory Optimization Simulator",
        "⚖️ What-If Scenario Analysis",
        "📋 Recommendation Dashboard",
        "⚠️ Risk & Impact Panel",
    ]
)

# === TAB 1: Factory Optimization Simulator ===
with tab1:
    if len(filtered_sim) == 0:
        st.warning("No simulation rows match the current filter selection.")
    else:
        col_left, col_right = st.columns([1.05, 1.25], gap="medium")

        with col_left:
            st.subheader("5-Factory Performance Comparison")
            factory_agg = (
                filtered_sim.groupby("Simulated_Factory", as_index=False)
                .agg(
                    Avg_Predicted_LT=("Predicted_Lead_Time_Days", "mean"),
                    Avg_Distance_KM=("Simulated_Distance_KM", "mean"),
                    Avg_Est_Margin_Pct=("Estimated_Profit_Margin_Pct", "mean"),
                    Avg_Score=("Dynamic_Score", "mean"),
                )
                .sort_values("Avg_Score", ascending=False)
            )
            fig_bar = px.bar(
                factory_agg,
                x="Simulated_Factory",
                y="Avg_Predicted_LT",
                color="Avg_Score",
                color_continuous_scale="Tealgrn",
                text=factory_agg["Avg_Predicted_LT"].round(2),
                labels={
                    "Simulated_Factory": "Candidate Factory",
                    "Avg_Predicted_LT": "Predicted Lead Time (Days)",
                    "Avg_Score": "Score",
                },
            )
            fig_bar.update_traces(textposition="outside", cliponaxis=False)
            apply_dark_plotly_layout(fig_bar, height=340, title="Predicted Lead Time by Candidate Factory")
            max_lt = float(factory_agg["Avg_Predicted_LT"].max()) if len(factory_agg) > 0 else 5.0
            fig_bar.update_yaxes(range=[0, max_lt * 1.22])
            fig_bar.update_layout(margin=dict(l=24, r=24, t=52, b=24))
            st.plotly_chart(fig_bar, use_container_width=True)

            st.dataframe(
                factory_agg.rename(
                    columns={
                        "Simulated_Factory": "Factory",
                        "Avg_Predicted_LT": "Lead Time (d)",
                        "Avg_Distance_KM": "Dist. (km)",
                        "Avg_Est_Margin_Pct": "Margin (%)",
                        "Avg_Score": "Score",
                    }
                ),
                column_config={
                    "Factory": st.column_config.TextColumn("Factory", width="medium"),
                    "Lead Time (d)": st.column_config.NumberColumn("Lead Time (d)", format="%.2f", width="small"),
                    "Dist. (km)": st.column_config.NumberColumn("Dist. (km)", format="%,.0f", width="small"),
                    "Margin (%)": st.column_config.NumberColumn("Margin (%)", format="%.2f%%", width="small"),
                    "Score": st.column_config.NumberColumn("Score", format="%.1f", width="small"),
                },
                use_container_width=True,
                hide_index=True,
            )

        with col_right:
            st.subheader("US & Canada Factory-to-Market Route Map")
            st.caption("Solid green = Reallocated routes | Dashed slate = Current routes")
            fig_map = go.Figure()

            # Plot top recommended routes (up to 40 highest-volume routes for clarity)
            map_routes = dyn_top.sort_values("Order_Volume", ascending=False).head(40)
            for _, r in map_routes.iterrows():
                is_changed = r["Current_Factory"] != r["Simulated_Factory"]
                line_color = "#10b981" if is_changed else "#64748b"
                fig_map.add_trace(
                    go.Scattergeo(
                        lon=[r["Sim_Factory_Lon"], r["Dest_Lon"]],
                        lat=[r["Sim_Factory_Lat"], r["Dest_Lat"]],
                        mode="lines",
                        line=dict(
                            width=1.8 if is_changed else 1.0,
                            color=line_color,
                            dash="solid" if is_changed else "dot",
                        ),
                        opacity=0.78 if is_changed else 0.42,
                        hoverinfo="text",
                        text=(
                            f"<b>{r['Product_Name']}</b> ({r['Region']} · {r['Ship_Mode']})<br>"
                            f"Current: {r['Current_Factory']} → Rec: <b>{r['Simulated_Factory']}</b><br>"
                            f"LT Delta: {r['Lead_Time_Delta_Days']:+.2f} d | Dist: {r['Simulated_Distance_KM']:,.0f} km"
                        ),
                        showlegend=False,
                    )
                )

            # Destination centroids (markers only + rich hover tooltips)
            dest_pts = (
                map_routes.groupby("Region", as_index=False)
                .agg(
                    Dest_Lat=("Dest_Lat", "mean"),
                    Dest_Lon=("Dest_Lon", "mean"),
                    Route_Count=("Order_Volume", "count"),
                    Total_Orders=("Order_Volume", "sum"),
                )
            )
            fig_map.add_trace(
                go.Scattergeo(
                    lon=dest_pts["Dest_Lon"],
                    lat=dest_pts["Dest_Lat"],
                    mode="markers",
                    hoverinfo="text",
                    text=[
                        f"<b>{r['Region']} Region Centroid</b><br>"
                        f"Active Routes: {r['Route_Count']} | Orders: {r['Total_Orders']:,}"
                        for _, r in dest_pts.iterrows()
                    ],
                    marker=dict(size=11, color="#38bdf8", line=dict(width=1.5, color="#0f172a")),
                    name="Region Centroids",
                )
            )

            # Factory markers with non-overlapping custom text positions
            factory_text_pos = {
                "Sugar Shack": "top center",
                "Secret Factory": "top right",
                "The Other Factory": "bottom center",
                "Lot's O' Nuts": "bottom left",
                "Wicked Choccy's": "bottom right",
            }
            f_names = list(FACTORY_COORDS.keys())
            f_lats = [FACTORY_COORDS[k][0] for k in f_names]
            f_lons = [FACTORY_COORDS[k][1] for k in f_names]
            f_pos = [factory_text_pos.get(k, "top center") for k in f_names]
            fig_map.add_trace(
                go.Scattergeo(
                    lon=f_lons,
                    lat=f_lats,
                    mode="markers+text",
                    text=f_names,
                    textposition=f_pos,
                    textfont=dict(size=11, color="#fef3c7"),
                    hoverinfo="text",
                    hovertext=[
                        f"<b>{k}</b><br>Lat: {FACTORY_COORDS[k][0]:.4f}, Lon: {FACTORY_COORDS[k][1]:.4f}"
                        for k in f_names
                    ],
                    marker=dict(size=14, symbol="star", color="#f59e0b", line=dict(width=1, color="#0f172a")),
                    name="Nassau Factories",
                )
            )

            fig_map.update_geos(
                projection_type="mercator",
                lataxis_range=[22, 54],
                lonaxis_range=[-128, -64],
                fitbounds=False,
                showland=True,
                landcolor="#1e293b",
                showocean=True,
                oceancolor="#0b0f19",
                showlakes=True,
                lakecolor="#0b0f19",
                showcountries=True,
                showsubunits=True,
                subunitcolor="#334155",
                countrycolor="#475569",
                bgcolor="#131a26",
            )
            apply_dark_plotly_layout(fig_map, height=460, title=None)
            fig_map.update_layout(
                title=dict(text=""),
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=0.02,
                    xanchor="left",
                    x=0.02,
                    bgcolor="rgba(19,26,38,0.85)",
                    bordercolor="#243044",
                    borderwidth=1,
                ),
            )
            st.plotly_chart(fig_map, use_container_width=True)

# === TAB 2: What-If Scenario Analysis ===
with tab2:
    if len(dyn_top) == 0:
        st.warning("No combos match the current filter selection.")
    else:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.subheader("Current vs. Recommended Comparison")
            comp_df = pd.DataFrame(
                {
                    "Metric": [
                        "Avg Lead Time (Days)",
                        "Avg Shipping Distance (km)",
                        "Avg Profit Margin (%)",
                    ],
                    "Current Baseline": [
                        round(dyn_top["Current_Lead_Time_Days"].mean(), 2),
                        round(dyn_top["Current_Distance_KM"].mean(), 1),
                        round(dyn_top["Current_Profit_Margin_Pct"].mean(), 2),
                    ],
                    "Recommended Scenario": [
                        round(dyn_top["Predicted_Lead_Time_Days"].mean(), 2),
                        round(dyn_top["Simulated_Distance_KM"].mean(), 1),
                        round(dyn_top["Estimated_Profit_Margin_Pct"].mean(), 2),
                    ],
                }
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Lead time delta by Ship Mode
            lt_ship = (
                dyn_top.groupby("Ship_Mode", as_index=False)[
                    ["Current_Lead_Time_Days", "Predicted_Lead_Time_Days"]
                ]
                .mean()
                .melt(id_vars="Ship_Mode", var_name="Scenario", value_name="Days")
            )
            lt_ship["Scenario"] = lt_ship["Scenario"].replace(
                {
                    "Current_Lead_Time_Days": "Current Lead Time",
                    "Predicted_Lead_Time_Days": "Recommended Lead Time",
                }
            )
            fig_delta = px.bar(
                lt_ship,
                x="Ship_Mode",
                y="Days",
                color="Scenario",
                barmode="group",
                labels={"Ship_Mode": "Ship Mode", "Days": "Avg Lead Time (Days)"},
                color_discrete_map={
                    "Current Lead Time": "#64748b",
                    "Recommended Lead Time": "#38bdf8",
                },
            )
            apply_dark_plotly_layout(fig_delta, height=340, title="Lead Time: Current vs. Recommended by Ship Mode")
            st.plotly_chart(fig_delta, use_container_width=True)

        with c2:
            st.subheader("K-Means Route Bottleneck Clusters")
            filtered_routes = route_df.copy()
            if sel_product != "All Products":
                filtered_routes = filtered_routes[filtered_routes["Product Name"] == sel_product]
            if sel_region != "All Regions":
                filtered_routes = filtered_routes[filtered_routes["Region"] == sel_region]

            fig_km = px.scatter(
                filtered_routes,
                x="Avg_Distance_KM",
                y="Avg_Lead_Time",
                size="Order_Volume",
                color="Cluster_Label",
                hover_data=["Factory", "Region", "Product Name", "Avg_Profit_Margin"],
                color_discrete_sequence=["#f43f5e", "#f59e0b", "#38bdf8", "#34d399"],
                labels={
                    "Avg_Distance_KM": "Average Distance (km)",
                    "Avg_Lead_Time": "Average Lead Time (Days)",
                    "Cluster_Label": "Route Cluster",
                },
            )
            apply_dark_plotly_layout(fig_km, height=430, title="K-Means Route Clustering (Size = Order Volume)")
            st.plotly_chart(fig_km, use_container_width=True)

# === TAB 3: Recommendation Dashboard ===
with tab3:
    st.subheader("Ranked Top-N Factory Reallocation Recommendations")
    col_f1, col_f2, col_f3 = st.columns([1, 1, 1])
    with col_f1:
        only_changes = st.checkbox("Show Only Reallocations (Exclude Keep-Current)", value=True)
    with col_f2:
        top_n = st.slider("Top N Rows", min_value=5, max_value=max(5, len(dyn_top)), value=min(25, max(5, len(dyn_top))))
    with col_f3:
        csv_bytes = dyn_top.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Recommendations CSV",
            data=csv_bytes,
            file_name="nassau_candy_recommendations.csv",
            mime="text/csv",
            use_container_width=True,
        )

    rec_view = reallocated_dyn if only_changes else dyn_top
    rec_view = rec_view.head(top_n)

    display_cols = [
        "Product_Name",
        "Region",
        "Ship_Mode",
        "Order_Volume",
        "Current_Factory",
        "Simulated_Factory",
        "Current_Lead_Time_Days",
        "Predicted_Lead_Time_Days",
        "Lead_Time_Reduction_Pct",
        "Distance_Delta_KM",
        "Margin_Impact_Pct",
        "Dynamic_Score",
        "Risk_Flag",
    ]
    st.dataframe(
        rec_view[display_cols].rename(
            columns={
                "Product_Name": "Product",
                "Ship_Mode": "Ship Mode",
                "Order_Volume": "Orders",
                "Current_Factory": "Current Factory",
                "Simulated_Factory": "Recommended Factory",
                "Current_Lead_Time_Days": "Cur. LT (d)",
                "Predicted_Lead_Time_Days": "Rec. LT (d)",
                "Lead_Time_Reduction_Pct": "LT Red. (%)",
                "Distance_Delta_KM": "Dist. Delta (km)",
                "Margin_Impact_Pct": "Margin Impact (%)",
                "Dynamic_Score": "Score",
                "Risk_Flag": "Risk Flag",
            }
        ),
        use_container_width=True,
        hide_index=True,
        height=460,
    )

# === TAB 4: Risk & Impact Panel ===
with tab4:
    r_left, r_right = st.columns([1.1, 1.0], gap="medium")

    with r_left:
        st.subheader("Risk Alerts & Low-Sample Sugar SKU Warnings")
        risk_counts = dyn_top["Risk_Flag"].value_counts().reset_index()
        risk_counts.columns = ["Risk_Flag", "Count"]
        fig_risk = px.bar(
            risk_counts,
            x="Count",
            y="Risk_Flag",
            orientation="h",
            color="Risk_Flag",
            labels={"Risk_Flag": "", "Count": "Route Count"},
            color_discrete_sequence=["#34d399", "#f59e0b", "#f43f5e", "#38bdf8"],
        )
        apply_dark_plotly_layout(fig_risk, height=290, title="Recommendation Risk Distribution")
        fig_risk.update_yaxes(title_text="")
        fig_risk.update_layout(showlegend=False)
        st.plotly_chart(fig_risk, use_container_width=True)

        high_risk_df = (
            dyn_top[dyn_top["Risk_Flag"] != "Optimal / Low Risk"][
                [
                    "Product_Name",
                    "Division",
                    "Region",
                    "Ship_Mode",
                    "Order_Volume",
                    "Simulated_Factory",
                    "Margin_Impact_Pct",
                    "Risk_Flag",
                ]
            ]
            .head(15)
            .rename(
                columns={
                    "Product_Name": "Product",
                    "Ship_Mode": "Ship Mode",
                    "Order_Volume": "Orders",
                    "Simulated_Factory": "Recommended Factory",
                    "Margin_Impact_Pct": "Margin Impact (%)",
                    "Risk_Flag": "Risk Flag",
                }
            )
        )
        st.markdown("**Flagged Routes Requiring Review**")
        st.dataframe(high_risk_df, use_container_width=True, hide_index=True, height=250)

    with r_right:
        st.subheader("ML Model Evaluation (LR vs RF vs GBR)")
        model_rows = []
        for m_name, m_vals in metrics["models"].items():
            model_rows.append(
                {
                    "Model": m_name,
                    "RMSE": m_vals["RMSE"],
                    "MAE": m_vals["MAE"],
                    "R²": m_vals["R2"],
                    "Status": "✅ Best" if m_name == metrics["best_model"] else "",
                }
            )
        model_df = pd.DataFrame(model_rows)
        st.dataframe(model_df, use_container_width=True, hide_index=True)

        fig_m = px.bar(
            model_df,
            x="Model",
            y=["RMSE", "MAE"],
            barmode="group",
            labels={"value": "Error (Days)", "variable": "Metric"},
            color_discrete_map={"RMSE": "#38bdf8", "MAE": "#a78bfa"},
        )
        apply_dark_plotly_layout(fig_m, height=290, title="Regression Error Comparison (80/20 Holdout)")
        fig_m.update_yaxes(title_text="Error (Days)")
        st.plotly_chart(fig_m, use_container_width=True)

        raw_s = metrics["raw_date_diff_stats"]
        cor_s = metrics["corrected_lead_time_stats"]
        st.info(
            f"**Ship Date Anomaly Fix Verified:** Raw `Ship Date - Order Date` averaged "
            f"**{raw_s['mean']} days** (clustered at +904, +1269, +1635 offsets). "
            f"After offset subtraction, true `Lead_Time_Days` spans **{cor_s['min']}–{cor_s['max']} days** "
            f"(mean **{cor_s['mean']} days**)."
        )
