# Factory Reallocation & Shipping Optimization for Nassau Candy Distributor: A Machine Learning & Geospatial Simulation Study

## 1. Abstract
This research investigates shipping lead-time inefficiencies and factory-to-market allocation across **10,194 historical orders** (18 attributes) from **Nassau Candy Distributor** spanning **59 US states and Canadian provinces** across 4 regions (`Interior`, `Atlantic`, `Gulf`, `Pacific`) and 4 shipping modes (`Standard Class`, `Second Class`, `First Class`, `Same Day`). A critical data anomaly—systematic multi-year `Ship Date` shifts clustered at **904, 1,269 (+365), and 1,635 (+731) days**—was identified and corrected to recover true `Lead_Time_Days` (**0–11 days**, mean **3.961 days**). Using Haversine geospatial distances from 5 manufacturing facilities to all 59 destination centroids, we evaluate three regression models (**Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor**), apply **K-Means clustering** (`k=4`) to route-level aggregates, and simulate reassigning every `(Product Name, Region, Ship Mode)` combination across all 5 factories. Under balanced Speed/Profit weighting (50/50), reallocating **112 of 154 active combinations (72.73% coverage)** achieves an average **21.19% lead-time reduction**, **1,372.35 km** average distance saved, and **+12.71%** freight-adjusted profit margin improvement.

---

## 2. Exploratory Data Analysis & Data Integrity

### 2.1 Dataset Overview
- **Records & Schema**: `data/Nassau Candy Distributor.csv` contains **10,194 rows** and **18 columns** with zero missing values.
- **Product Portfolio**: 15 SKUs across 3 divisions:
  - **Chocolate** (9,844 orders): `Wonka Bar - Milk Chocolate` (2,137), `Wonka Bar -Scrumdiddlyumptious` (2,064), `Wonka Bar - Triple Dazzle Caramel` (2,015), `Wonka Bar - Fudge Mallows` (1,818), `Wonka Bar - Nutty Crunch Surprise` (1,810).
  - **Other** (310 orders): `Wonka Gum` (120), `Kazookles` (96), `Lickable Wallpaper` (94).
  - **Sugar** (40 orders): `Laffy Taffy` (10), `SweeTARTS` (10), `Fizzy Lifting Drinks` (6), `Nerds` (4), `Hair Toffee` (4), `Everlasting Gobstopper` (3), `Fun Dip` (3).
- **Financials**: Mean order `Sales` = \$13.91 (min \$1.25, max \$260.00), mean `Units` = 3.79 (1–14), mean `Gross Profit` = \$9.17, mean `Cost` = \$4.74.

### 2.2 Critical Shifted `Ship Date` Anomaly & Correction
Parsing `Order Date` and `Ship Date` with `dayfirst=True` revealed that raw `Ship Date - Order Date` values spanned **904 to 1,642 days** (mean **1,320.84 days**, std **262.44 days**, median **1,274 days**), grouped into three distinct offset clusters:
1. **904-day cluster** (`raw <= 950`): **2,051** orders
2. **1,269-day cluster** (`950 < raw <= 1350`, +365 days): **4,764** orders
3. **1,635-day cluster** (`raw > 1350`, +731 days): **3,379** orders

Subtracting the nearest cluster anchor (`904`, `1269`, or `1635`) and clipping at `0` recovers true `Lead_Time_Days`:
- **Mean**: `3.961 days` | **Std**: `1.758 days` | **Range**: `0–11 days` | **Median**: `4.0 days`
- **By Ship Mode**: `Same Day` (`0.046 d`), `First Class` (`2.176 d`), `Second Class` (`3.235 d`), `Standard Class` (`4.997 d`).

---

## 3. Geospatial Engineering (Haversine Distance)

Each SKU is mapped to its current manufacturing facility, and each of the 59 US states and Canadian provinces is mapped to a static geographic centroid `(lat, lon)` without external API calls. Great-circle distance is computed using the **Haversine formula**:

$$
d = 2R \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta\phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta\lambda}{2}\right)}\right)
$$

where $R = 6,371\text{ km}$, $\phi_1, \phi_2$ are factory and destination latitudes in radians, and $\lambda_1, \lambda_2$ are longitudes in radians.

| Factory | Coordinates | Assigned Products |
| :--- | :--- | :--- |
| **Lot's O' Nuts** | `(32.881893, -111.768036)` | Wonka Bar - Nutty Crunch Surprise, Fudge Mallows, Scrumdiddlyumptious |
| **Wicked Choccy's** | `(32.076176, -81.088371)` | Wonka Bar - Milk Chocolate, Triple Dazzle Caramel |
| **Sugar Shack** | `(48.119140, -96.181150)` | Laffy Taffy, SweeTARTS, Nerds, Fun Dip, Fizzy Lifting Drinks |
| **Secret Factory** | `(41.446333, -90.565487)` | Everlasting Gobstopper, Lickable Wallpaper, Wonka Gum |
| **The Other Factory** | `(35.117500, -89.971107)` | Hair Toffee, Kazookles |

---

## 4. Machine Learning Modeling (LR vs. RF vs. GBR)

Using an **80/20 train-test split** (`random_state=42`), Winsorized numeric features (`1st–99th` percentiles), `StandardScaler`, and `LabelEncoder` for categoricals (`Product Name`, `Factory`, `Region`, `Ship Mode`), three regressors were trained to predict `Lead_Time_Days`:

| Model | RMSE (Days) | MAE (Days) | $R^2$ | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Linear Regression** | 1.2196 | 1.0026 | 0.5140 | Baseline |
| **Random Forest Regressor** | **0.9573** | **0.7677** | **0.7006** | **Selected Best** |
| **Gradient Boosting Regressor** | 0.9763 | 0.7887 | 0.6885 | Runner-up |

The **Random Forest Regressor** reduced RMSE by **21.5%** relative to Linear Regression and achieved **$R^2 = 0.7006$**, making it the production regressor for the 5-factory simulator.

---

## 5. K-Means Route Clustering & Bottleneck Diagnostics

K-Means clustering (`k=4`) was applied to standardized route-level aggregates (`Factory`, `Region`, `Product Name`) across `Avg_Lead_Time`, `Avg_Distance_KM`, `Avg_Profit_Margin`, and `Order_Volume`, yielding **53 distinct routes**:
- **25 routes** were flagged with `Congestion_Flag = True` (`Slow / Long-Haul Bottleneck` and `Moderate-Lag Regional Route`).
- **28 routes** fell into `High-Volume Core Corridor` or `Fast / Short-Haul Express` clusters.

---

## 6. Simulation & Strategic Recommendations

1. **Reallocate Cross-Country Chocolate Routes**: `Lot's O' Nuts` (Arizona) and `Wicked Choccy's` (Georgia) currently ship Wonka Bars across the entire continent; regionalizing production across `Secret Factory` (Illinois/Iowa border) and `The Other Factory` (Tennessee) cuts average distance by **1,372.35 km** on reallocated routes.
2. **Protect Low-Volume Sugar SKUs**: All 7 Sugar division SKUs (40 total orders; **70** `(Product, Region, Ship Mode)` simulation rows flagged with `Low_Sample_Warning`) should undergo capacity validation before physical line transfer.
3. **Adopt Dynamic Priority Weighting**: Operations teams should use the Streamlit Control Deck's Speed-vs-Profit slider (`0–100`) to tune factory assignments for peak-season SLA enforcement vs. off-peak margin preservation.
