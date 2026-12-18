# Executive Summary: Factory Reallocation & Shipping Optimization

**Prepared for:** Nassau Candy Distributor Leadership & Regional Supply Chain Stakeholders  
**Project:** Unified Mentor ML Project 2 — Factory Reallocation & Shipping Optimization System

---

## Business Challenge
Nassau Candy Distributor fulfills **10,194 orders** across **59 US states and Canadian provinces** from **5 manufacturing facilities**. Currently, each product is tied to a single legacy factory regardless of customer destination, causing unnecessary long-haul shipping, elevated freight costs, and slower delivery lead times.

## Key Technical Breakthrough: Resolving the Date-Shift Anomaly
During data auditing, historical shipping records showed an artificial multi-year offset in `Ship Date` (**904, 1,269, and 1,635 days**). By isolating and removing these systematic offsets, we recovered the true operational delivery window of **0 to 11 days** (average **3.96 days**), enabling accurate predictive modeling.

## Solution & Headline Impact
We built an end-to-end Machine Learning & Geospatial Simulation engine evaluating all **5 factories** for every **Product, Region, and Ship Mode** combination (**154 active combinations**, **770 simulated scenarios**):

- **72.73% Optimization Coverage**: **112 of 154** product-region-shipping combinations benefit from factory reallocation under a balanced Speed/Profit objective.
- **21.19% Faster Delivery**: Reallocated routes achieve an average **21.19% reduction in predicted lead time**.
- **1,372 km Shorter Hauls**: Reassigning orders to closer regional factories cuts average shipping distance by **1,372.35 km** per reallocated route.
- **+12.71% Margin Improvement**: Lower distance-sensitive freight costs yield an estimated **+12.71% average profit margin improvement** on reallocated routes.
- **Bottleneck Visibility**: K-Means route clustering identified **25 congested or slow routes** out of **53** factory-region-product corridors for immediate operational review.

## Governance & Risk Safeguards
- **Low-Volume Sugar Division Guardrail**: The 7 Sugar division SKUs represent only **40 historical orders** total; the system automatically flags **70 low-sample combinations** so leadership does not over-commit capital on sparse demand signals.
- **Interactive Control Deck**: The dark-mode Streamlit application allows executives to shift priorities dynamically between **Max Profit Stability (0)** and **Max Shipping Speed (100)** and export ready-to-execute allocation tables.
