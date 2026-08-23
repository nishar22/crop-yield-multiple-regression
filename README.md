# Environmental & Agricultural Determinants of Crop Yield

A panel-data econometric regression analysis evaluating the statistical significance, functional form, and robustness of climate and agricultural input variables on crop productivity across 101 countries over a 24-year period (1990–2013).

---

## Executive Summary

This repository contains the complete econometric pipeline, statistical diagnostics, and visualization scripts for analyzing crop yield determinants. By accounting for repeated panel observations through two-way fixed effects (Country and Crop) and cluster-robust variance estimation, the project resolves classic cross-sectional confounding issues (such as spurious non-linearities and inverted temperature coefficients).

* **Dataset Scope:** $N = 13,130$ clean observations across 101 countries and 10 major crop types ($1990	ext{–}2013$).
* **Baseline OLS vs. Two-Way FE:** Adding country and crop controls increases explained variance ($R^2$) from $0.068$ to $0.791$ while eliminating omitted-variable bias.
* **Robust Significance:** All target regressors (rainfall, temperature, pesticide tonnage) remain statistically significant at $lpha = 0.05$ under country-level cluster-robust standard error specifications.

---

## Primary Findings & Hypothesis Testing

| Hypothesis | Evaluated Parameter | Model Coefficient ($eta$) | Robust $p$-value | Empirical Conclusion |
| :--- | :--- | :--- | :--- | :--- |
| **H1: Rainfall** | $\beta_{\text{rain}} = 0$ | $+0.00018$ | $p < 0.001$ | **Rejected.** $+100\text{ mm/yr}$ rainfall $\rightarrow \approx +1.8\%$ yield increase. |
| **H2: Temperature** | $\beta_{\text{temp}} = 0$ | $+0.0774$ | $p < 0.001$ | **Rejected.** $+1^\circ\text{C}$ temperature $\rightarrow \approx +7.7\%$ within-country yield increase. |
| **H3: Pesticides** | $\beta_{\text{pest}} = 0$ | $+0.0394$ | $p = 0.031$ | **Rejected.** $+1\%$ pesticide tonnage $\rightarrow \approx +0.04\%$ yield increase. |
| **H4: Quadratic Temp** | $\beta_{\text{temp}^2} = 0$ | $+0.000125$ | $p = 0.860$ | **Failed to Reject.** Linear temperature specification is preferred ($F = 0.03$). |

---

## Key Econometric Insights

### 1. Data Cleaning & Non-Independence
* Dropped **2,310 exact duplicate rows** and resolved **12,802 merge-artifact duplicate rows** caused by many-to-one joins in source climate tables.
* Resolving these duplicates prevents artificial sample inflation, which otherwise understates standard errors.

### 2. Resolution of the Temperature Sign Paradox
* **Naive Pooled OLS:** Reports a negative temperature coefficient ($eta = -0.0148, p < 0.001$) because cooler, industrialized nations have higher baseline agricultural technology.
* **Two-Way Fixed Effects:** Flips the coefficient to positive ($eta = +0.0774, p < 0.001$), isolating true within-country temperature variation over time.

### 3. Autocorrelation & Clustering
* The naive OLS model exhibits severe residual autocorrelation ($	ext{Durbin–Watson} = 0.145$).
* Country-level cluster-robust standard errors allow arbitrary correlation across years and crops within each country. Although standard error estimates roughly triple for pesticide usage, all variables remain statistically significant.

---

## Model Architecture & Specification

$$\log(	ext{Yield}_{ict}) = eta_0 + eta_1 \cdot 	ext{Rainfall}_{ct} + eta_2 \cdot 	ext{Temp}_{ct} + eta_3 \cdot \log(1 + 	ext{Pesticides}_{ct}) + \gamma_i + \delta_c + arepsilon_{ict}$$

Where:
* $i$ indexes crop type ($\gamma_i$ = Crop Fixed Effects).
* $c$ indexes country ($\delta_c$ = Country Fixed Effects).
* $t$ indexes panel time period ($1990	ext{–}2013$).

---

## Project Structure

```text
├── data/
│   ├── raw/yield_df.csv            # Original uncleaned dataset
│   └── processed/clean_panel.csv   # Cleaned & collapsed panel dataset (13,130 rows)
├── figures/                        # Generated PNG plot files
│   ├── dist_yield_climate.png      # Figure 1: Variable distributions
│   ├── dist_pesticides.png         # Figure 2: Pesticide log transformation
│   ├── yield_by_crop.png           # Figure 3: Boxplot of yield by crop identity
│   ├── top_countries_yield.png     # Figure 4: Top 15 country yield baselines
│   ├── corr_heatmap.png            # Figure 5: Pairwise correlation matrix
│   ├── diagnostics_qq_resid.png    # Figure 6: Diagnostic residual & Q-Q plots
│   ├── coef_se_comparison.png      # Figure 7: Standard error variance comparison
│   └── r2_by_model.png             # Figure 8: Model variance fit comparison (Adj R²)
├── scripts/
│   ├── data_cleaning.py            # Deduplication & aggregation pipeline
│   ├── econometric_models.py       # OLS, FE, & Robust variance estimation
│   └── generate_figures.py         # Matplotlib / Seaborn visualization generation
├── report_generator.py             # Converts analysis & embedded Base64 charts to PDF
├── README.md                       # Repository overview and documentation
└── requirements.txt                # Dependencies for python environment
```

---

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/crop-yield-regression-analysis.git
   cd crop-yield-regression-analysis
   ```

2. **Set up virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scriptsctivate
   pip install -r requirements.txt
   ```

3. **Run data cleaning & estimation pipeline:**
   ```bash
   python scripts/data_cleaning.py
   python scripts/econometric_models.py
   ```

4. **Compile PDF Report with embedded visualizations:**
   ```bash
   python report_generator.py
   ```

---

## Dependencies

* `python >= 3.9`
* `pandas`, `numpy`
* `statsmodels`, `linearmodels`
* `matplotlib`, `seaborn`
* `weasyprint`, `pypdf`
