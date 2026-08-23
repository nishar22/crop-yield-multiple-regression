# Crop Yield Multiple Regression Analysis

A panel-data econometric regression analysis evaluating the impact of environmental and agricultural factors—rainfall, temperature, and pesticide usage—on crop yields across 101 countries over a 24-year period (1990–2013).

---

## Executive Summary

This project addresses the challenge of estimating true environmental and agricultural driver effects on crop productivity from observational panel data. By transitioning from a naive pooled OLS specification to a Two-Way Fixed Effects model (controlling for unobserved Country and Crop invariants), the analysis resolves key econometric issues, such as omitted variable bias, spurious non-linearities, and inverted temperature sign coefficients.

* **Repository:** [https://github.com/nishar22/crop-yield-multiple-regression](https://github.com/nishar22/crop-yield-multiple-regression)
* **Dataset Scope:** $N = 13,130$ panel observations across 101 countries and 10 major crop types (1990–2013).
* **Explanatory Fit:** Model fit ($R^2$) increases from $0.068$ (Naive Pooled OLS) to $0.791$ (Two-Way FE).
* **Statistical Significance:** Rainfall, temperature, and pesticide use remain statistically significant at $\alpha = 0.05$ under cluster-robust standard error specifications.

---

## Key Hypothesis Testing Results

| Hypothesis | Parameter | Model Coefficient ($\int \beta$) | Cluster-Robust $p$-value | Conclusion |
| :--- | :--- | :--- | :--- | :--- |
| **H1: Rainfall** | $\beta_{\text{rain}} = 0$ | $+0.00018$ | $p < 0.001$ | **Rejected.** $+100\text{ mm/yr}$ rainfall $\rightarrow \approx +1.8\%$ yield increase. |
| **H2: Temperature** | $\beta_{\text{temp}} = 0$ | $+0.0774$ | $p < 0.001$ | **Rejected.** $+1^\circ\text{C}$ temperature $\rightarrow \approx +7.7\%$ within-country yield increase. |
| **H3: Pesticides** | $\beta_{\text{pest}} = 0$ | $+0.0394$ | $p = 0.031$ | **Rejected.** $+1\%$ pesticide tonnage $\rightarrow \approx +0.04\%$ yield increase. |
| **H4: Quadratic Temp** | $\beta_{\text{temp}^2} = 0$ | $+0.000125$ | $p = 0.860$ | **Failed to Reject.** Linear temperature specification is preferred. |

---

## Core Econometric Findings

1. **Panel Non-Independence & Data Deduplication:**
   * Removed 2,310 exact duplicate rows and collapsed 12,802 merge-artifact duplicates caused by temperature table joins.
   * Addressed residual panel autocorrelation (naive Durbin-Watson = 0.145) using country-level cluster-robust standard errors.

2. **Resolution of Omitted Variable Confounding:**
   * **Naive OLS Paradox:** Yield correlates negatively with temperature ($eta = -0.0148$) due to wealthier, cooler nations having higher agricultural capital.
   * **Fixed Effects Correction:** Controlling for baseline country and crop differences flips the temperature coefficient to positive ($eta = +0.0774$), isolating true within-country variation over time.

3. **Out-of-Sample Validation:**
   * Time-based holdout test (1990–2009 training, 2010–2013 testing) yielded an out-of-sample $R^2 = 0.758$ (vs. in-sample $R^2 = 0.795$), confirming robust generalization without overfitting.

---

## Model Specification

$$\log(\text{Yield}_{ict}) = \beta_0 + \beta_1 \cdot \text{Rainfall}_{ct} + \beta_2 \cdot \text{Temp}_{ct} + \beta_3 \cdot \log(1 + \text{Pesticides}_{ct}) + \gamma_i + \delta_c + \varepsilon_{ict}$$

Where:
* $i$ indexes crop type ($\gamma_i$ = Crop Fixed Effects)
* $c$ indexes country ($\delta_c$ = Country Fixed Effects)
* $t$ indexes panel year ($1990\text{–}2013$)

---

## Repository Structure

```text
├── crop_yield_regression_report.pdf   # Complete published 3-page PDF report
├── report.html                        # HTML source template for PDF compilation
├── figures/                           # Generated analytical visual plots
│   ├── dist_yield_climate.png         # Distribution of target & climate variables
│   ├── dist_pesticides.png            # Pesticide log transformation distributions
│   ├── yield_by_crop.png              # Yield variations across crop types
│   ├── top_countries_yield.png        # Top 15 country median yield baselines
│   ├── corr_heatmap.png               # Correlation matrix of numeric predictors
│   ├── diagnostics_qq_resid.png       # Q-Q plot and Residuals vs Fitted diagnostics
│   ├── coef_se_comparison.png         # Coefficient CIs across SE specifications
│   └── r2_by_model.png                # Adjusted R² progression across models
├── README.md                          # Repository documentation
└── requirements.txt                   # Environment dependencies
```

---

## Quickstart & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nishar22/crop-yield-multiple-regression.git
   cd crop-yield-multiple-regression
   ```

2. **Set up virtual environment & install requirements:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Generate the PDF Report:**
   ```bash
   python report_generator.py
   ```
