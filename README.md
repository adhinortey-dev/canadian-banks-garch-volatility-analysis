# Canadian Banks GARCH-X Volatility Analysis

This project analyzes daily stock-return volatility for five major Canadian banks using baseline GARCH(1,1) and GARCH-X(1,1) models. The GARCH-X specification adds interest-rate level and interest-rate volatility variables to test whether macro-financial conditions improve volatility modeling.

## Project Question

Do short-term and long-term Canadian interest-rate variables improve volatility modeling for major Canadian bank stock returns compared with a standard GARCH(1,1) benchmark?

## Data

The dataset covers daily observations from **January 2015 to December 2025** for:

- Bank of Montreal (`BMO`)
- Bank of Nova Scotia (`BNS`)
- Canadian Imperial Bank of Commerce (`CM`)
- Royal Bank of Canada (`RY`)
- Toronto-Dominion Bank (`TD`)

Variables include open, high, low, close, adjusted close, volume, 90-day Treasury bill rate, and 10-year Government of Canada yield.

## Methods

- Daily log-return calculation from adjusted close prices.
- Rolling 60-day interest-rate volatility features.
- Baseline GARCH(1,1) model with Student-t errors.
- GARCH-X(1,1) model with interest-rate level and volatility regressors.
- Maximum likelihood estimation.
- Likelihood ratio testing between baseline GARCH and GARCH-X.
- Conditional volatility visualization and standardized residual diagnostics.

## Key Results

![Likelihood ratio test p-values](figures/garchx_lrt_pvalues.png)

| Bank | GARCH-X Log-Likelihood | Baseline Log-Likelihood | LRT p-value | Interpretation |
| --- | ---: | ---: | ---: | --- |
| BMO | -3612.38 | -3615.87 | 0.3220 | No strong evidence that GARCH-X improves the baseline |
| BNS | -3490.59 | -3496.82 | 0.0522 | Borderline evidence for GARCH-X |
| CM | -3507.37 | -3515.61 | 0.0114 | GARCH-X improves the baseline |
| RY | -3317.35 | -3322.36 | 0.1234 | No strong evidence that GARCH-X improves the baseline |
| TD | -3534.36 | -3545.25 | 0.0013 | GARCH-X improves the baseline |

The likelihood ratio tests suggest that interest-rate variables improve volatility modeling most clearly for **CM** and **TD**, with borderline evidence for **BNS**.

## Figures

![Adjusted close prices](figures/adjusted_close_prices.png)

![Estimated conditional volatility](figures/garchx_conditional_volatility.png)

![Volatility persistence comparison](figures/volatility_persistence_comparison.png)

![Standardized residual QQ plots](figures/garchx_standardized_residual_qq.png)

## Figure Interpretation

- `adjusted_close_prices.png`: shows the long-run movement in adjusted share prices for the five Canadian banks.
- `garchx_lrt_pvalues.png`: compares likelihood ratio test p-values. Values below 0.05 indicate stronger evidence that GARCH-X improves on the baseline GARCH model.
- `garchx_conditional_volatility.png`: shows estimated conditional volatility over time. The large spike around 2020 reflects market stress during the COVID-19 shock.
- `volatility_persistence_comparison.png`: compares `alpha + beta` persistence between the baseline and GARCH-X models. Lower persistence in GARCH-X suggests that some volatility dynamics are explained by the added interest-rate variables.
- `garchx_standardized_residual_qq.png`: compares standardized residuals with the fitted Student-t distribution to assess tail behavior.

## Repository Structure

```text
.
├── data/
│   └── canadian_banks_complete_dataset.csv
├── figures/
│   ├── adjusted_close_prices.png
│   ├── garchx_lrt_pvalues.png
│   ├── garchx_conditional_volatility.png
│   ├── volatility_persistence_comparison.png
│   └── garchx_standardized_residual_qq.png
├── notebooks/
│   └── canadian_banks_garch_volatility_analysis.ipynb
├── results/
│   ├── analysis_output.txt
│   └── model_comparison.csv
├── src/
│   ├── garch_volatility_analysis.py
│   └── generate_portfolio_outputs.py
└── requirements.txt
```

## Reproducibility

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Generate the portfolio figures and summary table:

```powershell
python src\generate_portfolio_outputs.py
```

The full notebook workflow includes numerical Hessian standard-error estimation, which can take a long time. The main likelihood results are saved in `results/model_comparison.csv`, and the full console output from the model run is saved in `results/analysis_output.txt`.

## Skills Demonstrated

- Financial time series analysis
- Volatility modeling
- GARCH and GARCH-X models
- Maximum likelihood estimation
- Likelihood ratio testing
- Residual diagnostics
- Python, pandas, NumPy, SciPy, statsmodels, matplotlib
