# Auto-extracted from notebooks/canadian_banks_garch_volatility_analysis.ipynb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %% Cell 1
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, chi2
import warnings
warnings.filterwarnings('ignore')

# ── Load your dataset ──────────────────────────────────────────────────────
DATA_PATH = PROJECT_ROOT / 'data' / 'canadian_banks_complete_dataset.csv'

df = pd.read_csv(DATA_PATH, parse_dates=['Date'])
banks = ['BMO', 'BNS', 'CM', 'RY', 'TD']

# ── Prepare per-bank data ──────────────────────────────────────────────────
bank_data = {}

for bank in banks:
    d = df[df['Bank_Name'] == bank].copy().sort_values('Date').reset_index(drop=True)
    d['log_return']   = np.log(d['Adj Close'] / d['Adj Close'].shift(1))
    d['tbill']        = d['90-D-Tbill'] / 100
    d['goc10y']       = d['10_yr_GOC']  / 100
    d['sigma_tbill']  = d['tbill'].rolling(60).std()
    d['sigma_goc10y'] = d['goc10y'].rolling(60).std()
    d = d.dropna(subset=['log_return', 'sigma_tbill', 'sigma_goc10y']).reset_index(drop=True)
    bank_data[bank] = d
    print(f"{bank}: {len(d)} obs | mean return = {d['log_return'].mean()*100:.4f}% | "
          f"std = {d['log_return'].std()*100:.4f}%")

# %% Cell 2
# ── GARCH filters and likelihood functions (no numba required) ─────────────

def garch_x_filter(resid, vx, omega, alpha, beta_):
    """
    GARCH-X(1,1) variance filter.
    Computes h_t = omega + alpha*eps_{t-1}^2 + beta*h_{t-1} + vx_t
    where vx_t = d1*sigma_tbill_t + d2*sigma_goc10y_t (exog variance regressors).
    Returns the full array of conditional variances h_t.
    """
    n = len(resid)
    h = np.empty(n)
    h[0] = max(np.var(resid), 1e-8)   # initialise at unconditional variance
    for i in range(1, n):
        v = omega + alpha * resid[i-1]**2 + beta_ * h[i-1] + vx[i]
        h[i] = v if v > 1e-12 else 1e-12   # floor to avoid h<=0
    return h

def bench_filter(resid, omega, alpha, beta_):
    """
    Baseline GARCH(1,1) variance filter — no exogenous variables.
    h_t = omega + alpha*eps_{t-1}^2 + beta*h_{t-1}
    """
    n = len(resid)
    h = np.empty(n)
    h[0] = max(np.var(resid), 1e-8)
    for i in range(1, n):
        v = omega + alpha * resid[i-1]**2 + beta_ * h[i-1]
        h[i] = v if v > 1e-12 else 1e-12
    return h

def t_loglik(resid, h, nu):
    """
    Student-t log-likelihood.
    Given residuals eps_t and conditional variances h_t, computes:
      sum_t [ log Gamma((nu+1)/2) - log Gamma(nu/2)
              - 0.5*log(nu*pi) - 0.5*(nu+1)*log(1 + z_t^2/nu) - 0.5*log(h_t) ]
    where z_t = eps_t / sqrt(h_t) is the standardised residual.
    """
    z  = resid / np.sqrt(np.maximum(h, 1e-12))
    ll = (gammaln((nu + 1) / 2)
          - gammaln(nu / 2)
          - 0.5 * np.log(nu * np.pi)
          - 0.5 * (nu + 1) * np.log1p(z**2 / nu)
          - 0.5 * np.log(np.maximum(h, 1e-12)))
    return np.nansum(ll)

def garch_x_obj(params, y, Xm, Xv):
    """
    Negative log-likelihood for GARCH-X(1,1).
    params = [mu, b1, b2, b3, b4, omega, alpha, beta, d1, d2, nu]
    """
    mu, b1, b2, b3, b4, omega, alpha, beta_, d1, d2, nu = params
    if omega <= 0 or alpha < 0 or beta_ < 0 or (alpha + beta_) >= 0.9999 or nu < 2.01:
        return 1e9
    resid = y - mu - b1*Xm[:,0] - b2*Xm[:,1] - b3*Xm[:,2] - b4*Xm[:,3]
    vx    = d1*Xv[:,0] + d2*Xv[:,1]
    h     = garch_x_filter(resid, vx, omega, alpha, beta_)
    return -t_loglik(resid, h, nu)

def bench_obj(params, y):
    """
    Negative log-likelihood for baseline GARCH(1,1)-t, constant mean.
    params = [mu, omega, alpha, beta, nu]
    """
    mu, omega, alpha, beta_, nu = params
    if omega <= 0 or alpha < 0 or beta_ < 0 or (alpha + beta_) >= 0.9999 or nu < 2.01:
        return 1e9
    resid = y - mu
    h     = bench_filter(resid, omega, alpha, beta_)
    return -t_loglik(resid, h, nu)

print("Cell 2 complete. All filter and likelihood functions defined.")
print("Parameter structure for GARCH-X:")
print("  Mean eq : r_t = mu + b1*tbill + b2*goc10y + b3*sig_tbill + b4*sig_goc10y + eps_t")
print("  Var  eq : h_t = omega + alpha*eps_{t-1}^2 + beta*h_{t-1} + d1*sig_tbill + d2*sig_goc10y")
print("  Errors  : eps_t = sigma_t * z_t,   z_t ~ t(nu)")

# %% Cell 3
def numerical_hessian_se(obj_func, params, args, eps=1e-5):
    """
    Computes standard errors at the MLE optimum via the numerical Hessian.

    The Hessian of the negative log-likelihood evaluated at the optimum
    is the observed Fisher Information matrix. Its inverse is the
    asymptotic covariance matrix of the MLE estimator.

    SE_i = sqrt( [H^{-1}]_{ii} )

    Each second derivative is approximated by the 4-point formula:
    H_ij = (f(p+ei+ej) - f(p+ei-ej) - f(p-ei+ej) + f(p-ei-ej)) / (4*eps^2)
    """
    n = len(params)
    H = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            pp = params.copy(); pp[i] += eps; pp[j] += eps
            pm = params.copy(); pm[i] += eps; pm[j] -= eps
            mp = params.copy(); mp[i] -= eps; mp[j] += eps
            mm = params.copy(); mm[i] -= eps; mm[j] -= eps
            H[i, j] = (obj_func(pp, *args) - obj_func(pm, *args)
                       - obj_func(mp, *args) + obj_func(mm, *args)) / (4 * eps**2)
            H[j, i] = H[i, j]   # Hessian is symmetric

    try:
        cov = np.linalg.inv(H)
        se  = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        se = np.full(n, np.nan)   # singular Hessian — flag for inspection

    return se

print("Cell 3 complete. Numerical Hessian SE function defined.")

# %% Cell 4
import time

# ── Parameter labels ───────────────────────────────────────────────────────
labels_x = ['mu', 'b_tbill', 'b_goc10y', 'b_sig_tbill', 'b_sig_goc10y',
             'omega', 'alpha', 'beta', 'd_sig_tbill', 'd_sig_goc10y', 'nu']
labels_b = ['mu', 'omega', 'alpha', 'beta', 'nu']

# ── Starting values ────────────────────────────────────────────────────────
# These are the initial guesses the optimizer starts from.
# We start alpha+beta near 0.95 (typical for financial returns),
# omega small, nu=8 (moderate fat tails), all coefficients at 0.
p0_x = np.array([0.0,   # mu
                 0.0, 0.0, 0.0, 0.0,   # b1, b2, b3, b4
                 0.001, 0.05, 0.90,    # omega, alpha, beta
                 0.5, 0.5,             # d1, d2
                 8.0])                 # nu

# ── Parameter bounds ───────────────────────────────────────────────────────
# These enforce economic constraints during optimization:
#   omega > 0 (variance must be positive)
#   alpha >= 0, beta >= 0 (non-negative ARCH/GARCH effects)
#   alpha + beta < 1 (covariance stationarity)
#   nu > 2 (finite variance of t-distribution)
bounds_x = ([(-1,   1)]       # mu: mean return bounded ±1%
           + [(-8,  8)] * 4   # b1..b4: rate level and vol coefficients
           + [(1e-8, 0.5)]    # omega: small positive
           + [(1e-6, 0.49)]   # alpha: ARCH effect
           + [(0.01, 0.999)]  # beta: GARCH persistence
           + [(-20, 20)] * 2  # d1, d2: variance equation rate vol effects
           + [(2.1,  50)])    # nu: degrees of freedom

p0_b     = np.array([0.0, 0.001, 0.05, 0.90, 8.0])
bounds_b = [(-1,1), (1e-8,0.5), (1e-6,0.49), (0.01,0.999), (2.1,50)]

# ── Results storage ────────────────────────────────────────────────────────
garch_x_results = {}
bench_results   = {}
t_start = time.time()

for bank in banks:
    print(f"\n{'-'*60}")
    print(f"  Estimating: {bank}")
    print(f"{'-'*60}")
    d  = bank_data[bank]
    y  = d['log_return'].values * 100        # convert to percent for numerical stability
    Xm = d[['tbill','goc10y','sigma_tbill','sigma_goc10y']].values
    Xv = d[['sigma_tbill','sigma_goc10y']].values

    # --- GARCH-X(1,1) ---
    rx = minimize(garch_x_obj, p0_x, args=(y, Xm, Xv),
                  method='L-BFGS-B', bounds=bounds_x,
                  options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-8})
    se_x = numerical_hessian_se(garch_x_obj, rx.x, args=(y, Xm, Xv))
    garch_x_results[bank] = {'params': rx.x, 'se': se_x,
                              'loglik': -rx.fun, 'converged': rx.success,
                              'n': len(y)}

    # --- Baseline GARCH(1,1) ---
    rb = minimize(bench_obj, p0_b, args=(y,),
                  method='L-BFGS-B', bounds=bounds_b,
                  options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-8})
    se_b = numerical_hessian_se(bench_obj, rb.x, args=(y,))
    bench_results[bank] = {'params': rb.x, 'se': se_b,
                           'loglik': -rb.fun, 'converged': rb.success,
                           'n': len(y)}

    # --- Print summary ---
    p  = rx.x
    pb = rb.x
    lrt_stat = 2 * (garch_x_results[bank]['loglik'] - bench_results[bank]['loglik'])
    lrt_pval = 1 - chi2.cdf(lrt_stat, df=6)

    print(f"  GARCH-X  | conv={rx.success} | LL={-rx.fun:.3f} | "
          f"alpha={p[6]:.4f} | beta={p[7]:.4f} | "
          f"alpha+beta={p[6]+p[7]:.4f} | nu={p[10]:.2f}")
    print(f"  Baseline | conv={rb.success} | LL={-rb.fun:.3f} | "
          f"alpha={pb[2]:.4f} | beta={pb[3]:.4f} | "
          f"alpha+beta={pb[2]+pb[3]:.4f} | nu={pb[4]:.2f}")
    print(f"  LRT stat={lrt_stat:.3f} | p-value={lrt_pval:.4f}")

print(f"\n{'='*60}")
print(f"  All estimations complete. Total time: {time.time()-t_start:.1f}s")
print(f"{'='*60}")

# %% Cell 5
from scipy.stats import norm, chi2 as chi2_dist


def stars(tstat):
    """Significance stars based on two-sided normal approximation."""
    if np.isnan(tstat):
        return ''
    pval = 2 * (1 - norm.cdf(abs(tstat)))
    if pval < 0.01:
        return '***'
    elif pval < 0.05:
        return '**'
    elif pval < 0.10:
        return '*'
    else:
        return ''

# -- TABLE 1: GARCH-X(1,1) Estimation Results ---------------------------------
print("=" * 90)
print("TABLE 1 - GARCH-X(1,1) Estimation Results (Student-t errors)")
print("Sample: January 2015 - December 2025 | N approx. 2700 per bank")
print("=" * 90)

header = f"{'Parameter':<22}" + "".join(f"{b:>14}" for b in banks)
print(header)
print("-" * 90)

param_labels = [
    ('mu',          'mu (constant)'),
    ('b_tbill',     'b1 T-bill level'),
    ('b_goc10y',    'b2 GoC 10yr level'),
    ('b_sig_tbill', 'b3 sigma(T-bill)'),
    ('b_sig_goc10y','b4 sigma(GoC 10yr)'),
    ('omega',       'omega (ARCH intercept)'),
    ('alpha',       'alpha (ARCH term)'),
    ('beta',        'beta (GARCH term)'),
    ('d_sig_tbill', 'd1 sigma(T-bill)'),
    ('d_sig_goc10y','d2 sigma(GoC 10yr)'),
    ('nu',          'nu (degrees of freedom)'),
]

idx_map = {
    'mu': 0, 'b_tbill': 1, 'b_goc10y': 2, 'b_sig_tbill': 3, 'b_sig_goc10y': 4,
    'omega': 5, 'alpha': 6, 'beta': 7, 'd_sig_tbill': 8, 'd_sig_goc10y': 9, 'nu': 10
}

for key, label in param_labels:
    i = idx_map[key]
    row_coef = f"{label:<22}"
    row_se   = f"{'':22}"

    for bank in banks:
        p  = garch_x_results[bank]['params']
        se = garch_x_results[bank]['se']
        t  = p[i] / se[i] if se[i] > 0 else np.nan
        s  = stars(t)
        row_coef += f"{p[i]:>10.4f}{s:<4}"
        row_se   += f"{'('+f'{se[i]:.4f}'+')':>14}"

    print(row_coef)
    print(row_se)

print("-" * 90)

print(f"{'Persistence alpha+beta':<22}", end="")
for bank in banks:
    p = garch_x_results[bank]['params']
    print(f"{p[6]+p[7]:>14.4f}", end="")
print()

print(f"{'Log-Likelihood':<22}", end="")
for bank in banks:
    print(f"{garch_x_results[bank]['loglik']:>14.2f}", end="")
print()

n_params_x = 11
print(f"{'AIC':<22}", end="")
for bank in banks:
    ll = garch_x_results[bank]['loglik']
    aic = 2*n_params_x - 2*ll
    print(f"{aic:>14.2f}", end="")
print()

print(f"{'BIC':<22}", end="")
for bank in banks:
    ll = garch_x_results[bank]['loglik']
    n  = garch_x_results[bank]['n']
    bic = n_params_x * np.log(n) - 2*ll
    print(f"{bic:>14.2f}", end="")
print()

print("=" * 90)
print("Notes: Standard errors in parentheses. * p<0.10, ** p<0.05, *** p<0.01.")
print("       Significance based on asymptotic normal approximation of t-statistics.")

# %% Cell 6
# -- TABLE 2: Baseline GARCH(1,1) and LRT --------------------------------------
print()
print("=" * 90)
print("TABLE 2 - Baseline GARCH(1,1) vs GARCH-X(1,1): Likelihood Ratio Tests")
print("H0: Baseline GARCH(1,1) is adequate (b1=b2=b3=b4=d1=d2=0)")
print("=" * 90)

print(f"{'':24}" + "".join(f"{b:>14}" for b in banks))
print("-" * 90)

# Baseline parameter indices: [mu, omega, alpha, beta, nu]
def print_baseline_row(label, idx=None, show_stars=True):
    row_c = f"{label:<24}"
    row_s = f"{'':24}"
    for bank in banks:
        p  = bench_results[bank]['params']
        se = bench_results[bank]['se']
        if idx is None:
            val = p[2] + p[3]
            row_c += f"{val:>14.4f}"
            row_s += f"{'':>14}"
        else:
            t = p[idx] / se[idx] if se[idx] > 0 else np.nan
            s = stars(t) if show_stars else ''
            row_c += f"{p[idx]:>10.4f}{s:<4}"
            row_s += f"{'('+f'{se[idx]:.4f}'+')':>14}"
    print(row_c)
    if idx is not None:
        print(row_s)

print_baseline_row('omega (ARCH intercept)', idx=1)
print_baseline_row('alpha (ARCH term)',      idx=2)
print_baseline_row('beta (GARCH term)',      idx=3)
print_baseline_row('Persistence alpha+beta', idx=None)
print_baseline_row('nu (df)',                idx=4, show_stars=False)

print("-" * 90)

print(f"{'Log-Lik Baseline':<24}", end="")
for bank in banks:
    print(f"{bench_results[bank]['loglik']:>14.2f}", end="")
print()

print(f"{'Log-Lik GARCH-X':<24}", end="")
for bank in banks:
    print(f"{garch_x_results[bank]['loglik']:>14.2f}", end="")
print()

n_params_b = 5
print(f"{'AIC Baseline':<24}", end="")
for bank in banks:
    ll = bench_results[bank]['loglik']
    aic = 2*n_params_b - 2*ll
    print(f"{aic:>14.2f}", end="")
print()

print(f"{'BIC Baseline':<24}", end="")
for bank in banks:
    ll = bench_results[bank]['loglik']
    n  = bench_results[bank]['n']
    bic = n_params_b * np.log(n) - 2*ll
    print(f"{bic:>14.2f}", end="")
print()

print(f"{'LRT statistic (df=6)':<24}", end="")
for bank in banks:
    lrt = 2 * (garch_x_results[bank]['loglik'] - bench_results[bank]['loglik'])
    print(f"{lrt:>14.3f}", end="")
print()

print(f"{'LRT p-value':<24}", end="")
for bank in banks:
    lrt = 2 * (garch_x_results[bank]['loglik'] - bench_results[bank]['loglik'])
    pv  = 1 - chi2_dist.cdf(lrt, df=6)
    print(f"{pv:>14.4f}", end="")
print()

print("=" * 90)
print("Notes: LRT ~ chi-square(6) under H0. df=6 for the six additional parameters in GARCH-X.")

# %% Cell 7
# -- Conditional volatility plots saved separately for each bank -----------------

plt.style.use('seaborn-v0_8-whitegrid')

colors = {'BMO': '#003366', 'BNS': '#CC0000', 'CM': '#8B0000',
          'RY': '#006400', 'TD': '#006080'}

for bank in banks:
    d = bank_data[bank]
    y = d['log_return'].values * 100
    Xm = d[['tbill', 'goc10y', 'sigma_tbill', 'sigma_goc10y']].values
    Xv = d[['sigma_tbill', 'sigma_goc10y']].values
    p = garch_x_results[bank]['params']
    mu, b1, b2, b3, b4, omega, alpha, beta_, d1, d2, nu = p

    resid = y - mu - b1 * Xm[:, 0] - b2 * Xm[:, 1] - b3 * Xm[:, 2] - b4 * Xm[:, 3]
    vx = d1 * Xv[:, 0] + d2 * Xv[:, 1]
    h = garch_x_filter(resid, vx, omega, alpha, beta_)
    cond_vol = np.sqrt(h)
    dates = pd.to_datetime(d['Date'])

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.fill_between(dates, 0, cond_vol, alpha=0.30, color=colors[bank])
    ax.plot(dates, cond_vol, color=colors[bank], linewidth=1.1, label=f'{bank} conditional volatility')

    for event_date, label in [
        ('2016-01-15', 'Oil/credit stress'),
        ('2020-03-16', 'COVID crash'),
        ('2022-03-16', 'BoC hike cycle')
    ]:
        ed = pd.to_datetime(event_date)
        if dates.min() <= ed <= dates.max():
            ax.axvline(ed, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
            ymax = ax.get_ylim()[1]
            ax.text(ed, ymax * 0.9, label, fontsize=8, color='gray', rotation=90, va='top', ha='right')

    ax.set_title(
        f'{bank} Estimated Conditional Volatility (GARCH-X)\n'
        f'alpha={alpha:.3f}, beta={beta_:.3f}, alpha+beta={alpha + beta_:.3f}, nu={nu:.2f}',
        fontsize=12,
        fontweight='bold'
    )
    ax.set_xlabel('Date')
    ax.set_ylabel('sigma_t (daily %)')
    ax.legend(loc='upper right')
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    filename = f'garch_x_conditional_volatility_{bank}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved {filename}")

# %% Cell 8
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_arch

# ── Compute standardized residuals for each bank ──────────────────────────
std_resids = {}   # z_t
std_resids2 = {}  # z_t^2

for bank in banks:
    d   = bank_data[bank]
    y   = d['log_return'].values * 100
    Xm  = d[['tbill','goc10y','sigma_tbill','sigma_goc10y']].values
    Xv  = d[['sigma_tbill','sigma_goc10y']].values
    p   = garch_x_results[bank]['params']
    mu, b1, b2, b3, b4, omega, alpha, beta_, d1, d2, nu = p

    resid = y - mu - b1*Xm[:,0] - b2*Xm[:,1] - b3*Xm[:,2] - b4*Xm[:,3]
    vx    = d1*Xv[:,0] + d2*Xv[:,1]
    h     = garch_x_filter(resid, vx, omega, alpha, beta_)
    z     = resid / np.sqrt(np.maximum(h, 1e-12))

    std_resids[bank]  = z
    std_resids2[bank] = z**2

# ── Diagnostic tests ──────────────────────────────────────────────────────
max_lag_lb = 20
lag_arch   = 10

print("="*90)
print("Residual Diagnostics for GARCH-X(1,1): Ljung–Box and ARCH LM Tests")
print("Null H₀: no remaining autocorrelation / no remaining ARCH effects")
print("="*90)
print(f"{'Bank':<6}{'LB(ε̂,20) p':>14}{'LB(ε̂²,20) p':>16}{'ARCH LM(10) p':>16}")
print("-"*90)

for bank in banks:
    z  = std_resids[bank]
    z2 = std_resids2[bank]

    # Ljung–Box on standardized residuals and squared residuals
    lb1 = sm.stats.acorr_ljungbox(z, lags=[max_lag_lb], return_df=True)['lb_pvalue'].iloc[0]
    lb2 = sm.stats.acorr_ljungbox(z2, lags=[max_lag_lb], return_df=True)['lb_pvalue'].iloc[0]

    # ARCH LM test on standardized residuals
    arch_test = het_arch(z, nlags=lag_arch)
    arch_p    = arch_test[1]  # p-value

    print(f"{bank:<6}{lb1:>14.4f}{lb2:>16.4f}{arch_p:>16.4f}")

print("-"*90)
print("Interpretation: p-values above 0.05 suggest the GARCH-X(1,1) has successfully")
print("removed most linear dependence and conditional heteroskedasticity from returns.")

# %% Cell 9
from scipy.stats import t as student_t, jarque_bera

# -- QQ-plots of standardized residuals saved separately for each bank ----------
for bank in banks:
    z = std_resids[bank]
    p = garch_x_results[bank]['params']
    nu = p[10]

    z_sorted = np.sort(z)
    n = len(z_sorted)
    probs = (np.arange(1, n + 1) - 0.5) / n
    q_theor = student_t.ppf(probs, df=nu)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(q_theor, z_sorted, s=8, alpha=0.6, label='Standardized residuals')

    q_min = min(q_theor.min(), z_sorted.min())
    q_max = max(q_theor.max(), z_sorted.max())
    ax.plot([q_min, q_max], [q_min, q_max], 'k--', linewidth=1, label='45-degree line')

    ax.set_title(f'{bank} QQ-Plot of Standardized Residuals vs t(df={nu:.2f})', fontsize=11, fontweight='bold')
    ax.set_xlabel('Theoretical t-quantiles', fontsize=10)
    ax.set_ylabel('Empirical residual quantiles', fontsize=10)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    filename = f'garch_x_residual_qqplot_{bank}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved {filename}")

# %% Cell 10
print("\nNormality diagnostics for standardized residuals (GARCH‑X):")
print(f"{'Bank':<6}{'Skew':>10}{'Kurtosis':>12}{'JB stat':>12}{'JB p‑value':>12}")
print('-'*52)

for bank in banks:
    z = std_resids[bank]
    s = pd.Series(z)
    skew = s.skew()
    kurt = s.kurtosis() + 3    # convert excess kurtosis to full kurtosis
    jb_stat, jb_p = jarque_bera(z)
    print(f"{bank:<6}{skew:>10.3f}{kurt:>12.3f}{jb_stat:>12.2f}{jb_p:>12.4f}")
