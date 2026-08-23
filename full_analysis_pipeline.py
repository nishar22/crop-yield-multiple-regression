import pandas as pd
import numpy as np

df = pd.read_csv('/mnt/user-data/uploads/yield_df.csv', index_col=0)
print("Raw shape:", df.shape)

# Drop exact duplicate rows (data entry artifact)
before = df.shape[0]
df = df.drop_duplicates()
print(f"Dropped {before - df.shape[0]} exact duplicate rows -> {df.shape[0]}")

# Collapse remaining (Area, Item, Year) duplicates by averaging avg_temp
# (yield, rainfall, pesticides are constant within group; only avg_temp varies
#  due to a merge artifact with the temperature source table)
agg = df.groupby(['Area','Item','Year'], as_index=False).agg({
    'hg/ha_yield':'first',
    'average_rain_fall_mm_per_year':'first',
    'pesticides_tonnes':'first',
    'avg_temp':'mean'
})
print("After collapsing merge-duplicate temps:", agg.shape)

df = agg.rename(columns={
    'hg/ha_yield':'yield',
    'average_rain_fall_mm_per_year':'rainfall',
    'pesticides_tonnes':'pesticides',
    'avg_temp':'temp'
})

print(df.describe())
print(df['Area'].nunique(), 'countries;', df['Item'].nunique(), 'crops;', df.Year.min(),'-',df.Year.max())
df.to_csv('clean_yield.csv', index=False)
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
df = pd.read_csv('clean_yield.csv')

fig, axes = plt.subplots(2,2, figsize=(12,9))
sns.histplot(df['yield'], bins=60, ax=axes[0,0], color='#2c7fb8')
axes[0,0].set_title('Yield (hg/ha)')
sns.histplot(np.log1p(df['yield']), bins=60, ax=axes[0,1], color='#2c7fb8')
axes[0,1].set_title('log(1+Yield)')
sns.histplot(df['rainfall'], bins=60, ax=axes[1,0], color='#41ab5d')
axes[1,0].set_title('Avg rainfall (mm/yr)')
sns.histplot(df['temp'], bins=60, ax=axes[1,1], color='#e6550d')
axes[1,1].set_title('Avg temperature (C)')
plt.tight_layout()
plt.savefig('figures/dist_yield_climate.png', dpi=130)
plt.close()

fig, axes = plt.subplots(1,2, figsize=(12,4.5))
sns.histplot(df['pesticides'], bins=60, ax=axes[0], color='#756bb1')
axes[0].set_title('Pesticides (tonnes)')
sns.histplot(np.log1p(df['pesticides']), bins=60, ax=axes[1], color='#756bb1')
axes[1].set_title('log(1+Pesticides)')
plt.tight_layout()
plt.savefig('figures/dist_pesticides.png', dpi=130)
plt.close()

# yield by crop boxplot
plt.figure(figsize=(11,5))
order = df.groupby('Item')['yield'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='Item', y='yield', order=order, showfliers=False, palette='viridis')
plt.xticks(rotation=30, ha='right')
plt.ylabel('Yield (hg/ha)')
plt.title('Yield distribution by crop type')
plt.tight_layout()
plt.savefig('figures/yield_by_crop.png', dpi=130)
plt.close()

# top/bottom countries by median yield
med_country = df.groupby('Area')['yield'].median().sort_values(ascending=False)
plt.figure(figsize=(10,6))
top15 = med_country.head(15)
sns.barplot(x=top15.values, y=top15.index, palette='crest')
plt.xlabel('Median yield (hg/ha)')
plt.title('Top 15 countries by median crop yield')
plt.tight_layout()
plt.savefig('figures/top_countries_yield.png', dpi=130)
plt.close()

print("skew yield:", df['yield'].skew(), " skew log yield:", np.log1p(df['yield']).skew())
print(df.groupby('Item')['yield'].median().sort_values(ascending=False))
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv('clean_yield.csv')
df['log_yield'] = np.log(df['yield'])
df['log_pesticides'] = np.log1p(df['pesticides'])

num_cols = ['log_yield','rainfall','temp','log_pesticides','Year']
corr = df[num_cols].corr(method='pearson')
print(corr)

# p-values for pearson correlations with log_yield
for c in ['rainfall','temp','log_pesticides','Year']:
    r,p = stats.pearsonr(df['log_yield'], df[c])
    print(f"log_yield vs {c}: r={r:.4f}, p={p:.4g}")

plt.figure(figsize=(6.5,5.5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True)
plt.title('Correlation matrix (numeric variables)')
plt.tight_layout()
plt.savefig('figures/corr_heatmap.png', dpi=130)
plt.close()

corr.to_csv('corr_matrix.csv')
df.to_csv('clean_yield_logged.csv', index=False)
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv('clean_yield_logged.csv')

# Baseline pooled OLS (no fixed effects) - naive model
m0 = smf.ols('log_yield ~ rainfall + temp + log_pesticides', data=df).fit()
print("="*70, "\nMODEL 0: Naive pooled OLS (no controls)\n", "="*70)
print(m0.summary())

with open('model0_summary.txt','w') as f:
    f.write(m0.summary().as_text())
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv('clean_yield_logged.csv')

# Model 1: + crop fixed effects
m1 = smf.ols('log_yield ~ rainfall + temp + log_pesticides + C(Item)', data=df).fit()

# Model 2: + country and crop fixed effects (two-way FE)
m2 = smf.ols('log_yield ~ rainfall + temp + log_pesticides + C(Item) + C(Area)', data=df).fit()

print("MODEL 1 (crop FE) R2:", m1.rsquared, "Adj R2:", m1.rsquared_adj)
print("MODEL 2 (country+crop FE) R2:", m2.rsquared, "Adj R2:", m2.rsquared_adj)

print(m1.summary().tables[1])
print("--- key coefs model 2 ---")
print(m2.params[['rainfall','temp','log_pesticides']])
print(m2.pvalues[['rainfall','temp','log_pesticides']])
print(m2.conf_int().loc[['rainfall','temp','log_pesticides']])

with open('model1_summary.txt','w') as f:
    f.write(m1.summary().as_text())
with open('model2_summary.txt','w') as f:
    f.write(m2.summary().as_text())

import pickle
with open('models.pkl','wb') as f:
    pickle.dump({'m0_data':None}, f)
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import jarque_bera, durbin_watson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.stats as stats

df = pd.read_csv('clean_yield_logged.csv')

m2 = smf.ols('log_yield ~ rainfall + temp + log_pesticides + C(Item) + C(Area)', data=df).fit()

# ---- VIF on the core continuous regressors (using a design without full FE collinearity issues) ----
X_core = df[['rainfall','temp','log_pesticides']].copy()
X_core = sm.add_constant(X_core)
vif = pd.DataFrame()
vif['variable'] = X_core.columns
vif['VIF'] = [variance_inflation_factor(X_core.values, i) for i in range(X_core.shape[1])]
print("VIF (core continuous predictors):\n", vif)

# ---- Heteroskedasticity ----
bp_test = het_breuschpagan(m2.resid, m2.model.exog)
print("\nBreusch-Pagan: LM stat=%.3f, p=%.4g | F stat=%.3f, p=%.4g" % bp_test)

# White's test can be heavy with many dummies -> use a reduced design (core vars + squares/cross) 
X_white = df[['rainfall','temp','log_pesticides']].copy()
X_white = sm.add_constant(X_white)
white_test = het_white(m2.resid, X_white)
print("White (reduced regressors): LM stat=%.3f, p=%.4g | F stat=%.3f, p=%.4g" % white_test)

# ---- Normality ----
jb_stat, jb_p, skew, kurt = jarque_bera(m2.resid)
print(f"\nJarque-Bera: stat={jb_stat:.3f}, p={jb_p:.4g}, skew={skew:.3f}, kurtosis={kurt:.3f}")

# ---- Autocorrelation ----
dw = durbin_watson(m2.resid)
print("Durbin-Watson (Model 2, FE):", dw)

dw0 = durbin_watson(smf.ols('log_yield ~ rainfall + temp + log_pesticides', data=df).fit().resid)
print("Durbin-Watson (Model 0, naive):", dw0)

# ---- Q-Q plot & resid vs fitted ----
fig, axes = plt.subplots(1,2, figsize=(11,4.5))
stats.probplot(m2.resid, dist='norm', plot=axes[0])
axes[0].set_title('Q-Q plot of residuals (Model 2)')
axes[1].scatter(m2.fittedvalues, m2.resid, s=5, alpha=0.3, color='#2c7fb8')
axes[1].axhline(0, color='red', lw=1)
axes[1].set_xlabel('Fitted values'); axes[1].set_ylabel('Residuals')
axes[1].set_title('Residuals vs Fitted (Model 2)')
plt.tight_layout()
plt.savefig('figures/diagnostics_qq_resid.png', dpi=130)
plt.close()

vif.to_csv('vif_table.csv', index=False)
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv('clean_yield_logged.csv')
df['temp2'] = df['temp']**2

# Model 3: quadratic temperature term, with full FE
m3 = smf.ols('log_yield ~ rainfall + temp + temp2 + log_pesticides + C(Item) + C(Area)', data=df).fit()
print("MODEL 3 (quadratic temp + FE) R2:", m3.rsquared, "Adj R2:", m3.rsquared_adj)
print(m3.params[['rainfall','temp','temp2','log_pesticides']])
print(m3.pvalues[['rainfall','temp','temp2','log_pesticides']])

# turning point of the quadratic (vertex) -- yield-maximizing temperature
b1 = m3.params['temp']; b2 = m3.params['temp2']
vertex = -b1/(2*b2)
print("Vertex (temp at which marginal effect =0):", vertex, " (shape:", "inverted U" if b2<0 else "U-shaped", ")")

# F-test: is temp2 jointly significant / improve fit vs Model2?
m2 = smf.ols('log_yield ~ rainfall + temp + log_pesticides + C(Item) + C(Area)', data=df).fit()
f_test = m3.compare_f_test(m2)
print("F-test (Model2 vs Model3, adding temp^2):", f_test)

# Model 4: add interaction rainfall x temp, and pesticides x Item (does pesticide effect differ by crop?)
m4 = smf.ols('log_yield ~ rainfall + temp + temp2 + log_pesticides + rainfall:temp + C(Item) + C(Area)', data=df).fit()
print("\nMODEL 4 (+ rainfall x temp interaction) R2:", m4.rsquared, "Adj R2:", m4.rsquared_adj)
print(m4.params[['rainfall','temp','temp2','log_pesticides','rainfall:temp']])
print(m4.pvalues[['rainfall','temp','temp2','log_pesticides','rainfall:temp']])

f_test2 = m4.compare_f_test(m3)
print("F-test (Model3 vs Model4, adding rainfall:temp):", f_test2)

with open('model3_summary.txt','w') as f:
    f.write(m3.summary().as_text())
with open('model4_summary.txt','w') as f:
    f.write(m4.summary().as_text())

df.to_csv('clean_yield_logged.csv', index=False)
import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv('clean_yield_logged.csv')

# quadratic temp with only crop FE (no country FE) - more between-country temp variation retained
m1q = smf.ols('log_yield ~ rainfall + temp + temp2 + log_pesticides + C(Item)', data=df).fit()
print(m1q.params[['temp','temp2']])
print(m1q.pvalues[['temp','temp2']])
b1,b2 = m1q.params['temp'], m1q.params['temp2']
print("vertex:", -b1/(2*b2))
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv('clean_yield_logged.csv')

formula2 = 'log_yield ~ rainfall + temp + log_pesticides + C(Item) + C(Area)'
m2 = smf.ols(formula2, data=df).fit()                       # classical (nonrobust) SE
m2_hc3 = smf.ols(formula2, data=df).fit(cov_type='HC3')      # heteroskedasticity-robust
m2_cl  = smf.ols(formula2, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['Area']})   # cluster by country
df['panel'] = df['Area'] + "_" + df['Item']
m2_cl2 = smf.ols(formula2, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['panel']})  # cluster by country-crop panel

rows = []
for name, mod in [('Classical (i.i.d.)', m2), ('HC3 robust', m2_hc3),
                   ('Cluster by country', m2_cl), ('Cluster by country-crop panel', m2_cl2)]:
    for var in ['rainfall','temp','log_pesticides']:
        rows.append({
            'SE type': name, 'variable': var,
            'coef': mod.params[var], 'se': mod.bse[var],
            't': mod.tvalues[var], 'p': mod.pvalues[var],
            'ci_low': mod.conf_int().loc[var,0], 'ci_high': mod.conf_int().loc[var,1]
        })
comp = pd.DataFrame(rows)
pd.set_option('display.width',200)
print(comp.to_string(index=False))
comp.to_csv('se_comparison.csv', index=False)

# F-test: joint significance of all country dummies (are country effects jointly significant?)
m_nocountry = smf.ols('log_yield ~ rainfall + temp + log_pesticides + C(Item)', data=df).fit()
f_country = m2.compare_f_test(m_nocountry)
print("\nF-test: joint significance of country fixed effects:", f_country)

m_nocrop = smf.ols('log_yield ~ rainfall + temp + log_pesticides + C(Area)', data=df).fit()
f_crop = m2.compare_f_test(m_nocrop)
print("F-test: joint significance of crop fixed effects:", f_crop)

# overall F-test of the model (already in summary) - joint sig of rainfall,temp,pesticides
import statsmodels.stats.api as sms
hyp = 'rainfall = 0, temp = 0, log_pesticides = 0'
f_joint = m2.f_test(hyp)
print("\nJoint F-test H0: rainfall=temp=pesticides=0 (within FE model):", f_joint)
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv('clean_yield_logged.csv')
formula2 = 'log_yield ~ rainfall + temp + log_pesticides + C(Item) + C(Area)'

train = df[df.Year <= 2009]
test = df[df.Year > 2009]
# drop test rows with unseen country categories (e.g., Sudan appears only post-2009 split)
seen_areas = set(train['Area'].unique())
test = test[test['Area'].isin(seen_areas)]
print("Train:", train.shape, " Test (after filtering unseen countries):", test.shape)

m_train = smf.ols(formula2, data=train).fit()
pred = m_train.predict(test)
r2_oos = r2_score(test['log_yield'], pred)
rmse_oos = np.sqrt(mean_squared_error(test['log_yield'], pred))
print(f"Out-of-sample (2010-2013 holdout): R2={r2_oos:.4f}, RMSE(log)={rmse_oos:.4f}")
print("In-sample train R2:", m_train.rsquared)

from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2s, rmses = [], []
df_reset = df.reset_index(drop=True)
for tr_idx, te_idx in kf.split(df_reset):
    tr, te = df_reset.loc[tr_idx], df_reset.loc[te_idx]
    seen = set(tr['Area'].unique())
    te = te[te['Area'].isin(seen)]
    mod = smf.ols(formula2, data=tr).fit()
    p = mod.predict(te)
    mask = ~p.isna()
    r2s.append(r2_score(te['log_yield'][mask], p[mask]))
    rmses.append(np.sqrt(mean_squared_error(te['log_yield'][mask], p[mask])))
print(f"5-fold CV: mean R2={np.mean(r2s):.4f} (+/-{np.std(r2s):.4f}), mean RMSE={np.mean(rmses):.4f}")
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

df = pd.read_csv('clean_yield_logged.csv')

specs = {
    'M0: Naive pooled (no controls)': 'log_yield ~ rainfall + temp + log_pesticides',
    'M1: + Crop FE': 'log_yield ~ rainfall + temp + log_pesticides + C(Item)',
    'M2: + Country FE (two-way FE)': 'log_yield ~ rainfall + temp + log_pesticides + C(Item) + C(Area)',
    'M3: + Quadratic temp': 'log_yield ~ rainfall + temp + temp2 + log_pesticides + C(Item) + C(Area)',
}

rows = []
for name, f in specs.items():
    mod = smf.ols(f, data=df).fit()
    rows.append({
        'Model': name, 'N': int(mod.nobs), 'k (params)': int(mod.df_model)+1,
        'R2': round(mod.rsquared,4), 'Adj R2': round(mod.rsquared_adj,4),
        'AIC': round(mod.aic,1), 'BIC': round(mod.bic,1),
        'F-stat': round(mod.fvalue,1), 'F p-value': mod.f_pvalue
    })
comp = pd.DataFrame(rows)
print(comp.to_string(index=False))
comp.to_csv('model_comparison.csv', index=False)
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

comp = pd.read_csv('se_comparison.csv')
vars_order = ['rainfall','temp','log_pesticides']
se_types = ['Classical (i.i.d.)','HC3 robust','Cluster by country','Cluster by country-crop panel']
labels = {'rainfall':'Rainfall','temp':'Temperature','log_pesticides':'log(Pesticides)'}

fig, axes = plt.subplots(1,3, figsize=(13,4.2))
colors = ['#999999','#4292c6','#41ab5d','#e6550d']
for i,v in enumerate(vars_order):
    ax = axes[i]
    sub = comp[comp.variable==v]
    for j, se in enumerate(se_types):
        row = sub[sub['SE type']==se].iloc[0]
        ax.errorbar(j, row['coef'], yerr=[[row['coef']-row['ci_low']],[row['ci_high']-row['coef']]],
                    fmt='o', capsize=5, color=colors[j], markersize=8)
    ax.axhline(0, color='black', lw=0.8, linestyle='--')
    ax.set_xticks(range(len(se_types)))
    ax.set_xticklabels(['Classical','HC3','Cluster\n(country)','Cluster\n(panel)'], fontsize=8)
    ax.set_title(labels[v])
plt.suptitle('Coefficient estimates & 95% CIs under different SE assumptions\n(Two-way Fixed-Effects Model)', y=1.03)
plt.tight_layout()
plt.savefig('figures/coef_se_comparison.png', dpi=130, bbox_inches='tight')
plt.close()

# model comparison R2 bar chart
mc = pd.read_csv('model_comparison.csv')
fig, ax = plt.subplots(figsize=(8,4.5))
ax.bar(mc['Model'], mc['Adj R2'], color=['#bdbdbd','#6baed6','#3182bd','#08519c'])
ax.set_ylabel('Adjusted R²')
ax.set_xticklabels(mc['Model'], rotation=20, ha='right', fontsize=8)
ax.set_title('Explained variance by model specification')
for i,v in enumerate(mc['Adj R2']):
    ax.text(i, v+0.01, f"{v:.3f}", ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('figures/r2_by_model.png', dpi=130)
plt.close()
print("done")
