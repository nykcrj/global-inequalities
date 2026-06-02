#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ======================================================================
# Imports
# ======================================================================
import sys
import os
import copy

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

from matplotlib.ticker import PercentFormatter

import shap
import xgboost as xgb
from sklearn.model_selection import KFold, cross_val_predict

# ======================================================================

from parameters import *

SEED = 1

np.random.seed(SEED)

os.makedirs('./tables', exist_ok=True)

# ======================================================================
# Helper function to format station IDs
# ======================================================================
def correct_station_id(x):
	if isinstance(x, int):
		return '{0:011d}'.format(x)
	else:
		try:
			return '{0:011d}'.format(int(x))
		except:
			return str(x)

# ======================================================================
# Read country land area for station density
# ======================================================================
df_area = pd.read_csv(os.path.join(DATAPATH, 'countries_landarea.csv'), sep=';')
iso2area = dict(
	zip(df_area['iso3'].values, df_area['Land area (sq. km)'].values)
)

# ======================================================================
# Read accuracy data (corr_d01) per country
# ======================================================================
datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df_acc = pd.read_csv(os.path.join(DATAPATH, datafile))
df_acc = df_acc.replace([-np.inf, np.inf], np.nan)

# ======================================================================
# Read station counts (1985–2020), filter, compute density
# ======================================================================
df = pd.read_csv(os.path.join(DATAPATH, 'stations_1985-2020_nobs.csv'))
df = df.loc[df['year'].between(2011, 2020), :]
df = df.loc[
	(df['slp_utc12'] > 0.0) |
	(df['slp_utc00'] > 0.0),
	:
]
df['nobs'] = (df['slp_utc12'] + df['slp_utc00']) / 2.0
df = df.loc[df['nobs'] > 0.0, :]

## add country to each station
dfc = pd.read_csv(os.path.join(DATAPATH, 'stations_1985-2020_countries.csv')).drop(columns=['lat', 'lon'])

df = df.merge(dfc, on=['station_id', 'year'], how='left')
df = df.sort_values(by=['station_id', 'year'], ascending=True)
df = df.groupby(['iso3', 'station_id']).last().reset_index()
df = df.groupby('iso3')['station_id'].nunique().reset_index()

df['density_stations'] = df['station_id'].apply(lambda x: x) / df['iso3'].apply(lambda x: iso2area.get(x, np.nan))
df['density_stations'] = df['density_stations'] * 1e4

df = df.merge(df_acc, on=['iso3'], how='inner')

# ======================================================================
# Read radiosonde counts (2011–2020), compute density
# ======================================================================
df_rs = pd.read_csv(os.path.join(DATAPATH, 'radiosondes_1985-2020_nobs.csv'))
df_rs = df_rs.loc[df_rs['year'].between(2011, 2020), :]
df_rs = df_rs.loc[df_rs['nobs'] > 0.0, :]
df_rs = df_rs.groupby('iso3')['radiosonde_id'].nunique().reset_index()

df_rs['density_radiosondes'] = (
	df_rs['radiosonde_id'] /
	df_rs['iso3'].apply(lambda x: iso2area.get(x, np.nan))
)
df_rs['density_radiosondes'] = df_rs['density_radiosondes'] * 1e4

# ======================================================================
# Fill missing densities with zero and merge into main dataframe
# ======================================================================
df['density_stations'] = df['density_stations'].fillna(0.0)
df_rs['density_radiosondes'] = df_rs['density_radiosondes'].fillna(0.0)

df = df.merge(
	df_rs[['iso3', 'density_radiosondes']],
	on='iso3',
	how='left'
)
df['density_radiosondes'] = df['density_radiosondes'].fillna(0.0)

df = df.dropna(subset=['density_stations', 'density_radiosondes', 'corr_d01'])
df['tropic'] = (df['lat'].abs() <= 23.5).astype(float)
df = df.sort_values('iso3').reset_index(drop=True)

# ======================================================================
# Define function to train XGBoost + compute SHAP-based shares
# ======================================================================
def tree(dfr):
	geography_cols    = ['lat', 'lon', 'tropic']
	station_cols      = ['density_stations']
	radiosonde_cols   = ['density_radiosondes']

	X = dfr[geography_cols + station_cols + radiosonde_cols]
	y = dfr['corr_d01']

	model = xgb.XGBRegressor(
		n_estimators=1000,
		max_depth=10,
		learning_rate=0.05,
		subsample=0.8,
		colsample_bytree=0.8,
		objective='reg:squarederror',
		random_state=SEED,
		n_jobs=1
	).fit(X, y)

	cv = KFold(5, shuffle=True, random_state=SEED)
	y_hat = cross_val_predict(model, X, y, cv=cv, n_jobs=1)
	r2 = 1 - ((y - y_hat)**2).sum() / ((y - y.mean())**2).sum()

	explainer  = shap.Explainer(model, X)
	shap_vals  = explainer(X, check_additivity=False).values  # shape: (n_samples, n_features)
	shap_df    = pd.DataFrame(shap_vals, columns=X.columns)

	station_imp     = shap_df[station_cols].abs().sum(axis=1).mean()
	radiosonde_imp  = shap_df[radiosonde_cols].abs().sum(axis=1).mean()
	geography_imp   = shap_df[geography_cols].abs().sum(axis=1).mean()
	total_imp       = station_imp + radiosonde_imp + geography_imp

	share_station    = r2 * station_imp     / total_imp
	share_radiosonde = r2 * radiosonde_imp  / total_imp
	share_geography  = r2 * geography_imp   / total_imp
	share_other      = 1 - r2

	return share_station, share_radiosonde, share_geography, share_other

def tree_predict(dfr, explanatory, dfX):

	X = dfr[explanatory]
	y = dfr['corr_d01']

	model = xgb.XGBRegressor(
		n_estimators=1000,
		max_depth=10,
		learning_rate=0.05,
		subsample=0.8,
		colsample_bytree=0.8,
		objective='reg:squarederror',
		random_state=SEED,
		n_jobs=1
	).fit(X, y)

	predictions = model.predict(dfX[explanatory])

	return predictions

# ======================================================================
# Compute shares globally, in tropics, and extra-tropics
# ======================================================================
x1 = tree(df)
x2 = tree(df.loc[df['tropic'] == 1.0, :])
x3 = tree(df.loc[df['tropic'] == 0.0, :])

labels = ['Global', 'Tropics', 'Extra-tropics']
shares = [x1, x2, x3]

station_pct    = [s[0] * 100 for s in shares]
radiosonde_pct = [s[1] * 100 for s in shares]
geography_pct  = [s[2] * 100 for s in shares]
other_pct      = [s[3] * 100 for s in shares]

x = [0.0, 1.2, 2.2]

# ======================================================================
# Create stacked‐bar figure
# ======================================================================
fig, ax = plt.subplots(figsize=(4, 4))

# 1) Station density
ax.bar(
	x,
	station_pct,
	label='Station density',
	color='#08306bff'
)

# 2) Radiosonde density
ax.bar(
	x,
	radiosonde_pct,
	bottom=station_pct,
	label='Radiosonde density',
	color='#D40000'
)

# 3) Geography (latitude & longitude)
ax.bar(
	x,
	geography_pct,
	bottom=[d + r for d, r in zip(station_pct, radiosonde_pct)],
	label='Longitude & Latitude',
	color='#989898'
)

# 4) Unexplained / Other factors
ax.bar(
	x,
	other_pct,
	bottom=[d + r + g for d, r, g in zip(station_pct, radiosonde_pct, geography_pct)],
	label='Other factors',
	color='#767676'
)

# ======================================================================
# Annotate % on each segment
# ======================================================================
for idx, (s, r, g, o) in enumerate(zip(station_pct, radiosonde_pct, geography_pct, other_pct)):
	# Station density (s)
	ax.text(
		x[idx],
		s / 2,
		f'{s:.1f}%',
		ha='center',
		va='center',
		color='white',
		fontsize=10
	)

	# Radiosonde density (r)
	ax.text(
		x[idx],
		s + r / 2,
		f'{r:.1f}%',
		ha='center',
		va='center',
		color='white',
		fontsize=10
	)

	# Geography (g)
	ax.text(
		x[idx],
		s + r + g / 2,
		f'{g:.1f}%',
		ha='center',
		va='center',
		color='white',
		fontsize=10
	)

	# Other factors (o)
	ax.text(
		x[idx],
		s + r + g + o / 2,
		f'{o:.1f}%',
		ha='center',
		va='center',
		color='white',
		fontsize=10
	)

# ======================================================================
# Cosmetics: set ticks, labels, legend, and despine
# ======================================================================
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 100)
ax.set_ylabel('Explained variation of forecast accuracy')
ax.yaxis.set_major_formatter(PercentFormatter())

handles, lbls = ax.get_legend_handles_labels()
ax.legend(
	handles[::-1],
	lbls[::-1],
	loc='upper left',
	bbox_to_anchor=(1.02, 1.02),
	frameon=True, 
	ncols=2,
)

sns.despine(ax=ax, offset=1.0, right=True, top=True)

# ======================================================================
# Save figure
# ======================================================================
os.makedirs('./figures', exist_ok=True)
fig.savefig(
	'./figures/bars_variance_decomposition.pdf',
	bbox_inches='tight',
	transparent=True
)

ax.legend(
	handles[::-1],
	lbls[::-1],
	loc='upper left',
	bbox_to_anchor=(1.02, 1.02),
	frameon=True, 
	ncols=1,
)

fig.savefig(
	'./figures/bars_variance_decomposition.png',
	bbox_inches='tight',
	transparent=True,
	dpi=300
)

# ======================================================================
# Additional imports for robustness models
# ======================================================================
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# ======================================================================
# General function: fit model, CV R², SHAP-based share decomposition
# ======================================================================
def compute_shares_robust(dfr, model_type='xgb'):
    geography_cols  = ['lat', 'lon', 'tropic']
    station_cols    = ['density_stations']
    radiosonde_cols = ['density_radiosondes']

    X = dfr[geography_cols + station_cols + radiosonde_cols].copy()
    y = dfr['corr_d01'].values
    cv = KFold(5, shuffle=True, random_state=SEED)

    if model_type == 'xgb':
        model = xgb.XGBRegressor(
            n_estimators=1000, max_depth=10,
            learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, objective='reg:squarederror',
            random_state=SEED,
            n_jobs=1
        )
        y_hat = cross_val_predict(model, X, y, cv=cv, n_jobs=1)
        model.fit(X, y)
        explainer = shap.Explainer(model, X)
        shap_vals = explainer(X, check_additivity=False).values
        shap_df   = pd.DataFrame(shap_vals, columns=geography_cols + station_cols + radiosonde_cols)

        station_imp    = shap_df[station_cols].abs().sum(axis=1).mean()
        radiosonde_imp = shap_df[radiosonde_cols].abs().sum(axis=1).mean()
        geography_imp  = shap_df[geography_cols].abs().sum(axis=1).mean()

    elif model_type == 'linear':
        X['density_stations_x_tropic']    = X['density_stations']    * X['tropic']
        X['density_radiosondes_x_tropic'] = X['density_radiosondes'] * X['tropic']

        station_cols_i    = ['density_stations',    'density_stations_x_tropic']
        radiosonde_cols_i = ['density_radiosondes', 'density_radiosondes_x_tropic']
        all_cols_i = geography_cols + station_cols_i + radiosonde_cols_i

        model = LinearRegression()
        y_hat = cross_val_predict(model, X[all_cols_i], y, cv=cv, n_jobs=1)
        model.fit(X[all_cols_i], y)
        explainer = shap.LinearExplainer(model, X[all_cols_i])
        shap_vals = explainer(X[all_cols_i]).values
        shap_df   = pd.DataFrame(shap_vals, columns=all_cols_i)

        station_imp    = shap_df[station_cols_i].abs().sum(axis=1).mean()
        radiosonde_imp = shap_df[radiosonde_cols_i].abs().sum(axis=1).mean()
        geography_imp  = shap_df[geography_cols].abs().sum(axis=1).mean()

    elif model_type == 'rf':
        model = RandomForestRegressor(
            n_estimators=500, max_depth=10,
            n_jobs=1, random_state=SEED,
        )
        y_hat = cross_val_predict(model, X, y, cv=cv, n_jobs=1)
        model.fit(X, y)
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X)
        shap_df   = pd.DataFrame(shap_vals, columns=geography_cols + station_cols + radiosonde_cols)

        station_imp    = shap_df[station_cols].abs().sum(axis=1).mean()
        radiosonde_imp = shap_df[radiosonde_cols].abs().sum(axis=1).mean()
        geography_imp  = shap_df[geography_cols].abs().sum(axis=1).mean()

    r2         = 1 - ((y - y_hat)**2).sum() / ((y - y.mean())**2).sum()
    total_imp  = station_imp + radiosonde_imp + geography_imp

    share_station    = r2 * station_imp    / total_imp
    share_radiosonde = r2 * radiosonde_imp / total_imp
    share_geography  = r2 * geography_imp  / total_imp
    share_other      = 1 - r2

    return share_station, share_radiosonde, share_geography, share_other

# ======================================================================
# Compute shares across model specifications (global only)
# ======================================================================
robust_models = [
    ('xgb',    'XGBoost'),
    ('linear','OLS'),
    ('rf', 'Random\nForest'),
]

robust_shares = {label: compute_shares_robust(df, mtype) for mtype, label in robust_models}

rob_labels      = list(robust_shares.keys())
rob_station_pct = [robust_shares[l][0] * 100 for l in rob_labels]
rob_radio_pct   = [robust_shares[l][1] * 100 for l in rob_labels]
rob_geo_pct     = [robust_shares[l][2] * 100 for l in rob_labels]
rob_other_pct   = [robust_shares[l][3] * 100 for l in rob_labels]

x_rob = np.arange(len(rob_labels)) * 1.2
# ======================================================================
# Helper: nudge overlapping label positions apart within a bar
# ======================================================================
def nudge_labels(positions, min_gap=3.0):
    pos = list(positions)
    for _ in range(200):
        changed = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                mid        = (pos[i] + pos[i - 1]) / 2.0
                pos[i - 1] = mid - min_gap / 2.0
                pos[i]     = mid + min_gap / 2.0
                changed    = True
        if not changed:
            break
    return pos

# ======================================================================
# Robustness figure
# ======================================================================
## figure S14

fig_rob, ax_rob = plt.subplots(figsize=(6, 4))

ax_rob.bar(x_rob, rob_station_pct,
           label='Station density', color='#08306bff')
ax_rob.bar(x_rob, rob_radio_pct,
           bottom=rob_station_pct,
           label='Radiosonde density', color='#D40000')
ax_rob.bar(x_rob, rob_geo_pct,
           bottom=[s + r for s, r in zip(rob_station_pct, rob_radio_pct)],
           label='Longitude & Latitude', color='#989898')
ax_rob.bar(x_rob, rob_other_pct,
           bottom=[s + r + g for s, r, g in zip(rob_station_pct, rob_radio_pct, rob_geo_pct)],
           label='Other factors', color='#767676')

# Segment labels: (S) for stations, (R) for radiosondes
seg_suffixes = ['(S)', '(R)', '', '']

for idx, (s, r, g, o) in enumerate(zip(rob_station_pct, rob_radio_pct, rob_geo_pct, rob_other_pct)):
    vals  = [s, r, g, o]
    bases = [0, s, s + r, s + r + g]

    # Natural midpoint positions
    natural = [b + v / 2.0 for b, v in zip(bases, vals)]

    # Nudge to avoid overlaps
    adjusted = nudge_labels(natural, min_gap=4.0)

    for seg_i, (val, nat_y, adj_y, suffix) in enumerate(zip(vals, natural, adjusted, seg_suffixes)):
        label = f'{val:.1f}%{suffix}'
        ax_rob.annotate(
            label,
            xy=(x_rob[idx], nat_y),       # arrow tip at true midpoint
            xytext=(x_rob[idx], adj_y),    # text at nudged position
            ha='center', va='center',
            color='white', fontsize=8,
            arrowprops=dict(
                arrowstyle='-',
                color='white',
                lw=0.6,
            ) if abs(adj_y - nat_y) > 0.5 else None,
        )

ax_rob.set_xticks(x_rob)
ax_rob.set_xticklabels(rob_labels, fontsize=8)
ax_rob.set_ylim(0, 100)
ax_rob.set_ylabel('Explained variation of forecast accuracy')
ax_rob.yaxis.set_major_formatter(PercentFormatter())

handles_rob, lbls_rob = ax_rob.get_legend_handles_labels()
ax_rob.legend(
    handles_rob[::-1], lbls_rob[::-1],
    loc='upper left',
    bbox_to_anchor=(1.02, 1.02),
    frameon=True,
    ncols=1,
)

sns.despine(ax=ax_rob, offset=1.0, right=True, top=True)

# ======================================================================
# Save robustness figure
# ======================================================================
fig_rob.savefig(
    './figures/bars_variance_decomposition_robustness.pdf',
    bbox_inches='tight',
    transparent=True
)
fig_rob.savefig(
    './figures/bars_variance_decomposition_robustness.png',
    bbox_inches='tight',
    transparent=True,
    dpi=300
)

# ======================================================================
# predictions
# ======================================================================
## table S4

geography_cols    = ['lat', 'lon', 'tropic']
station_cols      = ['density_stations']
radiosonde_cols   = ['density_radiosondes']

explanatory_all = geography_cols + station_cols + radiosonde_cols

units = ['LUX', 'QAT', 'CAN', 'GRL']
unit_reference = 'QAT'

variables_fix = station_cols + radiosonde_cols
dfX = df.copy()
for var in variables_fix:
	dfX.loc[dfX['iso3'].isin(units), var] = dfX.loc[dfX['iso3'] == unit_reference, var] 
df['y_hat'] = tree_predict(df, explanatory_all, dfX)

cols = ['iso3', 'corr_d01', 'y_hat']

dfs = df.loc[df['iso3'].isin(units), cols].set_index('iso3').loc[units, :].reset_index().loc[:, cols]
dfs.columns = ['Country', 'Actual ACC', 'Predicted ACC']

dfs['Actual ACC 2'] = (dfs['Actual ACC'] - dfs.loc[dfs['Country'] == unit_reference, 'Actual ACC'].values[0])
dfs['Predicted ACC 2'] = (dfs['Predicted ACC'] - dfs.loc[dfs['Country'] == unit_reference, 'Predicted ACC'].values[0])

tablepath = './tables'
tablefile = 'table_predictions_QAT.tex'
dfs.to_latex(buf=os.path.join(tablepath, tablefile), index=False, encoding='utf-8', float_format="%.2f", escape=True, column_format='l'+'r'*(dfs.shape[1]-1), na_rep='')


## ======================================================================
## table S3

geography_cols    = ['lat', 'lon', 'tropic']
station_cols      = ['density_stations']
radiosonde_cols   = ['density_radiosondes']

explanatory_all = geography_cols + station_cols + radiosonde_cols

units = ['MOZ', 'BDI', 'LBR']
unit_reference = 'BDI'

variables_fix = station_cols + radiosonde_cols
dfX = df.copy()
for var in variables_fix:
	dfX.loc[dfX['iso3'].isin(units), var] = dfX.loc[dfX['iso3'] == unit_reference, var] 
df['y_hat'] = tree_predict(df, explanatory_all, dfX)

cols = ['iso3', 'corr_d01', 'y_hat']

dfs = df.loc[df['iso3'].isin(units), cols].set_index('iso3').loc[units, :].reset_index().loc[:, cols]
dfs.columns = ['Country', 'Actual ACC', 'Predicted ACC']
#dfs.loc[dfs['']]

dfs['Actual ACC 2'] = (dfs['Actual ACC'] - dfs.loc[dfs['Country'] == unit_reference, 'Actual ACC'].values[0])
dfs['Predicted ACC 2'] = (dfs['Predicted ACC'] - dfs.loc[dfs['Country'] == unit_reference, 'Predicted ACC'].values[0])

tablepath = './tables'
tablefile = 'table_predictions_BDI.tex'
dfs.to_latex(buf=os.path.join(tablepath, tablefile), index=False, encoding='utf-8', float_format="%.2f", escape=True, column_format='l'+'r'*(dfs.shape[1]-1), na_rep='')

