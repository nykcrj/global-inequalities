#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import copy
import string

import numpy as np
import pandas as pd

import geopandas as gpd

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

import statsmodels.api as sm

## =============================== ##

from parameters import *
COLORS_INCOME = [COLOR1, COLOR8, COLOR5, COLOR7]
income2color = dict(zip(['High', 'Upper middle', 'Lower middle', 'Low'], COLORS_INCOME[::-1]))
income2marker = dict(zip(['High', 'Upper middle', 'Lower middle', 'Low'],['o', '^', 's', '*']))

## =============================== ##

def linear_fit_predictions(dataframe, variable_y, variables_x, weights=None):
	formula = '{0:s} ~ {1:s}'.format(variable_y, ' + '.join(variables_x))
	if weights == None:
		res = sm.OLS.from_formula(formula=formula, data=dataframe).fit(missing='drop').get_robustcov_results()
	else:
		w = dataframe[weights] if isinstance(weights, str) else weights
		res = sm.WLS.from_formula(formula, data=dataframe, weights=w, missing='drop').fit(missing='drop').get_robustcov_results()
	pred = res.get_prediction(dataframe).summary_frame(alpha=0.05)
	pred.loc[:, variables_x] = dataframe.loc[:, variables_x].values
	dx = res.summary2(float_format="%.5f").tables[1].iloc[:, [0, 1, 3]]
	return pred, dx

from scipy.stats import norm, t

def get_stars(coef, se, p=None, mode=1, df=None):
	"""
	Return significance stars for a coefficient given its standard error.
	If df is provided, use Student’s t; otherwise, assume normal.
	Mode 0: *** p<0.001, ** p<0.01, * p<0.05
	Mode 1: *** p<0.01, ** p<0.05, * p<0.1
	"""
	if p == None:
		# compute test statistic
		t_stat = coef / se
		# two‐sided p‐value
		if df is not None:
			p = 2 * (1 - t.cdf(abs(t_stat), df))
		else:
			p = 2 * (1 - norm.cdf(abs(t_stat)))
	# assign stars
	if mode == 0:
		if p < 0.001:
			return '$^{***}$'
		elif p < 0.01:
			return '$^{**}$'
		elif p < 0.05:
			return '$^{*}$'
		else:
			return ''
	else:
		if p < 0.01:
			return '$^{***}$'
		elif p < 0.05:
			return '$^{**}$'
		elif p < 0.1:
			return '$^{*}$'
		else:
			return ''

## =============================== ##
## auxiliary data

datafile = "countries.shp"
gdf_countries = gpd.read_file(os.path.join(DATAPATH, datafile))
gdf_countries = gdf_countries.loc[:, ['iso3', 'geometry']]

## ============================================================== ##

# aggregated from stations
dfa = pd.read_csv(os.path.join(DATAPATH, 'data_countries_unweighted_ecmwf_2011-2020_t2m_utc12.csv'))

# aggregated from stations via a hexagonal mesh using population weights
dfw = pd.read_csv(os.path.join(DATAPATH, 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'))

## ============================================================== ##
## figure 1 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_d01'

dfr = dfw.loc[dfw.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

colors = COLORS_INCOME

fig, ax = plt.subplots(figsize=(5,4))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, income2marker[dfr.loc[iso, 'income_group_2020']], markersize=5., color=income2color[dfr.loc[iso, 'income_group_2020']])
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:3.2f} x'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.']), lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('Forecast accuracy \n(correlation of anomalies)')
sns.despine(ax=ax, offset=1., right=True, top=True)
ax.set_ylim(0., 1.0)
fig.savefig('./figures/scatter_coloured_{0:s}_{1:s}_dots_oneplot.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)
fig.savefig('./figures/scatter_coloured_{0:s}_{1:s}_dots_oneplot.png'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ===========
## figure 1 c

colors = COLORS_INCOME[::-1]

markers = ['o', '^', 's', '*']
fig, ax = plt.subplots(figsize=(3,4))
for i, income_group in enumerate(dfr['income_group_2020'].unique()[::-1]):
	x = [1, 2, 3, 4, 5, 6, 7]
	y = dfr.loc[dfr['income_group_2020'] == income_group, ['corr_d{0:02d}'.format(d) for d in x]].median(axis=0).values
	ax.plot(x, y, '-', marker=markers[i], color=colors[i], label=income_group, markersize=5)
ax.set_ylabel('Forecast accuracy\n (correlation of anomalies)')
ax.set_xlabel('Forecast horizon\n(days ahead)')
ax.legend(fontsize='medium', ncols=1, markerscale=1.0, handlelength=3, title='Income group', alignment='left', loc='lower left')
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.set_xticks(x)
ax.set_ylim(0., 1.0)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/lines_incomegroup_wide.pdf', bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure 1 a

gdf = gdf_countries.merge(dfr, on='iso3', how='left')

VARIABLE = 'corr_d01'

cmap = plt.cm.Greens
bounds = np.arange(0.2, 1.1, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.94, 0.16, 0.03, 0.68])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='min', orientation='vertical')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure 2 a

datadict = {\
	'Main specification': 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv',
	'Without population weights': 'data_countries_unweighted_ecmwf_2011-2020_t2m_utc12.csv',
	'Only stations with continuous reporting 1985-2020': 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12_subset.csv',
	'More stringent outlier detection': 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12_subset_T3.csv',
	'Model analysis instead of station observations':  'data_countries_weighted_ecmwf_2011-2020_t2m_utc12_subset.csv',
	'GFS instead of ECMWF': 'data_countries_weighted_gfs_2011-2020_t2m_utc12_subset.csv',
	'Precipitation instead of temperature': 'data_countries_weighted_ecmwf_2011-2020_tp_daysum_subset.csv',
	'Pressure instead of temperature': 'data_countries_weighted_ecmwf_2011-2020_sp_utc12_subset.csv',
	'Seasonal forecast of temperature 6 months ahead': 'data_countries_weighted_ecmwf_seasonal_2011-2020_t2m.csv',
}

letters = list(string.ascii_uppercase)

fig, ax = plt.subplots(figsize=(10,3))
labels = []
xticks = []
x = 0.

colors = ['#00441bff'] * 6 + ['#3f007dff'] * 3

for i, label in enumerate(datadict.keys()):

	datafile = datadict[label]

	df = pd.read_csv(os.path.join(DATAPATH, datafile))
	df = df.replace([-np.inf, np.inf], np.nan)

	if 'Regional' in label:
		xvariable = 'log_gdp_pc_2015'
	else:
		xvariable = 'log_gdp_pc_2011_2020'

	if '3 days ahead' in label:
		yvariable = 'corr_d03'
	elif 'Model analysis' in label:
		yvariable = 'corr_analysis_d01'	
	elif 'Seasonal' in label:
		yvariable = 'corr_m6'
	else:
		yvariable = 'corr_d01'

	print(label, xvariable, yvariable)

	dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
	dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')
	pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
	normalisation = 1. / dfr[yvariable].std() * dfr[xvariable].std()
	y = dx.loc[xvariable, 'Coef.'] * normalisation
	y_error = dx.loc[xvariable, 'Std.Err.'] * 1.96 * normalisation
	stars = get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|'])

	ax.bar(x, height=y, color=colors[i], alpha=0.7)
	ax.errorbar(x, y, yerr=y_error, color='black', capsize=2., lw=1.)
	#ax.annotate(text='{0:s}{1:3.2f}'.format(stars, y), xy=(x, y+y_error+0.05),
	#		ha='center', xycoords='data', size='small', rotation=90.)
	xticks.append(x)
	labels.append('{0:s}'.format(letters[i]))

	x = x + 1.
	if x == 6:
		x = x + 1.

ax.set_xticks(xticks)
ax.set_xticklabels(labels, rotation=90)
ax.plot([np.min(xticks) - 1., np.max(xticks) + 1.], [0., 0.], 'k-', lw=1.)
ax.set_ylim(-0.4, 0.8)
ax.set_ylabel('Normalised regression coefficient\n Forecast accuracy ~ GDP per capita')
sns.despine(ax=ax, offset=1., right=True, top=True)
fig.savefig('./figures/bars_robustness_vertical.pdf', bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure 2 b

colors = COLORS_INCOME[::-1]

datafile = 'data_countries_weighted_ecmwf_2011-2020_tp_daysum_subset.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))
xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_d01'
dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

gdf = gdf_countries.merge(dfr, on='iso3', how='left')

VARIABLE = 'corr_d01'

cmap = plt.cm.Purples
#bounds = np.arange(0., 0.8, 0.1)
bounds = np.arange(0., 0.7+0.1, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.2, 0.05, 0.6, 0.05])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='both', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_tp_horizontal.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ===========
## figure 2 c

markers = ['o', '^', 's', '*']
fig, ax = plt.subplots(figsize=(2,4))
for i, income_group in enumerate(dfr['income_group_2020'].unique()[::-1]):
	x = [1, 2, 3, 4, 5, 6, 7]
	y = dfr.loc[dfr['income_group_2020'] == income_group, ['corr_d{0:02d}'.format(d) for d in x]].median(axis=0).values
	ax.plot(x, y, '-', marker=markers[i], color=colors[i], label=income_group, markersize=5)
ax.set_ylabel('Forecast accuracy\n (correlation of anomalies)')
ax.set_xlabel('Forecast horizon\n(days ahead)')
ax.legend(fontsize='small', ncols=1, markerscale=0.5, handlelength=3, title='Income group', alignment='left', loc='lower left')
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.set_xticks(x)
#ax.set_ylim(-0.1, 0.35)
ax.set_ylim(-0.2, 0.5)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
#ax.set_title('Precipitation', weight='bold', size='small')
ax.yaxis.set_label_position("right")
fig.savefig('./figures/lines_incomegroup_tp.pdf', bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S2 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'corr_analysis_d01'

cmap = plt.cm.Greens
bounds = np.arange(0.7, 1.0, 0.05)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.2f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='min', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus model analysis', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ===========
## figure S2 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_analysis_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')
dfr[yvariable] = dfr[yvariable].abs()

fig, ax = plt.subplots(figsize=(2,3))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)

ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S3 a

datafile = 'data_countries_weighted_gfs_2011-2020_t2m_utc12_subset.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'corr_d01'

cmap = plt.cm.Greens
bounds = np.arange(0.2, 1.1, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='min', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='GFS, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_gfs.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ===========
## figure S3 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')
dfr[yvariable] = dfr[yvariable].abs()

fig, ax = plt.subplots(figsize=(2,3))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}_gfs.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S4 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_sp_utc12_subset.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))
xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_d01'
dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

gdf = gdf_countries.merge(dfr, on='iso3', how='left')

VARIABLE = 'corr_d01'

cmap = plt.cm.Purples
bounds = np.arange(0.8, 1.025, 0.025)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.3f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='min', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.annotate(text='Forecast 1 day ahead versus station observations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_sp.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ===========
## figure S4 b

markers = ['o', '^', 's', '*']
fig, ax = plt.subplots(figsize=(2,3))
for i, income_group in enumerate(dfr['income_group_2020'].unique()[::-1]):
	x = [1, 2, 3, 4, 5, 6, 7]
	y = dfr.loc[dfr['income_group_2020'] == income_group, ['corr_d{0:02d}'.format(d) for d in x]].median(axis=0).values
	ax.plot(x, y, '-', marker=markers[i], color=colors[i], label=income_group, markersize=5)
ax.set_ylabel('Forecast accuracy\n (correlation of anomalies)')
ax.set_xlabel('Forecast horizon\n(days ahead)')
ax.legend(fontsize='small', ncols=1, markerscale=0.5, handlelength=3, title='Income group', alignment='left', loc='lower left')
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.set_xticks(x)
ax.set_ylim(0.5, 1.0)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
#ax.set_title('Surface pressure', weight='bold', size='small')
ax.yaxis.set_label_position("right")
fig.savefig('./figures/lines_incomegroup_sp.pdf', bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S5 a

datafile = 'data_countries_weighted_ecmwf_seasonal_2011-2020_t2m.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))
xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_m6'
dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

gdf = gdf_countries.merge(dfr, on='iso3', how='left')

VARIABLE = 'corr_m6'

cmap = plt.cm.Purples
bounds = np.arange(-0.3, 0.4, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='both', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.annotate(text='Forecast 6 months ahead versus station observations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_seasonal.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ===========
## figure S5 b

markers = ['o', '^', 's', '*']
fig, ax = plt.subplots(figsize=(2,3))
for i, income_group in enumerate(dfr['income_group_2020'].unique()[::-1]):
	x = [1, 2, 3, 4, 5, 6]
	y = dfr.loc[dfr['income_group_2020'] == income_group, ['corr_m{0:01d}'.format(d) for d in x]].median(axis=0).values
	ax.plot(x, y, '-', marker=markers[i], color=colors[i], label=income_group, markersize=5)
ax.set_ylabel('Forecast accuracy\n (correlation of anomalies)')
ax.set_xlabel('Forecast horizon\n(months ahead)')
ax.legend(fontsize='small', ncols=1, markerscale=0.5, handlelength=3, title='Income group', alignment='left', loc='lower left')
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.set_xticks(x)
ax.set_ylim(-0.04, 0.1)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
#ax.set_title('Seasonal forecast of t2m', weight='bold', size='small')
ax.yaxis.set_label_position("right")
fig.savefig('./figures/lines_incomegroup_seasonal.pdf', bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S6 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12_regions.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

xvariable = 'log_gdp_pc_2015'
yvariable = 'corr_d01'
weights = 'weight'

df['weight'] = df['weight'].fillna(1.)

dfr = df.loc[df.loc[:, [xvariable, yvariable, weights]].isnull().sum(axis=1) == 0, :]
dfr['color'] = '#9ebcda'
dfr.loc[dfr['iso3'].apply(lambda x: len(x) > 3), 'color'] = '#8856a7'
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

## ===========
## figure S6 b

fig, ax = plt.subplots(figsize=(3.5,4))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	c = dfr.loc[iso, 'color']
	ax.plot(x, y, 'o', color=c, markersize=2.)
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable], weights=weights)
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='k', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc 2015')
ax.set_ylabel('Forecast accuracy \n(correlation of anomalies)')
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=True, top=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}_regions.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}_regions.png'.format(xvariable, yvariable), bbox_inches='tight', transparent=True, dpi=300)

## ===========
## figure S6 c

dfs = dfr.copy()
dfs['symbol'] = 'o'
dfs['color'] = '#D3D3D3'
dfs['zorder'] = 1

dfs.loc[dfs.index.str.contains('USA'), 'color'] = 'r' 
dfs.loc[dfs.index.str.contains('USA'), 'symbol'] = 's'
dfs.loc[dfs.index.str.contains('USA'), 'zorder'] = 20
dfs.loc[dfs.index.str.contains('CAN'), 'color'] = 'b' 
dfs.loc[dfs.index.str.contains('CAN'), 'symbol'] = '^'
dfs.loc[dfs.index.str.contains('CAN'), 'zorder'] = 20
dfs.loc[dfs.index.str.contains('RUS'), 'color'] = 'g' 
dfs.loc[dfs.index.str.contains('RUS'), 'symbol'] = '>'
dfs.loc[dfs.index.str.contains('RUS'), 'zorder'] = 20

legend_1 = False
legend_2 = False
legend_3 = False
fig, ax = plt.subplots(figsize=(3.5,4))
for iso in dfs.index.values:
	x = dfs.loc[iso, xvariable]
	y = dfs.loc[iso, yvariable]
	c = dfs.loc[iso, 'color']
	symbol = dfs.loc[iso, 'symbol']
	z = dfs.loc[iso, 'zorder']
	ax.plot(x, y, symbol, color=c, markersize=2., zorder=z)
	if ('USA' in iso ) & (legend_1 == False):
		ax.plot(x, y, symbol, color=c, markersize=2., label='USA', zorder=z)
		legend_1 = True
	if ('CAN' in iso ) & (legend_2 == False):
		ax.plot(x, y, symbol, color=c, markersize=2., label='CAN', zorder=z)
		legend_2 = True	
	if ('RUS' in iso ) & (legend_3 == False):
		ax.plot(x, y, symbol, color=c, markersize=2., label='RUS', zorder=z)
		legend_3 = True	
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfs, yvariable, [xvariable], weights=weights)
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='k',# label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	#dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	#get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	#dx.loc[xvariable, 'Coef.'] / dfs[yvariable].std() * dfs[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc 2015')
ax.set_ylabel('Forecast accuracy \n(correlation of anomalies)')
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=True, top=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}_regions_countries.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}_regions_countries.png'.format(xvariable, yvariable), bbox_inches='tight', transparent=True, dpi=300)

## ============================================================== ##
## figure S7 a

df_hdi = pd.read_csv(os.path.join(DATAPATH, 'hdi_unep.csv'), sep=';').rename(columns={'Economy ISO3': 'iso3'})
df_hdi['hdi'] = df_hdi.loc[:, [str(c) for c in range(2011, 2020+1, 1)]].mean(axis=1)
df_hdi = df_hdi.loc[:, ['iso3', 'hdi']]

dfx = dfw.merge(df_hdi, on='iso3', how='outer')
dfx = dfx.dropna(subset=['iso3'])

xvariable = 'hdi'
yvariable = 'corr_d01'

dfr = dfx.loc[dfx.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

fig, ax = plt.subplots(figsize=(4,4))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'bo', markersize=1.)
	ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:3.2f} x'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.']), lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('Human Development Index')
ax.set_ylabel('Forecast accuracy \n(correlation of anomalies)')
sns.despine(ax=ax, offset=1., right=True, top=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}.png'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ===========
## figure S7 b

df_wealth = pd.read_csv(os.path.join(DATAPATH, 'wealth_worldbank.csv'), sep=';').rename(columns={'wb_code': 'iso3'})
df_wealth['totwealth'] = df_wealth['totwealth'].replace('..', np.nan).astype(float)
df_wealth = df_wealth.loc[df_wealth['year'].between(2011, 2020), :].groupby('iso3')['totwealth'].mean().reset_index()

dfx = dfw.merge(df_wealth, on='iso3', how='outer')
dfx = dfx.dropna(subset=['iso3'])

xvariable = 'totwealth'
yvariable = 'corr_d01'

dfr = dfx.loc[dfx.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')
dfr['totwealth'] = np.log(dfr['totwealth'])

fig, ax = plt.subplots(figsize=(4,4))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'bo', markersize=1.)
	ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:3.2f} x'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.']), lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log Total wealth')
ax.set_ylabel('Forecast accuracy \n(correlation of anomalies)')
sns.despine(ax=ax, offset=1., right=True, top=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)
fig.savefig('./figures/scatter_{0:s}_{1:s}.png'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S8 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'rmsess_d01'

cmap = plt.cm.Greens
bounds = np.arange(-0.2, 0.7, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='both', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(RMSE skill score)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure S8 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'rmsess_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

fig, ax = plt.subplots(figsize=(2,3.))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel("Forecast accuracy\n(RMSE skill score)")
ax.set_ylim([-0.8, 0.8])
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S8 (a - rainfall)

datafile = 'data_countries_weighted_ecmwf_2011-2020_tp_daysum_subset.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'rmsess_d01'

cmap = plt.cm.Greens
bounds = np.arange(-0.8, 0.3, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='both', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(RMSE skill score)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_tp.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure S8 (b - rainfall)

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'rmsess_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

fig, ax = plt.subplots(figsize=(2,3.))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel("Forecast accuracy\n(RMSE skill score)")
ax.set_ylim([-0.8, 0.2])
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}_tp.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S9 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'rpss_q5_d01'

cmap = plt.cm.Greens
bounds = np.arange(-0.4, 1.0, 0.2)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='both', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(RPSS)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure S9 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'rpss_q5_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

fig, ax = plt.subplots(figsize=(2,3.))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel("Forecast accuracy\n(RPSS)")
ax.set_ylim([-0.4, 0.8])
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S9 (a - rainfall)

datafile = 'data_countries_weighted_ecmwf_2011-2020_tp_daysum_subset.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'rpss_q5_d01'

cmap = plt.cm.Greens
bounds = np.arange(-1.0, 0.6, 0.2)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='both', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(RPSS)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_tp.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure S9 (b - rainfall)

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'rpss_q5_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

fig, ax = plt.subplots(figsize=(2,3.))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel("Forecast accuracy\n(RPSS)")
ax.set_ylim([-1.0, 0.4])
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}_tp.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)

## ============================================================== ##
## figure S10 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'bias_d01'
gdf[VARIABLE] = gdf[VARIABLE].abs()

cmap = plt.cm.Greens
bounds = np.arange(0., 6.5, 0.5)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Absolute value of mean bias", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure S10 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'bias_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')
dfr[yvariable] = dfr[yvariable].abs()

fig, ax = plt.subplots(figsize=(2,3.))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('Absolute value of mean bias')
ax.set_ylim([0., 6.])
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)


## ============================================================== ##
## figure R1 a

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df = pd.read_csv(os.path.join(DATAPATH, datafile))

gdf = gdf_countries.merge(df, on='iso3', how='left')

VARIABLE = 'corr_d01'

cmap = plt.cm.Greens
bounds = np.arange(0.2, 1.7, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(6,4))
ax2 = fig.add_axes([0.2, 0.18, 0.6, 0.03])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='min', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Forecast accuracy\n(correlation of anomalies)", size='medium')
ax.set_title(None)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#e7e7e7', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
ax.set_xticks([])
ax.set_yticks([])
ax.annotate(text='Forecast 1 day ahead versus stations', xy=(0.88, 0.08), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
ax.annotate(text='ECMWF, 2011-2020', xy=(0.88, 0.01), xycoords='axes fraction', ha='right', va='bottom', fontsize='medium')
fig.savefig('./figures/map_countries_{0:s}_R1.png'.format(VARIABLE), bbox_inches='tight', dpi=400)

## ============================================================== ##
## figure R1 b

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_d01'

dfr = df.loc[df.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

fig, ax = plt.subplots(figsize=(2,3.))
for iso in dfr.index.values:
	x = dfr.loc[iso, xvariable]
	y = dfr.loc[iso, yvariable]
	ax.plot(x, y, 'o', markersize=1., color='k')
	#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
p = dx.loc[xvariable, 'P>|t|']
ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
	get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
	dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
	lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel("Forecast accuracy\n(correlation of anomalies)")
ax.set_ylim([0.2, 1.0])
ax.legend(
	loc='lower center',          # put the anchor at the top edge
	bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
	ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
	frameon=True,               # optional: no legend box
	handletextpad=0.4,           # tweak spacing
	columnspacing=0.8
)
sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_{0:s}_{1:s}_R1.pdf'.format(xvariable, yvariable), bbox_inches='tight', transparent=True)


## ============================================================== ##
## figure R2

df = pd.read_csv(os.path.join(DATAPATH, 'data_countries_timeseries.csv'))
df = df.loc[df['iso3'] != '-99', :]
df['log_gdp_pc_2011_2020'] = np.log(df['gdp_pc_2011_2020'])

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'corr_d01'

for first_year in [1991, 2001, 2011]:
	last_year = first_year + 9

	dfr = df.loc[df['year'].between(first_year, last_year), ['iso3', xvariable, yvariable]].groupby('iso3').mean().reset_index()

	dfr = dfr.loc[dfr.loc[:, [xvariable, yvariable]].isnull().sum(axis=1) == 0, :]
	dfr = dfr.sort_values(by=[xvariable], ascending=True).set_index('iso3')

	fig, ax = plt.subplots(figsize=(4,3))
	for iso in dfr.index.values:
		x = dfr.loc[iso, xvariable]
		y = dfr.loc[iso, yvariable]
		ax.plot(x, y, 'o', markersize=1., color='k')
		#ax.annotate(text=iso, xy=(x, y), xycoords='data', ha='center', va='center')
	pred, dx = linear_fit_predictions(dfr, yvariable, [xvariable])
	p = dx.loc[xvariable, 'P>|t|']
	ax.plot(pred[xvariable], pred['mean'], '-', color='grey', label='{0:3.2f} + {1:4.3f} x \nStandardised coeff: {2:s}{3:3.2f}'.format(\
		dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.'],
		get_stars(dx.loc[xvariable, 'Coef.'], dx.loc[xvariable, 'Std.Err.'], dx.loc[xvariable, 'P>|t|']),
		dx.loc[xvariable, 'Coef.'] / dfr[yvariable].std() * dfr[xvariable].std()),
		lw=2.)
	ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='grey', alpha=0.3)
	ax.set_xlabel('log GDP pc PPP')
	ax.set_ylabel("Forecast accuracy\n(correlation of anomalies)")
	ax.set_ylim([0., 1.0])
	ax.legend(
		loc='lower center',          # put the anchor at the top edge
		bbox_to_anchor=(0.5, 1.02),  # (x-centre, a bit above the axes)
		ncol=3,                      # 1 row, 3 items per row   ← adjust to taste
		frameon=True,               # optional: no legend box
		handletextpad=0.4,           # tweak spacing
		columnspacing=0.8
	)
	sns.despine(ax=ax, offset=1., right=False, left=False, top=True)
	ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
					bottom=True, top=False, left=True, right=True)
	ax.yaxis.set_label_position("right")
	fig.savefig('./figures/scatter_{0:s}_{1:s}_{2:d}-{3:d}_R2.pdf'.format(xvariable, yvariable, first_year, last_year), bbox_inches='tight', transparent=True)
	fig.savefig('./figures/scatter_{0:s}_{1:s}_{2:d}-{3:d}_R2.png'.format(xvariable, yvariable, first_year, last_year), bbox_inches='tight', transparent=True)
