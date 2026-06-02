#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import copy

import numpy as np
import pandas as pd

import geopandas as gpd

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

## =============================== ##

from parameters import *
COLORS_INCOME = [COLOR1, COLOR8, COLOR5, COLOR7]
income2color = dict(zip(['High', 'Upper middle', 'Lower middle', 'Low'], COLORS_INCOME[::-1]))

os.makedirs('./tables', exist_ok=True)

## =============================== ##

dfg = pd.read_csv(os.path.join(DATAPATH, 'data_countries_timeseries.csv'))

## =============================== ##

cols = dfg.drop(columns='year').select_dtypes(include='number').columns
dfg2 = dfg.groupby(['year', 'income_group_2020'])[cols].median().reset_index()

## =============================== ##

colors = COLORS_INCOME
markers = ['o', '^', 's', '*']

## =============================== ##
## figure 3 a

windows = [
	(1986, 1995),
	(1991, 2000),
	(1996, 2005),
	(2001, 2010),
	(2006, 2015),
	(2011, 2020),
]
groups = ['High', 'Upper middle', 'Lower middle', 'Low']

fig, ax = plt.subplots(figsize=(8.5, 4))

y_by_group = {}
for i, group in enumerate(groups):
	x, y = [], []
	sub = dfg.loc[dfg['income_group_2020'] == group].copy()

	for start, end in windows:
		mask = sub['year'].between(start, end)
		x.append((start + end) / 2)
		y.append(sub.loc[mask, ['corr_d01', 'iso3']].groupby('iso3').mean().reset_index()['corr_d01'].mean())

	ax.plot(
		x, y, '-',
		color=income2color[group],
		marker=markers[i],
		markersize=5,
		label=group
	)
	y_by_group[group] = y
	print(group, y)

ax.set_xticks([(s + e) / 2 for s, e in windows])
ax.set_xticklabels([f'{s}-{e}' for s, e in windows])
ax.set_ylim(0.25, 0.68)
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.legend(
	fontsize='medium', ncols=1, markerscale=1.0, handlelength=2,
	title='Income group', title_fontsize='medium', alignment='left'
)
sns.despine(ax=ax, offset=1., right=True, top=True)

# High-low income gap at beginning and end of the time series
x_centres = np.array([(s + e) / 2 for s, e in windows])
y_high = np.array(y_by_group['High'])
y_low = np.array(y_by_group['Low'])

x_pad = 0.2 * (x_centres[1] - x_centres[0])
cap = 0.12 * (x_centres[1] - x_centres[0])

x_left = x_centres[0] - x_pad
x_right = x_centres[-1] + x_pad

ax.set_xlim(x_centres[0] - 6, x_centres[-1] + 1.4 * x_pad)

# Left gap annotation
ax.vlines(x_left, y_low[0], y_high[0], color='k', lw=1.0)
ax.hlines([y_low[0], y_high[0]], x_left - cap, x_left + cap, color='k', lw=1.0)

ax.text(
	x_left - 1.25 * cap,
	(y_low[0] + y_high[0]) / 2,
	f'Gap = {y_high[0] - y_low[0]:.2f}',
	ha='right',
	va='center',
	fontsize='medium',
	color='k'
)

# Right gap annotation
ax.vlines(x_right, y_low[-1], y_high[-1], color='k', lw=1.0)
ax.hlines([y_low[-1], y_high[-1]], x_right - cap, x_right + cap, color='k', lw=1.0)

ax.text(
	x_right + 1.25 * cap,
	(y_low[-1] + y_high[-1]) / 2,
	f'Gap = {y_high[-1] - y_low[-1]:.2f}',
	ha='left',
	va='center',
	fontsize='medium',
	color='k'
)

fig.savefig(
	'./figures/timeseries_incomegroups_10yr_windows_wide.pdf',
	bbox_inches='tight', transparent=True
)


## =============================== ##
## figure S11 a

def compute_window_series(df, group, windows, value_col='corr_d01', unit_col='iso3'):
	x, y = [], []
	sub = df.loc[df['income_group_2020'] == group].copy()

	for start, end in windows:
		mask = sub['year'].between(start, end)
		val = (
			sub.loc[mask, [value_col, unit_col]]
			.groupby(unit_col)
			.mean()
			.reset_index()[value_col]
			.mean()
		)
		x.append((start + end) / 2)
		y.append(val)

	return np.array(x), np.array(y)

def interpolate_x_at_y(x, y, y_target):
	"""
	Find x such that the piecewise linear curve (x, y) reaches y_target.
	Returns the first crossing from left to right.
	"""
	for i in range(len(x) - 1):
		y0, y1 = y[i], y[i + 1]
		x0, x1 = x[i], x[i + 1]

		if np.isnan(y0) or np.isnan(y1):
			continue

		if y0 == y1:
			if np.isclose(y_target, y0):
				return x0
			continue

		if (y0 <= y_target <= y1) or (y1 <= y_target <= y0):
			w = (y_target - y0) / (y1 - y0)
			return x0 + w * (x1 - x0)

	return np.nan

def compute_lags(x_high, y_high, x_low, y_low):
	x_high_at_low_y = []
	lag_years = []

	for yl, xl in zip(y_low, x_low):
		xh = interpolate_x_at_y(x_high, y_high, yl)
		x_high_at_low_y.append(xh)
		lag_years.append(xl - xh if not np.isnan(xh) else np.nan)

	return np.array(x_high_at_low_y), np.array(lag_years)

## figure with horizontal arrows

y_by_group = {}
x_common = None

for group in groups:
	x, y = compute_window_series(dfg, group, windows)
	y_by_group[group] = y
	if x_common is None:
		x_common = x

y_high = y_by_group['High']
y_low = y_by_group['Low']

x_high_at_low_y, lag_years = compute_lags(x_common, y_high, x_common, y_low)

window_labels = [f'{s}-{e}' for s, e in windows]

print('Window midpoints:', x_common)
print('High:', y_high)
print('Low:', y_low)
print('High reaches low-income accuracy at:', x_high_at_low_y)
print('Lag in years:', lag_years)

lag_table = pd.DataFrame({
	'window': window_labels,
	'x_low': x_common,
	'y_low': y_low,
	'x_high_same_accuracy': x_high_at_low_y,
	'lag_years': x_common - x_high_at_low_y
})

print(lag_table.round(3))

fig, ax = plt.subplots(figsize=(8.5, 4))

LINE_Z = 2
ARROW_Z = 20
LABEL_Z = 30

ax.plot(
	x_common, y_high, '-',
	color=income2color['High'],
	marker=markers[0],
	markersize=6,
	label='High income',
	zorder=LINE_Z
)

ax.plot(
	x_common, y_low, '-',
	color=income2color['Low'],
	marker=markers[-1],
	markersize=6,
	label='Low income',
	zorder=LINE_Z
)

label_offsets = [14, -16, 14, -16, 14, -16]

for i in range(len(x_common)):
	if np.isnan(x_high_at_low_y[i]):
		continue

	y_here = y_low[i]
	x0 = x_high_at_low_y[i]
	x1 = x_common[i]
	lag = x1 - x0

	arrow = ax.annotate(
		'',
		xy=(x1, y_here),
		xytext=(x0, y_here),
		arrowprops=dict(
			arrowstyle='<->',
			lw=1.3,
			color='black',
			shrinkA=2,
			shrinkB=2,
			mutation_scale=10
		),
		zorder=ARROW_Z,
		clip_on=False
	)

	arrow.set_zorder(ARROW_Z)
	if arrow.arrow_patch is not None:
		arrow.arrow_patch.set_zorder(ARROW_Z)
		arrow.arrow_patch.set_clip_on(False)

	label = ax.annotate(
		f'{lag:.1f} years',
		xy=(x1, y_here),
		xytext=(8, label_offsets[i]),
		textcoords='offset points',
		ha='left',
		va='center',
		fontsize='small',
		color='black',
		bbox=dict(
			boxstyle='round,pad=0.18',
			facecolor='white',
			edgecolor='none',
			alpha=0.95
		),
		zorder=LABEL_Z,
		clip_on=False
	)

	label.set_zorder(LABEL_Z)
	label.get_bbox_patch().set_zorder(LABEL_Z - 1)

ax.set_xticks(x_common)
ax.set_xticklabels(window_labels)

ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.set_xlabel('')

ymin = min(np.nanmin(y_high), np.nanmin(y_low)) - 0.03
ymax = max(np.nanmax(y_high), np.nanmax(y_low)) + 0.04

ax.set_ylim(ymin, ymax)
ax.set_xlim(x_common[0] - 3, x_common[-1] + 3)

legend = ax.legend(
	fontsize='medium',
	frameon=False,
	loc='upper left'
)
legend.set_zorder(5)

sns.despine(ax=ax, offset=1., right=True, top=True)

fig.savefig(
	'./figures/timeseries_high_low_horizontal_lags.pdf',
	bbox_inches='tight',
	transparent=True
)

## =============================== ##
## figure S12 a, b

# weigh all hexagons by population for each country, then one country = one vote
dfg['hemisphere'] = 'NH'
dfg.loc[dfg['lat'] < 0., 'hemisphere'] = 'SH'

dfg['tropics'] = False
dfg.loc[dfg['lat'].abs() < 23.5, 'tropics'] = True

colors = [COLOR2, COLOR4, COLOR6]

## =====

windows = [
	(1986, 1995),
	(1991, 2000),
	(1996, 2005),
	(2001, 2010),
	(2006, 2015),
	(2011, 2020),
]

for b, benchmark in enumerate(['', '_analysis']): 

	for region in ['all', 'tropics', 'extratropics']:

		if region == 'all':
			dfg_reg = dfg.copy()
		elif region == 'tropics':
			dfg_reg = dfg.loc[dfg['tropics'], :].copy()
		elif region == 'extratropics':
			dfg_reg = dfg.loc[~dfg['tropics'], :].copy()

		if benchmark == '':
			if region != 'all':
				continue
		if benchmark == '_analysis':
			if region != 'extratropics':
				continue

		fig, ax = plt.subplots(figsize=(4,4))

		for i, d in enumerate([1, 3]):
			col = 'corr{0:s}_d{1:02d}'.format(benchmark, d)

			x = []
			y = []
			for start, end in windows:
				x.append((start + end) / 2)

				mask = (dfg_reg['hemisphere'] == 'NH') & (dfg_reg['year'].between(start, end))
				sub = dfg_reg.loc[mask, ['iso3', col]].dropna()
				y.append(sub.groupby('iso3').mean()[col].mean() if sub.shape[0] > 0 else np.nan)

			ax.plot(x, y, '-', color=colors[0], marker=markers[i], markersize=3, label='NH, {0:d} days ahead'.format(d))

		for i, d in enumerate([1, 3]):
			col = 'corr{0:s}_d{1:02d}'.format(benchmark, d)

			x = []
			y = []
			for start, end in windows:
				x.append((start + end) / 2)

				mask = (dfg_reg['hemisphere'] == 'SH') & (dfg_reg['year'].between(start, end))
				sub = dfg_reg.loc[mask, ['iso3', col]].dropna()
				y.append(sub.groupby('iso3').mean()[col].mean() if sub.shape[0] > 0 else np.nan)

			ax.plot(x, y, '--', color=colors[1], marker=markers[i], markersize=3, label='SH, {0:d} days ahead'.format(d))

		ax.set_xticks([(s + e) / 2 for s, e in windows])
		ax.set_xticklabels([f'{s}-\n{e}' for s, e in windows])
		if benchmark == '':
			ax.set_ylim([0.25, 0.68])
		else:
			ax.set_ylim([0.6, 0.98])
		ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
		ax.legend(
			fontsize='small', ncols=1, markerscale=1., handlelength=3,
			title='Hemisphere', title_fontsize='small', alignment='left'
		)
		sns.despine(ax=ax, offset=1., right=True, top=True)

		fig.savefig(
			'./figures/timeseries_hemispheres_10yr_windows_{0:s}{1:s}.pdf'.format(region, benchmark),
			bbox_inches='tight', transparent=True
		)

## =============================== ##
## figure S11 b

periods = {
	'Early': windows[1],   # 1901-2000
	'Late': windows[-1],   # 2011-2020
}

group_order = ['All countries', 'High income', 'Low income']
group_colors = {
	'All countries': '0.7',
	'High income': income2color['High'],
	'Low income': income2color['Low'],
}

# collect country-level data
box_data = {}
all_vals = []

for period_name, (start, end) in periods.items():
	sub = dfg.loc[dfg['year'].between(start, end)].copy()

	df_box = (
		sub.groupby('iso3')
		.agg(
			corr_d01=('corr_d01', 'mean'),
			income_group_2020=('income_group_2020', 'first')
		)
		.reset_index()
	)

	box_data[('All countries', period_name)] = df_box['corr_d01'].dropna().values
	box_data[('High income', period_name)] = df_box.loc[
		df_box['income_group_2020'] == 'High', 'corr_d01'
	].dropna().values
	box_data[('Low income', period_name)] = df_box.loc[
		df_box['income_group_2020'] == 'Low', 'corr_d01'
	].dropna().values

	all_vals.extend([
		box_data[('All countries', period_name)],
		box_data[('High income', period_name)],
		box_data[('Low income', period_name)],
	])

# y-axis limits with generous padding
ymin = min(np.min(x) for x in all_vals if len(x) > 0)
ymax = max(np.max(x) for x in all_vals if len(x) > 0)
ypad = max(0.03, 0.08 * (ymax - ymin))

fig, ax = plt.subplots(figsize=(9, 3))

positions = [1, 2, 4, 5, 7, 8]
data = [
	box_data[('All countries', 'Early')],
	box_data[('All countries', 'Late')],
	box_data[('High income', 'Early')],
	box_data[('High income', 'Late')],
	box_data[('Low income', 'Early')],
	box_data[('Low income', 'Late')],
]
colors = [
	group_colors['All countries'],
	group_colors['All countries'],
	group_colors['High income'],
	group_colors['High income'],
	group_colors['Low income'],
	group_colors['Low income'],
]

bp = ax.boxplot(
	data,
	positions=positions,
	widths=0.65,
	patch_artist=True,
	showmeans=True,
	whis=(5, 95),
	showfliers=False,
	medianprops=dict(color='black', linewidth=1.4),
	meanprops=dict(
		marker='o',
		markerfacecolor='white',
		markeredgecolor='black',
		markersize=5
	),
	boxprops=dict(linewidth=1.1),
	whiskerprops=dict(linewidth=1.0),
	capprops=dict(linewidth=1.0)
)

for patch, color in zip(bp['boxes'], colors):
	patch.set_facecolor(color)
	patch.set_alpha(0.9)

ax.set_xticks(positions)
ax.set_xticklabels([
	'1991-2000', '2011-2020',
	'1991-2000', '2011-2020',
	'1991-2000', '2011-2020'
])

# group labels
group_centers = [1.5, 4.5, 7.5]
for xc, label in zip(group_centers, group_order):
	ax.text(
		xc, 1.02, label,
		transform=ax.get_xaxis_transform(),
		ha='center', va='bottom',
		fontsize='medium'
	)

# optional separators between groups
ax.axvline(3, color='0.85', lw=1.0, zorder=0)
ax.axvline(6, color='0.85', lw=1.0, zorder=0)

ax.set_xlim(0.2, 8.8)
ax.set_ylim(0.05, ymax + ypad)
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')

sns.despine(ax=ax, offset=1., right=True, top=True)

fig.savefig(
	'./figures/boxplot_incomegroups_early_vs_late_bygroup.pdf',
	bbox_inches='tight',
	transparent=True
)

## =============================== ##

dfg['tropics'] = 'extratropics'
dfg.loc[dfg['lat'].abs() < 23.5, 'tropics'] = 'tropics'
cols = dfg.drop(columns='year').select_dtypes(include='number').columns
dfg3 = dfg.groupby(['year', 'tropics'])[cols].mean().reset_index()

## =============================== ##

dfg['tropics'] = 'extratropics'
dfg.loc[dfg['lat'].abs() < 23.5, 'tropics'] = 'tropics'
dfg['hemisphere'] = 'NH'
dfg.loc[dfg['lat'] < 0., 'hemisphere'] = 'SH'

agg_funcs = {col: 'mean' if pd.api.types.is_numeric_dtype(dfg[col]) else 'first' for col in dfg.columns}
agg_funcs_median = {col: 'median' if pd.api.types.is_numeric_dtype(dfg[col]) else 'first' for col in dfg.columns}
agg_funcs_std = {col: 'std' if pd.api.types.is_numeric_dtype(dfg[col]) else 'first' for col in dfg.columns}

dfg_1991_2000 = dfg.loc[dfg['year'].between(1991, 2000), :].groupby('iso3').agg(agg_funcs)
dfg_2001_2010 = dfg.loc[dfg['year'].between(2001, 2010), :].groupby('iso3').agg(agg_funcs)
dfg_2011_2020 = dfg.loc[dfg['year'].between(2011, 2020), :].groupby('iso3').agg(agg_funcs)

dfg_1991_2000 = dfg_1991_2000.loc[dfg_1991_2000['corr_d01'].notnull(), :]
dfg_2001_2010 = dfg_2001_2010.loc[dfg_2001_2010['corr_d01'].notnull(), :]
dfg_2011_2020 = dfg_2011_2020.loc[dfg_2011_2020['corr_d01'].notnull(), :]

dfg3a = dfg_1991_2000.groupby('tropics').agg(agg_funcs)
dfg3b = dfg_2001_2010.groupby('tropics').agg(agg_funcs)
dfg3c = dfg_2011_2020.groupby('tropics').agg(agg_funcs)

dfg3a_std = dfg_1991_2000.groupby('tropics').agg(agg_funcs_std)
dfg3b_std = dfg_2001_2010.groupby('tropics').agg(agg_funcs_std)
dfg3c_std = dfg_2011_2020.groupby('tropics').agg(agg_funcs_std)

dfg3a_size = dfg_1991_2000.groupby('tropics').size()
dfg3b_size = dfg_2001_2010.groupby('tropics').size()
dfg3c_size = dfg_2011_2020.groupby('tropics').size()

dfg4a = dfg_1991_2000.groupby('hemisphere').agg(agg_funcs)
dfg4b = dfg_2001_2010.groupby('hemisphere').agg(agg_funcs)
dfg4c = dfg_2011_2020.groupby('hemisphere').agg(agg_funcs)

dfg4a_std = dfg_1991_2000.groupby('hemisphere').agg(agg_funcs_std)
dfg4b_std = dfg_2001_2010.groupby('hemisphere').agg(agg_funcs_std)
dfg4c_std = dfg_2011_2020.groupby('hemisphere').agg(agg_funcs_std)

dfg4a_size = dfg_1991_2000.groupby('hemisphere').size()
dfg4b_size = dfg_2001_2010.groupby('hemisphere').size()
dfg4c_size = dfg_2011_2020.groupby('hemisphere').size()

dfg5a = dfg_1991_2000.groupby('income_group_2020').agg(agg_funcs)
dfg5b = dfg_2001_2010.groupby('income_group_2020').agg(agg_funcs)
dfg5c = dfg_2011_2020.groupby('income_group_2020').agg(agg_funcs)

dfg5a_median = dfg_1991_2000.groupby('income_group_2020').agg(agg_funcs_median)
dfg5b_median = dfg_2001_2010.groupby('income_group_2020').agg(agg_funcs_median)
dfg5c_median = dfg_2011_2020.groupby('income_group_2020').agg(agg_funcs_median)

dfg5a_std = dfg_1991_2000.groupby('income_group_2020').agg(agg_funcs_std)
dfg5b_std = dfg_2001_2010.groupby('income_group_2020').agg(agg_funcs_std)
dfg5c_std = dfg_2011_2020.groupby('income_group_2020').agg(agg_funcs_std)

dfg5a_size = dfg_1991_2000.groupby('income_group_2020').size()
dfg5b_size = dfg_2001_2010.groupby('income_group_2020').size()
dfg5c_size = dfg_2011_2020.groupby('income_group_2020').size()

## =============================== ##
## figure S11 c

colors = COLORS_INCOME[::-1]
dfx_std = [dfg5a_std, dfg5b_std, dfg5c_std]
fig, ax = plt.subplots(figsize=(4,4))
for t, dfx in enumerate([dfg5a, dfg5b, dfg5c]):
	#for d in [1, 2, 3]:
	d = 1
	for i, income_group in enumerate(['Low', 'Lower middle', 'Upper middle', 'High'][::-1]):
		#color = colors[d]
		color = colors[i]
		y = dfx.loc[income_group, 'corr_d{0:02d}'.format(d)]
		if t == 0:
			ax.bar(t*5 + 3-i, y, color=color, label='{0:s}'.format(income_group))
		else:
			ax.bar(t*5 + 3-i, y, color=color)
		#ax.errorbar(t*5 + 3-i, y,
		#			dfx_std[t].loc[income_group, 'corr_d{0:02d}'.format(d)], capsize=4., color='grey', lw=0.5)
		if t >= 0:
			delta = y - dfg5a.loc[income_group, 'corr_d{0:02d}'.format(d)]
			ax.annotate(text='{0:3.2f}'.format(y),
				xy=(t*5 + 3-i, y - 0.005), xycoords='data', va='top', ha='center', rotation=90.)
ax.set_xlabel('')#'Time period')
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.set_xticks([1.5, 6.5, 11.5])
ax.set_xticklabels(['1991-2000', '2001-2010', '2011-2020'])
ax.legend(title='Income group', alignment='left')
ax.set_ylim(0.2, 0.8)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=True, labelright=False,
				bottom=True, top=False, left=True, right=False)
ax.yaxis.set_label_position("left")
sns.despine(ax=ax, offset=1., right=False, top=True)
fig.savefig('./figures/bars_{0:s}.pdf'.format('income'), bbox_inches='tight', transparent=True)

y1 = dfg5c.loc['High', 'corr_d01']
y2 = dfg5c.loc['Low', 'corr_d01']
print(y1, y2, (y1-y2)/y2)

## =============================== ##
## figure S11 d

colors = COLORS_INCOME[::-1]
dfx_std = [dfg5a_std, dfg5b_std, dfg5c_std]
fig, ax = plt.subplots(figsize=(4,4))
for t, dfx in enumerate([dfg5a_median, dfg5b_median, dfg5c_median]):
	#for d in [1, 2, 3]:
	d = 1
	for i, income_group in enumerate(['Low', 'Lower middle', 'Upper middle', 'High'][::-1]):
		#color = colors[d]
		color = colors[i]
		y = dfx.loc[income_group, 'corr_d{0:02d}'.format(d)]
		if t == 0:
			ax.bar(t*5 + 3-i, y, color=color, label='{0:s}'.format(income_group))
		else:
			ax.bar(t*5 + 3-i, y, color=color)
		#ax.errorbar(t*5 + 3-i, y,
		#			dfx_std[t].loc[income_group, 'corr_d{0:02d}'.format(d)], capsize=4., color='grey', lw=0.5)
		if t >= 0:
			delta = y - dfg5a_median.loc[income_group, 'corr_d{0:02d}'.format(d)]
			ax.annotate(text='{0:3.2f}'.format(y),
				xy=(t*5 + 3-i, y - 0.005), xycoords='data', va='top', ha='center', rotation=90.)
ax.set_xlabel('')#'Time period')
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.set_xticks([1.5, 6.5, 11.5])
ax.set_xticklabels(['1991-2000', '2001-2010', '2011-2020'])
ax.legend(title='Income group', alignment='left')
ax.set_ylim(0.2, 0.8)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
sns.despine(ax=ax, offset=1., right=False, top=True)
fig.savefig('./figures/bars_{0:s}_median.pdf'.format('income'), bbox_inches='tight', transparent=True)

## =============================== ##
## figure 3 b

dfx_std = [dfg4a_std, dfg4b_std, dfg4c_std]
colors = [COLOR3, COLOR6]
fig, ax = plt.subplots(figsize=(4,4))
for t, dfx in enumerate([dfg4a, dfg4b, dfg4c]):
	d = 1
	for r, region in enumerate(['NH', 'SH']):
		color = colors[r]
		y = dfx.loc[region, 'corr_d{0:02d}'.format(d)]
		if t == 1:
			ax.bar(t*3 + r, y, color=color, label='{0:s}'.format(region))
		else:
			ax.bar(t*3 + r, y, color=color)
		ax.errorbar(t*3+0.1 + r, y,
					dfx_std[t].loc[region, 'corr_d{0:02d}'.format(d)], capsize=4., color='grey', lw=0.5)
		if t >= 0:
			if r == 0:
				color='k'
			else:
				color='w'
			delta = y - dfg4a.loc[region, 'corr_d{0:02d}'.format(d)]
			ax.annotate(text='{0:3.2f}'.format(y),
				xy=(t*3 + r + 0.05, y - 0.01), xycoords='data', va='top', ha='right', rotation=90., color=color)
#ax.set_title(region.capitalize())
ax.set_xlabel('')#'Time period')
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.set_xticks([0.5, 3.5, 6.5])
ax.set_xticklabels(['1991-2000', '2001-2010', '2011-2020'])
ax.legend()
ax.set_ylim(0., 1.0)
sns.despine(ax=ax, offset=1., right=True, top=True)
fig.savefig('./figures/bars_NH-SH.pdf', bbox_inches='tight', transparent=True)

## =============================== ##
## figure 3 c

dfx_std = [dfg3a_std, dfg3b_std, dfg3c_std]
colors = [COLOR2, COLOR4, COLOR6]
fig, ax = plt.subplots(figsize=(4,4))
for t, dfx in enumerate([dfg3a, dfg3b, dfg3c]):
	d = 1
	for r, region in enumerate(['extratropics', 'tropics']):
		color = colors[r]
		y = dfx.loc[region, 'corr_d{0:02d}'.format(d)]
		if t == 1:
			ax.bar(t*3 + r, y, color=color, label='{0:s}'.format(region.capitalize()))
		else:
			ax.bar(t*3 + r, y, color=color)
		ax.errorbar(t*3 + r+0.1, y,
					dfx_std[t].loc[region, 'corr_d{0:02d}'.format(d)], capsize=4., color='grey', lw=0.5)
		if t >= 0:
			delta = y - dfg3a.loc[region, 'corr_d{0:02d}'.format(d)]
			ax.annotate(text='{0:3.2f}'.format(y),
				xy=(t*3 + r + 0.05, y - 0.01), xycoords='data', va='top', ha='right', rotation=90., color='white')
#ax.set_title(region.capitalize())
ax.set_xlabel('')#'Time period')
ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
ax.set_xticks([0.5, 3.5, 6.5])
ax.set_xticklabels(['1991-2000', '2001-2010', '2011-2020'])
ax.legend()
ax.set_ylim(0., 1.0)
ax.tick_params(labelbottom=True, labeltop=False, labelleft=False, labelright=True,
				bottom=True, top=False, left=True, right=True)
ax.yaxis.set_label_position("right")
sns.despine(ax=ax, offset=1., right=False, top=True)
fig.savefig('./figures/bars_tropics-extratropics.pdf', bbox_inches='tight', transparent=True)

## =============================== ##
## figure S13 a, b

colors = [COLOR2, COLOR4, COLOR6]
for region in ['NH', 'SH']:
	fig, ax = plt.subplots(figsize=(4,4))
	for t, dfx in enumerate([dfg4a, dfg4b, dfg4c]):
		for d in [1, 2, 3]:
			color = colors[d-1]
			y = dfx.loc[region, 'corr_d{0:02d}'.format(d)]
			if t == 1:
				ax.bar(t*4 + d, y, color=color, label='{0:d} days ahead'.format(d))
			else:
				ax.bar(t*4 + d, y, color=color)
			if t >= 0:
				delta = y - dfg4a.loc[region, 'corr_d{0:02d}'.format(d)]
				ax.annotate(text='{0:3.2f}'.format(y),
					xy=(t*4 + d, y - 0.01), xycoords='data', va='top', ha='center', color='white', rotation=90.)
	ax.set_title(region.upper(), ha='left', loc='left')
	ax.set_xlabel('')#'Time period')
	ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
	ax.set_xticks([2, 6, 10])
	ax.set_xticklabels(['1991-2000', '2001-2010', '2011-2020'])
	ax.legend()
	ax.set_ylim(0., 1.0)
	sns.despine(ax=ax, offset=1., right=True, top=True)
	fig.savefig('./figures/bars_{0:s}.pdf'.format(region), bbox_inches='tight', transparent=True)

## =============================== ##
## figure S13 c, d

colors = [COLOR2, COLOR4, COLOR6]

for region in ['tropics', 'extratropics']:
	fig, ax = plt.subplots(figsize=(4,4))
	for t, dfx in enumerate([dfg3a, dfg3b, dfg3c]):
		for d in [1, 2, 3]:
			color = colors[d-1]
			y = dfx.loc[region, 'corr_d{0:02d}'.format(d)]
			if t == 1:
				ax.bar(t*4 + d, y, color=color, label='{0:d} days ahead'.format(d))
			else:
				ax.bar(t*4 + d, y, color=color)
			if t >= 0:
				delta = y - dfg3a.loc[region, 'corr_d{0:02d}'.format(d)]
				ax.annotate(text='{0:3.2f}'.format(y),
					xy=(t*4 + d, y - 0.01), xycoords='data', va='top', ha='center', color='white', rotation=90.)
	ax.set_title(region.capitalize(), ha='left', loc='left')
	ax.set_xlabel('')#'Time period')
	ax.set_ylabel('Forecast accuracy\n(correlation of anomalies)')
	ax.set_xticks([2, 6, 10])
	ax.set_xticklabels(['1991-2000', '2001-2010', '2011-2020'])
	ax.legend()
	ax.set_ylim(0., 1.0)
	sns.despine(ax=ax, offset=1., right=True, top=True)
	fig.savefig('./figures/bars_{0:s}.pdf'.format(region), bbox_inches='tight', transparent=True)


## =============================== ##

from scipy.stats import ttest_ind

def pval_to_string(pval):
	"""
	if pval < 0.001:
		return ' (p < 0.001)'
	elif pval < 0.01:
		return ' (p < 0.01)'
	elif pval < 0.05:
		return ' (p < 0.05)'
	elif pval < 0.1:
		return ' (p < 0.1)'
	else:
		return ' (p >= 0.1)'
	"""
	if pval < 0.001:
		return '$^{***}$'
	elif pval < 0.01:
		return '$^{**}$'
	elif pval < 0.05:
		return '$^{*}$'
	elif pval < 0.1:
		return '$^{+}$'
	else:
		return ''

# Perform t-tests and calculate differences
def perform_ttest_and_diff(df1, df2, column, column_filter, value_filter):
	df1 = df1.loc[df1[column_filter] == value_filter, :]
	df2 = df2.loc[df2[column_filter] == value_filter, :]
	diff = df1[column].mean() - df2[column].mean()
	pval = ttest_ind(df1[column], df2[column]).pvalue
	return diff, pval_to_string(pval)


## =============================== ##
## table S1

# Create LaTeX table
latex_table = """
\\begin{tabular}{lrrr}
\\hline
Group of countries & 2001-2010 vs 1991-2000 & 2011-2020 vs 2001-2010 & 2011-2020 vs 1991-2000 \\\\
\\hline
"""
for group in ['tropics', 'extratropics']:
	d1, p1 = perform_ttest_and_diff(dfg_2001_2010, dfg_1991_2000, 'corr_d{0:02d}'.format(1), 'tropics', group)
	d2, p2 = perform_ttest_and_diff(dfg_2011_2020, dfg_2001_2010, 'corr_d{0:02d}'.format(1), 'tropics', group)
	d3, p3 = perform_ttest_and_diff(dfg_2011_2020, dfg_1991_2000, 'corr_d{0:02d}'.format(1), 'tropics', group)
	latex_table += f"{group.capitalize()} & {p1:s}{d1:.2f} & {p2:s}{d2:.2f} & {p3:s}{d3:.2f} \\\\ \n"

latex_table += """
\\hline
"""

print(latex_table)

## =============================== ##

for group in ['NH', 'SH']:
	d1, p1 = perform_ttest_and_diff(dfg_2001_2010, dfg_1991_2000, 'corr_d{0:02d}'.format(1), 'hemisphere', group)
	d2, p2 = perform_ttest_and_diff(dfg_2011_2020, dfg_2001_2010, 'corr_d{0:02d}'.format(1), 'hemisphere', group)
	d3, p3 = perform_ttest_and_diff(dfg_2011_2020, dfg_1991_2000, 'corr_d{0:02d}'.format(1), 'hemisphere', group)
	latex_table += f"{group} & {p1:s}{d1:.2f} & {p2:s}{d2:.2f} & {p3:s}{d3:.2f} \\\\ \n"

latex_table += """
\\hline
"""

print(latex_table)

## =============================== ##

for group in ['Low', 'Lower middle', 'Upper middle', 'High']:
	d1, p1 = perform_ttest_and_diff(dfg_2001_2010, dfg_1991_2000, 'corr_d{0:02d}'.format(1), 'income_group_2020', group)
	d2, p2 = perform_ttest_and_diff(dfg_2011_2020, dfg_2001_2010, 'corr_d{0:02d}'.format(1), 'income_group_2020', group)
	d3, p3 = perform_ttest_and_diff(dfg_2011_2020, dfg_1991_2000, 'corr_d{0:02d}'.format(1), 'income_group_2020', group)
	latex_table += f"{group.capitalize()} income & {p1:s}{d1:.2f} & {p2:s}{d2:.2f} & {p3:s}{d3:.2f} \\\\ \n"

latex_table += """
\\hline
\\end{tabular}
"""

print(latex_table)

# Write the LaTeX table to a file
with open("./tables/table_tests1.tex", "w") as file:
	file.write(latex_table)

## =============================== ##
## table S2

# Perform t-tests and calculate differences
def perform_ttest_and_diff_acrossgroups(df, column, column_filter1, value_filter1, column_filter2, value_filter2):
	df1 = df.loc[df[column_filter1] == value_filter1, :]
	df2 = df.loc[df[column_filter2] == value_filter2, :]
	diff = df1[column].mean() - df2[column].mean()
	pval = ttest_ind(df1[column], df2[column]).pvalue
	return diff, pval_to_string(pval)

# Create LaTeX table
latex_table = """
\\begin{tabular}{lrrr}
\\hline
Group of countries & 1991-2000 & 2001-2010 & 2011-2020 \\\\
\\hline
"""

line = 'Extratropics vs Tropics'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'tropics', 'extratropics', 'tropics', 'tropics')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

latex_table += """
\\hline
"""

line = 'NH vs SH'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'hemisphere', 'NH', 'hemisphere', 'SH')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

latex_table += """
\\hline
"""

line = 'Lower middle vs Low income'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'income_group_2020', 'Lower middle', 'income_group_2020', 'Low')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

line = 'Upper middle vs Lower middle income'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'income_group_2020', 'Upper middle', 'income_group_2020', 'Lower middle')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

line = 'High vs Upper middle income'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'income_group_2020', 'High', 'income_group_2020', 'Upper middle')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

line = 'Upper middle vs Low income'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'income_group_2020', 'Upper middle', 'income_group_2020', 'Low')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

line = 'High vs Lower middle income'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'income_group_2020', 'High', 'income_group_2020', 'Lower middle')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

line = 'High vs Low income'
for df in [dfg_1991_2000, dfg_2001_2010, dfg_2011_2020]:
	d, p = perform_ttest_and_diff_acrossgroups(df, 'corr_d{0:02d}'.format(1), 'income_group_2020', 'High', 'income_group_2020', 'Low')
	line += f" & {p:s}{d:.2f}"
latex_table += line +  '\\\\ \n'

latex_table += """
\\hline
\\end{tabular}
"""

print(latex_table)

# Write the LaTeX table to a file
with open("./tables/table_tests2.tex", "w") as file:
	file.write(latex_table)
