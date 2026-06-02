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

## =============================== ##
## auxiliary data

df_gdp = pd.read_csv(os.path.join(DATAPATH, 'countries_income.csv'))
df_gdp = df_gdp.loc[df_gdp['income_group_2020'].notnull(), :]
df_gdp['income_group_2020'] = pd.Categorical(df_gdp['income_group_2020'],
		categories=['Low', 'Lower middle', 'Upper middle', 'High'], ordered=True)
df_gdp = df_gdp.sort_values(by='income_group_2020', ascending=True)

## =============================== ##

def weighted_mean(df, columns_groups, columns_values, column_weights):
	rows = []

	for keys, dfg in df.groupby(columns_groups):
		if not isinstance(keys, tuple):
			keys = (keys,)

		row = dict(zip(columns_groups, keys))

		for col in columns_values:
			x = pd.to_numeric(dfg[col], errors='coerce')
			w = pd.to_numeric(dfg[column_weights], errors='coerce').fillna(0.0)

			mask = x.notna() & np.isfinite(x) & np.isfinite(w) & (w > 0)

			if mask.sum() == 0:
				row[col] = np.nan
			else:
				row[col] = (x.loc[mask] * w.loc[mask]).sum() / w.loc[mask].sum()

		rows.append(row)

	return pd.DataFrame(rows)

## =============================== ##

FORECAST = 'ecmwf'
VARIABLE = 't2m'
SUBSET = True
TIME_UTC = 12
YEARS = range(1985, 2020+1, 1)

## =============================== ##

variable_label = 't2m'
utc_label = 'utc{0:02d}'.format(TIME_UTC)
time_period = '{0:04d}-{1:04d}'.format(YEARS[0], YEARS[-1])

columns = ['corr_d01', 'corr_d02', 'corr_d03', 'corr_d04', 'corr_d05', 'corr_d06', 'corr_d07',
	'corr_analysis_d01', 'corr_analysis_d02', 'corr_analysis_d03', 'corr_analysis_d05', 'corr_analysis_d07',
	'lat', 'lon']
index_column = 'h3_{0:02d}'.format(HEX_RES)

## =============================== ##

ifile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}_subset.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)

df = pd.read_csv(os.path.join(DATAPATH, ifile))

df = df.loc[df['year'].isin(YEARS), :]
df = df.replace([-np.inf, np.inf], np.nan)
df = df.loc[df['corr_d01'].notnull(), :]

# keep only hexagons with at least one observation every year
dfc = df.groupby([index_column, 'year']).first().groupby(index_column)['corr_d01'].count()
df = df.loc[df[index_column].isin(dfc[dfc == dfc.max()].index.values), :]

# keep only hexagons with at least 30 observations on average per year
dfc = df.groupby([index_column, 'year']).first().groupby(index_column)['observation_count'].mean()
df = df.loc[df[index_column].isin(dfc[dfc >= 30].index.values), :]

# weigh all hexagons by population for each country, then one country = one vote
dfg = weighted_mean(df, ['iso3', 'year'], columns, 'population')

# archived ecmwf forecasts for 2006 have mostly missing values
dfg = dfg.loc[dfg['year'] != 2006, :]

dfc = dfg.groupby('iso3').sum().reset_index()
countries_drop = dfc.loc[dfc['corr_d01'] == 0., 'iso3'].unique()
dfg = dfg.loc[~dfg['iso3'].isin(countries_drop), :]
dfg = dfg.loc[dfg['corr_d01'].notnull(), :]

## =============================== ##

dfg = dfg.merge(df_gdp, on='iso3', how='left')

dfg.to_csv(os.path.join(DATAPATH, 'data_countries_timeseries.csv'), index=False)
