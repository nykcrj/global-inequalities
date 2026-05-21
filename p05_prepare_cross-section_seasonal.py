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

import statsmodels.api as sm

## =============================== ##

from parameters import *
COLORS_INCOME = [COLOR1, COLOR8, COLOR5, COLOR7]

## =============================== ##
## auxiliary data

datafile = "countries.shp"
gdf_countries = gpd.read_file(os.path.join(DATAPATH, datafile))
gdf_countries = gdf_countries.loc[:, ['iso3', 'geometry']]

df_gdp = pd.read_csv(os.path.join(DATAPATH, 'countries_income.csv'))
df_gdp = df_gdp.loc[df_gdp['income_group_2020'].notnull(), :]
df_gdp['income_group_2020'] = pd.Categorical(df_gdp['income_group_2020'],
		categories=['Low', 'Lower middle', 'Upper middle', 'High'], ordered=True)
df_gdp = df_gdp.sort_values(by='income_group_2020', ascending=True)
df_gdp['log_gdp_pc_2011_2020'] = np.log(df_gdp['gdp_pc_2011_2020']).replace([-np.inf, np.inf], np.nan)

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

## ============================================================== ##
## loop
## ============================================================== ##

VERIFICATION_COLUMNS = ['corr_m1', 'corr_m2', 'corr_m3', 'corr_m4', 'corr_m5', 'corr_m6']

calculations = ['ecmwf_seasonal']

for calculation in calculations:

	if calculation == 'ecmwf_seasonal':

		# these parameters can be changed
		FORECAST = 'ecmwf_seasonal'
		VARIABLE = 't2m'
		YEARS = range(2011, 2020+1, 1)
		columns = list(VERIFICATION_COLUMNS)

	## =============================== ##

	if VARIABLE == 't2m':
		variable_stations = 'TAVG'
		variable_era5 = 't2m'
		variable_label = 't2m'

	time_period = '{0:04d}-{1:04d}'.format(YEARS[0], YEARS[-1])

	index_column = 'h3_{0:02d}'.format(HEX_RES)

	## ============================================================== ##
	## hex with population weights
	## ============================================================== ##

	df = pd.read_csv(os.path.join(DATAPATH, 'data_hex_res{0:0d}_{1:s}_{2:s}.csv'.format(HEX_RES, FORECAST, variable_label)))

	df = df.loc[df['year'].isin(YEARS), :]
	df = df.replace([-np.inf, np.inf], np.nan)
	df = df.loc[df['corr_m1'].notnull(), :]

	# keep only hexagons with at least one observation every year
	dfc = df.groupby([index_column, 'year']).first().groupby(index_column)['corr_m1'].count()
	df = df.loc[df[index_column].isin(dfc[dfc == dfc.max()].index.values), :]

	# keep only hexagons with at least 1 month on average per year
	dfc = df.groupby([index_column, 'year']).first().groupby(index_column)['observation_count'].mean()
	df = df.loc[df[index_column].isin(dfc[dfc >= 1].index.values), :]

	dfg = weighted_mean(df, ['iso3', 'year'], columns + ['lat', 'lon'], 'population')
	dfw = dfg.loc[dfg['year'].isin(YEARS), :].groupby('iso3').mean().reset_index()

	dfw = dfw.merge(df_gdp, on='iso3', how='left')

	dfw.to_csv(os.path.join(DATAPATH, 'data_countries_weighted_{0:s}_{1:s}_{2:s}.csv'.format(FORECAST, time_period, variable_label)), index=False)

	## ============================================================== ##
	## individual stations, no weights
	## ============================================================== ##

	if (FORECAST == 'ecmwf_seasonal') & (VARIABLE == 't2m') & (YEARS[0] == 2011):

		## stations all
		df_all = pd.DataFrame()
		for year in YEARS:
			ipath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations'.format(FORECAST))
			ifile = 'accuracy_{0:s}_stations_{1:d}_TAVG_{2:s}.csv'.format(FORECAST, year, variable_label)
			df = pd.read_csv(os.path.join(ipath, ifile))
			df['year'] = year
			df_all = pd.concat([df_all, df], axis=0, ignore_index=True)
		dfm = df_all.groupby('station_id').first().reset_index()
		gdf = gpd.GeoDataFrame(dfm, geometry=gpd.points_from_xy(dfm.LONGITUDE, dfm.LATITUDE)).set_crs('EPSG:4326')
		df_merge = gdf_countries.sjoin(gdf, how='right').loc[:, ['station_id', 'iso3']]
		dfa = df_all.merge(df_merge, on='station_id', how='left')

		dfa = dfa.loc[dfa['year'].isin(YEARS), :]
		dfa = dfa.replace([-np.inf, np.inf], np.nan)
		dfa = dfa.loc[dfa['corr_m1'].notnull(), :]

		# keep only stations with at least one observation every year
		dfc = dfa.groupby(['station_id', 'year']).first().groupby('station_id')['corr_m1'].count()
		dfa = dfa.loc[dfa['station_id'].isin(dfc[dfc == dfc.max()].index.values), :]

		# keep only stations with at least 30 observations on average per year
		dfc = dfa.groupby(['station_id', 'year']).first().groupby('station_id')['nobs'].mean()
		dfa = dfa.loc[dfa['station_id'].isin(dfc[dfc >= 30].index.values), :]

		# average by station,year, then average by country
		dfa = dfa.loc[:, columns + ['iso3', 'station_id', 'year', 'LATITUDE', 'LONGITUDE']].groupby(['iso3', 'station_id', 'year']).mean().reset_index().drop(columns=['station_id', 'year']).groupby('iso3').mean().reset_index()

		dfa = dfa.merge(df_gdp, on='iso3', how='left')

		dfa.to_csv(os.path.join(DATAPATH, 'data_countries_unweighted_{0:s}_{1:s}_{2:s}.csv'.format(FORECAST, time_period, variable_label)), index=False)

