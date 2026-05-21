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

VERIFICATION_COLUMNS = ['corr_d00', 'corr_d01', 'corr_d02', 'corr_d03', 'corr_d04', 'corr_d05', 'corr_d06', 'corr_d07',
	'corr_analysis_d01', 'corr_analysis_d02', 'corr_analysis_d03', 'corr_analysis_d05', 'corr_analysis_d07']

calculations = ['ecmwf_2011', 'ecmwf_all', 'ecmwf_utc00', 'ecmwf_sp', 'gfs', 'ecmwf_tp', 'ecmwf_T3']

for calculation in calculations:

	if calculation == 'ecmwf_1985':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 't2m'
		SUBSET = True
		TIME_UTC = 12
		YEARS = range(1985, 2020+1, 1)

	elif calculation == 'ecmwf_2011':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 't2m'
		SUBSET = True
		TIME_UTC = 12
		YEARS = range(2011, 2020+1, 1)

	elif calculation == 'ecmwf_all':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 't2m'
		SUBSET = False
		TIME_UTC = 12
		YEARS = range(2011, 2020+1, 1)

	elif calculation == 'ecmwf_utc00':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 't2m'
		SUBSET = True
		TIME_UTC = 0
		YEARS = range(2011, 2020+1, 1)

	elif calculation == 'ecmwf_sp':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 'sp'
		SUBSET = True
		TIME_UTC = 12
		YEARS = range(2011, 2020+1, 1)

	elif calculation == 'ecmwf_tp':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 'tp'
		SUBSET = True
		TIME_UTC = 'daysum'
		YEARS = range(2011, 2020+1, 1)

	elif calculation == 'gfs':

		# these parameters can be changed
		FORECAST = 'gfs'
		VARIABLE = 't2m'
		SUBSET = True
		TIME_UTC = 12
		YEARS = range(2011, 2020+1, 1)

	elif calculation == 'ecmwf_T3':

		# these parameters can be changed
		FORECAST = 'ecmwf'
		VARIABLE = 't2m'
		SUBSET = True
		TIME_UTC = 12
		YEARS = range(2011, 2020+1, 1)

	## ============================================================== ##

	time_period = '{0:04d}-{1:04d}'.format(YEARS[0], YEARS[-1])

	if VARIABLE == 't2m':
		variable_label = 't2m'

	if VARIABLE == 'sp':
		variable_label = 'sp'

	if VARIABLE == 'tp':
		variable_label = 'tp'

	if calculation == 'ecmwf_all':
		columns = VERIFICATION_COLUMNS + \
					['bias_d01', 'bias_d03', 'bias_d05',
					'rmsess_d01',
					'rpss_q3_d01', 'rpss_q5_d01']
	elif calculation == 'ecmwf_tp':
		columns = list([c for c in VERIFICATION_COLUMNS if (('00' not in c) and ('analysis' not in c))]) + \
					['rmsess_d01'] + \
					['rpss_q3_d01', 'rpss_q5_d01']
	else:
		columns = list(VERIFICATION_COLUMNS)

	if TIME_UTC in [0, 12]:
		utc_label = 'utc{0:02d}'.format(TIME_UTC)
	else:
		utc_label = '{0:s}'.format(TIME_UTC)

	index_column = 'h3_{0:02d}'.format(HEX_RES)

	## ============================================================== ##
	## hex with population weights
	## ============================================================== ##

	if SUBSET == True:
		ifile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}_subset.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)
	else:
		ifile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)

	if calculation == 'ecmwf_T3':
		ifile = ifile.replace('.csv', '_T3.csv')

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
	
	dfg = weighted_mean(df, ['iso3', 'year'], columns + ['lat', 'lon'], 'population')

	dfc = dfg.groupby('iso3').sum().reset_index()
	countries_drop = dfc.loc[dfc['corr_d01'] == 0., 'iso3'].unique()
	dfg = dfg.loc[~dfg['iso3'].isin(countries_drop), :]
	dfg = dfg.loc[dfg['corr_d01'].notnull(), :]

	dfw = dfg.groupby('iso3').mean().reset_index()
	dfw = dfw.merge(df_gdp, on='iso3', how='left')

	if SUBSET == True:
		ofile = 'data_countries_weighted_{0:s}_{1:s}_{2:s}_{3:s}_subset.csv'.format(FORECAST, time_period, variable_label, utc_label)
	else:
		ofile = 'data_countries_weighted_{0:s}_{1:s}_{2:s}_{3:s}.csv'.format(FORECAST, time_period, variable_label, utc_label)

	if calculation == 'ecmwf_T3':
		ofile = ofile.replace('.csv', '_T3.csv')

	dfw.to_csv(os.path.join(DATAPATH, ofile), index=False)

	## ============================================================== ##
	## with regions
	## ============================================================== ##

	if calculation == 'ecmwf_all':

		if SUBSET == True:
			df = pd.read_csv(os.path.join(DATAPATH, 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}_regions_subset.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)))
		else:
			df = pd.read_csv(os.path.join(DATAPATH, 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}_regions.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)))

		df = df.loc[df['year'].isin(YEARS), :]
		df = df.replace([-np.inf, np.inf], np.nan)
		df = df.loc[df['corr_d01'].notnull(), :]

		# keep only hexagons with at least one observation every year
		dfc = df.groupby([index_column, 'year']).first().groupby(index_column)['corr_d01'].count()
		df = df.loc[df[index_column].isin(dfc[dfc == dfc.max()].index.values), :]

		# keep only hexagons with at least 30 observations on average per year
		dfc = df.groupby([index_column, 'year']).first().groupby(index_column)['observation_count'].mean()
		df = df.loc[df[index_column].isin(dfc[dfc >= 30].index.values), :]

		dfg = weighted_mean(df, ['iso3', 'year'], columns + ['lat', 'lon'], 'population')

		dfc = dfg.groupby('iso3').sum().reset_index()
		countries_drop = dfc.loc[dfc['corr_d01'] == 0., 'iso3'].unique()
		dfg = dfg.loc[~dfg['iso3'].isin(countries_drop), :]
		dfg = dfg.loc[dfg['corr_d01'].notnull(), :]

		dfw = dfg.groupby('iso3').mean().reset_index()
		dfw = dfw.merge(df_gdp, on='iso3', how='left')

		## ==

		df_gdp2015 = pd.read_csv(os.path.join(DATAPATH, 'countries_income_2015.csv'))
		df_gdp2015 = df_gdp2015.loc[df_gdp2015['income_group_2020'].notnull(), :]
		df_gdp2015['income_group_2020'] = pd.Categorical(df_gdp2015['income_group_2020'],
				categories=['Low', 'Lower middle', 'Upper middle', 'High'], ordered=True)
		df_gdp2015 = df_gdp2015.sort_values(by='income_group_2020', ascending=True)

		df_gdp_regions = pd.read_csv('./data/data_gdp_dosev2_2015.csv')
		df_gdp_regions = df_gdp_regions.loc[:, ['GID_1', 'grp_pc_usd_2015', 'weight']].rename(columns={'GID_1': 'iso3', 'grp_pc_usd_2015': 'gdp_pc_2015'})
		df_gdp_regions = df_gdp_regions.loc[df_gdp_regions['iso3'] != 'UZB', :]

		df_gdp2015 = pd.concat([df_gdp2015, df_gdp_regions], axis=0)
		df_gdp2015['log_gdp_pc_2015'] = np.log(df_gdp2015['gdp_pc_2015']).replace([-np.inf, np.inf], np.nan)

		## ==

		dfw = dfw.merge(df_gdp2015, on='iso3', how='left')

		if SUBSET == True:
			dfw.to_csv(os.path.join(DATAPATH, 'data_countries_weighted_{0:s}_{1:s}_{2:s}_{3:s}_regions_subset.csv'.format(FORECAST, time_period, variable_label, utc_label)), index=False)
		else:
			dfw.to_csv(os.path.join(DATAPATH, 'data_countries_weighted_{0:s}_{1:s}_{2:s}_{3:s}_regions.csv'.format(FORECAST, time_period, variable_label, utc_label)), index=False)

	## ============================================================== ##
	## individual stations, no weights
	## ============================================================== ##

	if (FORECAST == 'ecmwf') & (VARIABLE == 't2m') & (TIME_UTC == 12) & (YEARS[0] == 2011):

		## stations all
		df_all = pd.DataFrame()
		for year in YEARS:
			if SUBSET == True:
				ipath = os.path.join(DATAPATH, 'accuracy_ecmwf_stations_subset')
			else:
				ipath = os.path.join(DATAPATH, 'accuracy_ecmwf_stations')
			ifile = 'accuracy_ecmwf_stations_{0:d}_utc{1:02d}_tmp_T5_t2m.csv'.format(year, TIME_UTC)
			df = pd.read_csv(os.path.join(ipath, ifile))
			df['year'] = year
			df['time_utc'] = TIME_UTC
			df_all = pd.concat([df_all, df], axis=0, ignore_index=True)
		dfm = df_all.groupby('station_id').first().reset_index()
		gdf = gpd.GeoDataFrame(dfm, geometry=gpd.points_from_xy(dfm.lon, dfm.lat)).set_crs('EPSG:4326')
		df_merge = gdf_countries.sjoin(gdf, how='right').loc[:, ['station_id', 'iso3']]
		dfa = df_all.merge(df_merge, on='station_id', how='left')

		dfa = dfa.loc[dfa['year'].isin(YEARS), :]
		dfa = dfa.replace([-np.inf, np.inf], np.nan)
		dfa = dfa.loc[dfa['corr_d01'].notnull(), :]

		# keep only stations with at least one observation every year
		dfc = dfa.groupby(['station_id', 'year']).first().groupby('station_id')['corr_d01'].count()
		dfa = dfa.loc[dfa['station_id'].isin(dfc[dfc == dfc.max()].index.values), :]

		# keep only stations with at least 30 observations on average per year
		dfc = dfa.groupby(['station_id', 'year']).first().groupby('station_id')['nobs'].mean()
		dfa = dfa.loc[dfa['station_id'].isin(dfc[dfc >= 30].index.values), :]

		# average by station,year, then average by country
		dfa = dfa.loc[:, columns + ['iso3', 'station_id', 'year', 'lat', 'lon']].groupby(['iso3', 'station_id', 'year']).mean().reset_index().drop(columns=['station_id', 'year'])

		dfc = dfa.groupby('iso3').sum().reset_index()
		countries_drop = dfc.loc[dfc['corr_d01'] == 0., 'iso3'].unique()
		dfa = dfa.loc[~dfa['iso3'].isin(countries_drop), :]
		dfa = dfa.loc[dfa['corr_d01'].notnull(), :]

		dfa = dfa.groupby('iso3').mean().reset_index()
		
		dfa = dfa.merge(df_gdp, on='iso3', how='left')

		if SUBSET == True:
			dfa.to_csv(os.path.join(DATAPATH, 'data_countries_unweighted_{0:s}_{1:s}_{2:s}_utc{3:02d}_subset.csv'.format(FORECAST, time_period, variable_label, TIME_UTC)), index=False)
		else:
			dfa.to_csv(os.path.join(DATAPATH, 'data_countries_unweighted_{0:s}_{1:s}_{2:s}_utc{3:02d}.csv'.format(FORECAST, time_period, variable_label, TIME_UTC)), index=False)

