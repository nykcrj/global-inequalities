#!/usr/bin/env python

import os
import numpy as np
import pandas as pd
import copy

import matplotlib.pyplot as plt

import geopandas as gpd

## ==============================================================================

from parameters import *

VERIFICATION_COLUMNS = ['corr_d00', 'corr_d01', 'corr_d02', 'corr_d03', 'corr_d04', 'corr_d05', 'corr_d06', 'corr_d07',
	'corr_analysis_d01', 'corr_analysis_d02', 'corr_analysis_d03', 'corr_analysis_d05', 'corr_analysis_d07']

calculations = ['ecmwf_1985', 'ecmwf_2011', 'ecmwf_all', 'ecmwf_utc00', 'ecmwf_sp', 'gfs', 'ecmwf_tp', 'ecmwf_T3']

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

	## ==============================================================================

	if VARIABLE == 't2m':
		variable_stations = 'tmp'
		variable_era5 = 't2m'
		variable_label = 't2m'

	if VARIABLE == 'sp':
		variable_stations = 'slp'
		variable_era5 = 'sp'
		variable_label = 'sp'

	if VARIABLE == 'tp':
		variable_stations = 'tp'
		variable_era5 = 'tp'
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

	if calculation == 'ecmwf_T3':
		THRESHOLD = 3
	else:
		THRESHOLD = 5

	if (FORECAST == 'gfs') & (VARIABLE != 't2m'):
		exit('Not implemented')
	if (FORECAST == 'gfs') & (SUBSET == False):
		exit('Not implemented')
	if (FORECAST == 'gfs') & (TIME_UTC != 12):
		exit('Not implemented')
	#if (VARIABLE != 't2m') & (TIME_UTC != 12):
	#	exit('Not implemented')	

	time_period = '{0:04d}-{1:04d}'.format(YEARS[0], YEARS[-1])

	## ==============================================================================

	def expand_df(df, dims, values):
		df = df.set_index(dims)
		multi_index = (pd.MultiIndex.from_product(
				iterables=values,
				names=dims))
		df = df.reindex(multi_index, fill_value=np.nan).reset_index()
		df = df.sort_values(by=dims, ascending=True).reset_index(drop=True)
		return df

	## ==============================================================================

	index_column = 'h3_{0:02d}'.format(HEX_RES)
	gdf_hex = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_res{0:d}.shp'.format(HEX_RES)))
	gdf_hex['lon'] = gdf_hex.geometry.centroid.x
	gdf_hex['lat'] = gdf_hex.geometry.centroid.y

	datafile = "countries.shp"
	gdf_countries = gpd.read_file(os.path.join(DATAPATH, datafile))
	gdf_countries = gdf_countries.loc[:, ['iso3', 'geometry']]

	## ==============================================================================
	## match verification stations to hex
	## ==============================================================================

	df_all = pd.DataFrame()

	for year in YEARS:

		if SUBSET == True:
			ipath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations_subset'.format(FORECAST))
		else:
			ipath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations'.format(FORECAST))

		if calculation == 'ecmwf_tp':
			ipath = os.path.join(DATAPATH, 'accuracy_ecmwf_stations_tp')
		else:
			pass
	
		if calculation == 'ecmwf_tp':
			ifile = 'accuracy_{0:s}_stations_{1:d}_{2:s}.csv'.format(FORECAST, year, variable_stations, variable_label)
		else:
			ifile = 'accuracy_{0:s}_stations_{1:d}_{2:s}_{3:s}_T{4:d}_{5:s}.csv'.format(FORECAST, year, utc_label, variable_stations, THRESHOLD, variable_label)

		df = pd.read_csv(os.path.join(ipath, ifile))

		df['year'] = year
		df['time_utc'] = TIME_UTC

		df_all = pd.concat([df_all, df], axis=0, ignore_index=True)

	dfm = df_all.groupby('station_id').first().reset_index()

	## =============

	gdf = gpd.GeoDataFrame(dfm, geometry=gpd.points_from_xy(dfm.lon, dfm.lat)).set_crs('EPSG:4326')
	df_merge = gdf_hex.sjoin(gdf, how='right').loc[:, ['station_id', index_column]]

	df = df_all.merge(df_merge, on='station_id', how='left')
	df = df.loc[:, ['year', index_column] + columns + ['nobs']]
	df_count = df.groupby(['year', index_column])[columns[0]].count().reset_index().rename(columns={columns[0]: 'station_count'})
	df_sum = df.groupby(['year', index_column])['nobs'].sum().reset_index().rename(columns={'nobs': 'observation_count'})
	df = df.groupby(['year', index_column]).mean().reset_index()
	df = df.merge(df_count, on=['year', index_column], how='left')
	df = df.merge(df_sum, on=['year', index_column], how='left')

	## ==============================================================================
	## match countries and characteristics to hex
	## ==============================================================================

	datafile = "countries.shp"
	gdf_countries = gpd.read_file(os.path.join(DATAPATH, datafile))
	gdf_countries = gdf_countries.loc[:, ['iso3', 'geometry']]

	## =============

	df_iso = gdf_hex.sjoin(gdf_countries, how='left').loc[:, [index_column, 'iso3']]

	## ==============================================================================
	## add population of hexagons
	## ==============================================================================

	df_pop = pd.read_csv(os.path.join(DATAPATH, 'population', 'population_2020_h3_res{0:d}.csv'.format(HEX_RES)))

	## ==============================================================================
	## merge all based on hex
	## ==============================================================================

	units = gdf_hex[index_column].unique()
	years = df['year'].unique()
	df = expand_df(df, [index_column, 'year'], [units, years])

	df = df.merge(df_iso, on=[index_column], how='left')
	df = df.merge(gdf_hex.loc[:, [index_column, 'lat', 'lon']], on=[index_column], how='left')
	df = df.merge(df_pop, on=[index_column], how='left')

	## ==============================================================================

	ofile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)
	if SUBSET == True:
		ofile = ofile.replace('.csv', '_subset.csv')
	if calculation == 'ecmwf_T3':
		ofile = ofile.replace('.csv', '_T3.csv')

	df.to_csv(os.path.join(DATAPATH, ofile), index=False)

	## ==============================================================================
	## with regions
	## ==============================================================================

	if calculation == 'ecmwf_all':
		
		datafile = "regions_dose.shp"
		gdf_regions = gpd.read_file(os.path.join(DATAPATH, datafile))

		df_gid1 = gdf_hex.sjoin(gdf_regions, how='left').loc[:, [index_column, 'GID_1']]
		df = df.merge(df_gid1, on=[index_column], how='left')

		df.loc[df['GID_1'].notnull(), 'iso3'] = df.loc[df['GID_1'].notnull(), 'GID_1']
		df = df.drop(columns=['GID_1'])

		ofile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_{4:s}_regions.csv'.format(HEX_RES, FORECAST, time_period, variable_label, utc_label)
		if SUBSET == True:
			ofile = ofile.replace('.csv', '_subset.csv')

		df.to_csv(os.path.join(DATAPATH, ofile), index=False)
