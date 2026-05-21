#!/usr/bin/env python

import os
import numpy as np
import pandas as pd
import copy

import matplotlib.pyplot as plt

import geopandas as gpd

## ==============================================================================

from parameters import *

## ==============================================================================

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


		ipath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations'.format(FORECAST))

		ifile = 'accuracy_{0:s}_stations_{1:d}_TAVG_{2:s}.csv'.format(FORECAST, year, variable_label)
		df = pd.read_csv(os.path.join(ipath, ifile))

		df['year'] = year

		df_all = pd.concat([df_all, df], axis=0, ignore_index=True)

	dfm = df_all.groupby('station_id').first().reset_index()

	## =============

	gdf = gpd.GeoDataFrame(dfm, geometry=gpd.points_from_xy(dfm.LONGITUDE, dfm.LATITUDE)).set_crs('EPSG:4326')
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

	df.to_csv(os.path.join(DATAPATH, 'data_hex_res{0:0d}_{1:s}_{2:s}.csv'.format(HEX_RES, FORECAST, variable_label)), index=False)
