#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import copy

import socket
import subprocess

import numpy as np
import pandas as pd
import xarray as xr

## =============================== ##

from parameters import *

## =============================== ##

def correct_station_id(x):
	if isinstance(x, int):
		return '{0:011d}'.format(x)
	else:
		try:
			return '{0:011d}'.format(int(x))
		except:
			return str(x)

## =============================== ##

YEARS = range(2011, 2020+1, 1)

VARIABLE = 't2m'

## =============================== ##

variable_stations = 'TAVG'
variable_era5 = 't2m'
variable_label = 't2m'

## =============================== ##

center = 'ecmwf'
system = '51'

## =============================== ##

ipath = os.path.join(DATAPATH, '')

## =============================== ##

for year in YEARS:

	print(year)

	year_str = str(year)

	ipath = os.path.join(DATAPATH_STATIONS, 'ghcn_monthly')
	df_stations = pd.read_csv(os.path.join(ipath, 'GHCNm_stationlist_TAVG_continuous.csv'))

	df_stations = df_stations.set_index('ID')
	df_stations = df_stations.sort_index()
	
	opath = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_ghcnm_forecast')
	if not os.path.exists(opath):
		os.mkdir(opath)

	## =========================================

	forecastdir = os.path.join(DATAPATH_FORECAST_ECMWF, 'seasonal')

	forecastfile = 'seasonal_cds_{0:s}_{1:s}_{2:04d}_{3:s}_monthly.grb'.format(\
		center, system, year, variable_label)
	forecastfile_prior = 'seasonal_cds_{0:s}_{1:s}_{2:04d}_{3:s}_monthly.grb'.format(\
		center, system, year - 1, variable_label)
	ds = xr.open_dataset(os.path.join(forecastdir, forecastfile))
	ds_prior = xr.open_dataset(os.path.join(forecastdir, forecastfile_prior))

	era5dir = os.path.join(DATAPATH_ERA5, 'era5')
	era5file = 'era5_1991-2020_monthmean_{0:s}_ymonmean.nc'.format(variable_era5)
	ds_era5_mean = xr.open_dataset(os.path.join(era5dir, era5file))
	era5file = 'era5_1991-2020_monthmean_{0:s}_ymonstd.nc'.format(variable_era5)
	ds_era5_std = xr.open_dataset(os.path.join(era5dir, era5file))

	## =========================================

	for station_id in df_stations.index.values:

		print(station_id)

		ofile = os.path.join(opath, str(year), '{0:s}_{1:d}_monmean_{2:s}.csv'.format(station_id, year, variable_label))

		## PREVENT OVERWRITING EXISTING FILES
		if os.path.exists(ofile):
			continue

		lat, lon = df_stations.loc[station_id, ['LATITUDE', 'LONGITUDE']].values
		if pd.isnull(lat) or pd.isnull(lon):
			print('Station coordinates not found: ', station_id)
			continue
		
		df = ds.sel(latitude=lat, longitude=lon, method='nearest').to_dataframe().reset_index()
		df_prior = ds_prior.sel(latitude=lat, longitude=lon, method='nearest').to_dataframe().reset_index()
		df = df.drop(columns=['surface', 'step', 'longitude', 'latitude']).loc[df[variable_label].notnull(), :]
		df_prior = df_prior.drop(columns=['surface', 'step', 'longitude', 'latitude']).loc[df_prior[variable_label].notnull(), :]

		df = pd.concat([df, df_prior], axis=0)
		df['delta_months'] = (
			df['valid_time'].dt.year*12 + df['valid_time'].dt.month
		) - (
			df['time'].dt.year*12 + df['time'].dt.month
		)

		df['valid_year'] = df['valid_time'].astype(str).apply(lambda x: x.split('-')[0])
		df = df.loc[df['valid_year'] == str(year), :].drop(columns=['valid_year'])

		df_wide = (
			df
			.pivot(index=['number','valid_time'], columns='delta_months', values='t2m')
			.rename(columns=lambda m: f't2m_m{int(m)}')
			.reset_index()
		)

		## =========================================
		
		df_era5_mean = ds_era5_mean.sel(latitude=lat, longitude=lon, method='nearest')\
			.to_dataframe().reset_index().groupby('valid_time').first()\
			.drop(columns=['bnds', 'valid_time_bnds', 'longitude', 'latitude']).rename(columns={'t2m': 't2m_era5_mean'})
		df_era5_std = ds_era5_std.sel(latitude=lat, longitude=lon, method='nearest')\
			.to_dataframe().reset_index().groupby('valid_time').first()\
			.drop(columns=['bnds', 'valid_time_bnds', 'longitude', 'latitude']).rename(columns={'t2m': 't2m_era5_std'})
		df_era5 = df_era5_mean.merge(df_era5_std, on='valid_time').reset_index()
		df_era5['valid_time'] = pd.to_datetime(df_era5['valid_time'].astype(str).apply(lambda x: x.replace('2020', str(year))))

		## =========================================

		df_all = df_wide.merge(df_era5, on=['valid_time'], how='left')
		
		## =========================================

		df_all.to_csv(ofile, index=False)
		