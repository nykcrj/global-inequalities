#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import copy

import socket
import subprocess

import numpy as np
import pandas as pd
import datetime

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

calculations = ['ecmwf_seasonal']

for calculation in calculations:

	if calculation == 'ecmwf_seasonal':

		# these parameters can be changed
		FORECAST = 'ecmwf_seasonal'
		VARIABLE = 't2m'
		YEARS = range(2011, 2020+1, 1)

	## =============================== ##

	if VARIABLE == 't2m':
		variable_stations = 'TAVG'
		variable_era5 = 't2m'
		variable_label = 't2m'

	## =============================== ##

	for year in YEARS:

		print(year)

		year_str = str(year)

		ipath = os.path.join(DATAPATH_STATIONS, 'ghcn_monthly')
		df_stations = pd.read_csv(os.path.join(ipath, 'GHCNm_stationlist_TAVG_continuous.csv'))

		df_stations['station_id'] = df_stations['ID'].apply(lambda x: correct_station_id(x))
		df_stations = df_stations.set_index('station_id')
		df_stations = df_stations.drop(columns=['ID', 'NAME'])
		df_stations = df_stations.sort_index()

		opath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations'.format(FORECAST))
		ofile = 'accuracy_{0:s}_stations_{1:d}_{2:s}.csv'.format(FORECAST, year, variable_label)

		df_data = pd.read_csv(os.path.join(ipath, 'data.csv'))
		df_data = df_data.loc[df_data['ELEMENT'] == variable_stations, :].drop(columns=['ELEMENT']).rename(columns={'VALUE': variable_label, 'DATE': 'datetime'})
		df_data['datetime'] = pd.to_datetime(df_data['datetime'])

		if VARIABLE == 't2m':
			df_data[variable_label] = df_data[variable_label] + 273.15

		for i, station_id in enumerate(df_stations.index.values):

			ipath = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_ghcnm_forecast', str(year))
			ifile = os.path.join(ipath, '{0:s}_{1:d}_monmean_{2:s}.csv'.format(station_id, year, variable_label))

			if os.path.exists(ifile):
				try:
					df = pd.read_csv(ifile)
				except:
					print('Need to skip empty or corrupt file: ', ifile)
					continue
			else:
				print('Extracted forecast files not found for: ', station_id)
				continue

			df['datetime'] = pd.to_datetime(df['valid_time']) + datetime.timedelta(days=14)

			dfs = df_data.loc[df_data['ID'] == station_id, :]
			df = df.merge(dfs, on='datetime', how='left')
			df = df.drop(columns=['valid_time', 'ID'])

			## =========================================

			nobs = df.groupby('number')[variable_label].count().iloc[0]
			df_stations.loc[station_id, 'nobs'] = nobs

			df['anomaly_obs'] = df[variable_label] - df['{0:s}_era5_mean'.format(variable_era5)]
			for m in range(1, 6+1, 1):
				df['anomaly_model'] = df['{0:s}_m{1:d}'.format(variable_label, m)] - df['{0:s}_era5_mean'.format(variable_era5)]
				df_stations.loc[station_id, 'corr_m{0:d}'.format(m)] = \
						df.groupby('number')[['anomaly_obs', 'anomaly_model']].apply(lambda x: x.corr().iloc[0, 1]).mean()

		df_stations.to_csv(os.path.join(opath, ofile))
