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

def circ_rolling(s: pd.Series, window: int) -> pd.Series:
    h = window // 2
    ext = pd.concat([s.iloc[-h:], s, s.iloc[:h]])
    rolled = ext.rolling(window, center=True).mean()
    return rolled.iloc[h:-h].set_axis(s.index)

## =============================== ##

calculations = ['ecmwf_1985', 'ecmwf_all', 'ecmwf_utc00', 'ecmwf_sp', 'gfs', 'ecmwf_T3', 'ecmwf_2011']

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

	## =============================== ##

	if VARIABLE == 't2m':
		variable_stations = 'tmp'
		variable_era5 = 't2m'
		variable_label = 't2m'

	if VARIABLE == 'sp':
		variable_stations = 'slp'
		variable_era5 = 'sp'
		variable_label = 'sp'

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
	if (VARIABLE != 't2m') & (TIME_UTC != 12):
		exit('Not implemented')	

	## =============================== ##

	if SUBSET == True:
		df_subset = pd.read_csv(os.path.join(DATAPATH, 'stations_1985-2020_continuous.csv'))
	else:
		df_subset = pd.read_csv(os.path.join(DATAPATH, 'stations_1985-2020_nobs.csv'))
	df_subset['station_id'] = df_subset['station_id'].apply(lambda x: correct_station_id(x))
	stations_subset = df_subset['station_id'].unique()

	## =============================== ##

	for year in YEARS:

		print(year)

		year_str = str(year)

		ipath = os.path.join(DATAPATH_STATIONS, 'noaa_isd', year_str)
		df_stations = pd.read_csv(os.path.join(ipath, 'station_locations.csv'))

		df_stations['station_id'] = df_stations['station_id'].apply(lambda x: correct_station_id(x))
		df_stations = df_stations.set_index('station_id')
		df_stations = df_stations.sort_index()

		# subset of stations
		df_stations = df_stations.loc[df_stations.index.isin(stations_subset), :]
		df_stations = df_stations.sort_index()

		if SUBSET == True:
			opath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations_subset'.format(FORECAST))
		else:
			opath = os.path.join(DATAPATH, 'accuracy_{0:s}_stations'.format(FORECAST))
		ofile = 'accuracy_{0:s}_stations_{1:d}_utc{2:02d}_{3:s}_T{4:d}_{5:s}.csv'.format(FORECAST, year, TIME_UTC, variable_stations, THRESHOLD, variable_label)

		#if os.path.exists(os.path.join(opath, ofile)):
		#	continue

		for i, station_id in enumerate(df_stations.index.values):

			#print(station_id)

			lat, lon = df_stations.loc[station_id, ['lat', 'lon']].values

			ipath = os.path.join(DATAPATH_STATIONS, 'noaa_isd', year_str)
			ifile = os.path.join(ipath, '{0:s}.csv'.format(station_id))
			if os.path.exists(ifile):
				df1 = pd.read_csv(ifile)
			else:
				print('Station files not found for: ', station_id)
				continue

			if VARIABLE == 't2m':
				ipath = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_isd_forecast_era5', str(year))
			elif VARIABLE == 'sp':
				ipath = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_isd_forecast_era5_sp', str(year))

			if (VARIABLE == 't2m') & (FORECAST == 'gfs'):
				ipath = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_isd_forecast_era5_gfs', str(year))

			ifile = os.path.join(ipath, '{0:s}_{1:d}_utc{2:02d}_{3:s}.csv'.format(station_id, year, TIME_UTC, variable_label))
			if os.path.exists(ifile):
				try:
					df2 = pd.read_csv(ifile)
				except:
					print('Need to skip empty or corrupt file: ', ifile)
					continue
			else:
				print('Extracted forecast files not found for: ', station_id)
				continue
			## if no hour information in file yet:
			if ' ' not in df2['time'].values[0]:
				df2['time'] = df2['time'].apply(lambda x: datetime.datetime.strptime(x, '%Y-%m-%d').strftime('%Y-%m-%d {0:02d}:00:00'.format(TIME_UTC)))

			df1 = df1.loc[:, ['datetime', variable_stations]].rename(columns={'datetime': 'time'})
			## if no hour information in file yet:
			if ' ' not in df1['time'].values[0]:
				df1['time'] = df1['time'].apply(lambda x: datetime.datetime.strptime(x, '%Y-%m-%d').strftime('%Y-%m-%d {0:02d}:00:00'.format(TIME_UTC)))

			if VARIABLE == 't2m':
				df1[variable_stations] = df1[variable_stations] + 273.15
			if VARIABLE == 'sp':
				df1[variable_stations] = df1[variable_stations] * 100.

			df = df1.merge(df2, on='time', how='right')

			## =========================================

			df = df.rename(columns={\
					'msl_era5_mean': 'sp_era5_mean',
					'msl_era5_std': 'sp_era5_std'
				})

			## =========================================
			## moving average for ERA5

			df = df.loc[df['{0:s}_era5_mean'.format(variable_era5)].notnull(), :]
			df = df.groupby('time').last().reset_index()

			df['{0:s}_era5_mean'.format(variable_era5)] = circ_rolling(df['{0:s}_era5_mean'.format(variable_era5)], window=7)
			df['{0:s}_era5_std'.format(variable_era5)] = circ_rolling(df['{0:s}_era5_std'.format(variable_era5)], window=7)

			## =========================================

			df_duplicates = pd.read_csv(os.path.join(DATAPATH, 'duplicates_utc{0:02d}_d00.csv'.format(TIME_UTC)))
			df_duplicates['time'] = df_duplicates['time'].astype(str)
			df['time'] = df['time'].astype(str)
			df = df.loc[~df['time'].isin(df_duplicates['time'].unique()), :]

			## =========================================

			df['dev'] = (df[variable_stations] - df['{0:s}_era5_mean'.format(variable_era5)]).abs() / df['{0:s}_era5_std'.format(variable_era5)]
			df.loc[df['dev'] > THRESHOLD, variable_stations] = np.nan

			# label each run of equal values
			runs = df[variable_stations].ne(df[variable_stations].shift()).cumsum()
			# compute the length of each run
			run_lens = df.groupby(runs)[variable_stations].transform('size')
			# set to NaN where run length is ≥ 3
			df.loc[run_lens.ge(3), variable_stations] = np.nan

			## =========================================

			nobs = df[variable_stations].count()
			df_stations.loc[station_id, 'nobs'] = nobs

			df['anomaly_obs'] = df[variable_stations] - df['{0:s}_era5_mean'.format(variable_era5)]

			## =========================================

			for d in range(0, 8+1, 1):
				df['anomaly_model'] = df['{0:s}_d{1:02d}'.format(variable_label, d)] - df['{0:s}_era5_mean'.format(variable_era5)]
				df_stations.loc[station_id, 'corr_d{0:02d}'.format(d)] = \
						df.loc[:, ['anomaly_obs', 'anomaly_model']].corr().iloc[0, 1]

				df_stations.loc[station_id, 'bias_d{0:02d}'.format(d)] = \
						(df['{0:s}_d{1:02d}'.format(variable_label, d)] - df[variable_stations]).mean()

				if d > 0:
					df['anomaly_d00'] = df['{0:s}_d00'.format(variable_label)] - df['{0:s}_era5_mean'.format(variable_era5)]
					df_stations.loc[station_id, 'corr_analysis_d{0:02d}'.format(d)] = \
							df.loc[:, ['anomaly_d00', 'anomaly_model']].corr().iloc[0, 1]

				## =========================================
				## RMSE skill score relative to climatology

				_tmp = df[['anomaly_obs', 'anomaly_model']].dropna()

				if len(_tmp) > 0:

					_rmse_f = np.sqrt(np.mean((_tmp['anomaly_model'] - _tmp['anomaly_obs'])**2))
					_rmse_ref = np.sqrt(np.mean((_tmp['anomaly_obs'])**2))

					df_stations.loc[station_id, 'rmsess_d{0:02d}'.format(d)] = \
							1 - _rmse_f / _rmse_ref if _rmse_ref > 0 else np.nan

				else:

					df_stations.loc[station_id, 'rmsess_d{0:02d}'.format(d)] = np.nan

				## =========================================
				## RPSS (terciles) using date-specific ERA5 std, with mean-bias removed from anomaly_model

				if calculation == 'ecmwf_all':

					_z = 0.43072729929545756  # Phi^{-1}(2/3), Normal tercile cutoff in SD units

					_z20 = -0.8416212335729143
					_z40 = -0.2533471031357997
					_z60 =  0.2533471031357997
					_z80 =  0.8416212335729143

					_tmp = df[['anomaly_obs', 'anomaly_model', '{0:s}_era5_std'.format(variable_era5)]].dropna()
					_s = _tmp['{0:s}_era5_std'.format(variable_era5)].values
					_ok = _s > 0

					if _ok.sum() > 0:

						_tmp = _tmp.loc[_ok, :]
						_s = _s[_ok]

						_bias_anom = (_tmp['anomaly_model'] - _tmp['anomaly_obs']).mean()
						_ao = _tmp['anomaly_obs'].values
						_af = _tmp['anomaly_model'].values - _bias_anom  # debiased forecast anomalies

						_thr1 = -_z * _s
						_thr2 =  _z * _s

						_cat_o = (_ao >= _thr1).astype(int) + (_ao >= _thr2).astype(int)  # 0,1,2
						_cat_f = (_af >= _thr1).astype(int) + (_af >= _thr2).astype(int)  # 0,1,2

						_O1 = (_cat_o == 0).astype(float)
						_O2 = (_cat_o <= 1).astype(float)
						_F1 = (_cat_f == 0).astype(float)
						_F2 = (_cat_f <= 1).astype(float)

						_rps_f = np.mean((_F1 - _O1)**2 + (_F2 - _O2)**2)
						_rps_ref = np.mean((1/3 - _O1)**2 + (2/3 - _O2)**2)

						df_stations.loc[station_id, 'rpss_q3_d{0:02d}'.format(d)] = 1 - _rps_f / _rps_ref if _rps_ref > 0 else np.nan

						## --- RPSS (quintiles) robustness check (Normal), with same mean-bias removal ---

						_t20 = _z20 * _s
						_t40 = _z40 * _s
						_t60 = _z60 * _s
						_t80 = _z80 * _s

						_cat_o5 = (_ao >= _t20).astype(int) + (_ao >= _t40).astype(int) + (_ao >= _t60).astype(int) + (_ao >= _t80).astype(int)  # 0..4
						_cat_f5 = (_af >= _t20).astype(int) + (_af >= _t40).astype(int) + (_af >= _t60).astype(int) + (_af >= _t80).astype(int)  # 0..4

						_O1 = (_cat_o5 == 0).astype(float)
						_O2 = (_cat_o5 <= 1).astype(float)
						_O3 = (_cat_o5 <= 2).astype(float)
						_O4 = (_cat_o5 <= 3).astype(float)

						_F1 = (_cat_f5 == 0).astype(float)
						_F2 = (_cat_f5 <= 1).astype(float)
						_F3 = (_cat_f5 <= 2).astype(float)
						_F4 = (_cat_f5 <= 3).astype(float)

						_rps_f5 = np.mean((_F1 - _O1)**2 + (_F2 - _O2)**2 + (_F3 - _O3)**2 + (_F4 - _O4)**2)
						_rps_ref5 = np.mean((0.2 - _O1)**2 + (0.4 - _O2)**2 + (0.6 - _O3)**2 + (0.8 - _O4)**2)

						df_stations.loc[station_id, 'rpss_q5_d{0:02d}'.format(d)] = 1 - _rps_f5 / _rps_ref5 if _rps_ref5 > 0 else np.nan

					else:

						df_stations.loc[station_id, 'rpss_q3_d{0:02d}'.format(d)] = np.nan
						df_stations.loc[station_id, 'rpss_q5_d{0:02d}'.format(d)] = np.nan

				## =========================================

		df_stations.to_csv(os.path.join(opath, ofile))
