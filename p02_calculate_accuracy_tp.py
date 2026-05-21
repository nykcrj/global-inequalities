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

YEARS = range(2011, 2020+1, 1)

THRESHOLD = 5

## =============================== ##

variable_ecmwf = 'tp'
variable_stations = 'precipitation'
variable_label = 'tp'
variable_era5 = 'tp'

ipath = os.path.join(DATAPATH_STATIONS, 'noaa_isd_gsod')
df_stations = pd.read_csv(os.path.join(ipath, 'GSOD_stationlist_precipitation_continuous.csv'))

df_stations['station_id'] = df_stations['station'].apply(lambda x: correct_station_id(x))

## =============================== ##

for year in YEARS:

	print(year)

	df_stations_out = df_stations.loc[df_stations['year'] == year, :]
	df_stations_out = df_stations_out.set_index('station_id')
	df_stations_out = df_stations_out.drop(columns=['station', 'year', 'nobs']).rename(columns={'longitude': 'lon', 'latitude': 'lat'})
	df_stations_out = df_stations_out.sort_index()

	year_str = str(year)

	opath = os.path.join(DATAPATH, 'accuracy_ecmwf_stations_tp')
	ofile = 'accuracy_ecmwf_stations_{0:d}_{1:s}.csv'.format(year, variable_label)

	ipath_merged = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_gsod_forecast_era5_tp', year_str)
	ipath_station = os.path.join(DATAPATH_STATIONS, 'noaa_isd_gsod', year_str)

	for i, station_id in enumerate(df_stations_out.index.values):

		ifile = os.path.join(ipath_merged, '{0:s}_{1:d}_{2:s}.csv'.format(station_id, year, variable_label))

		if os.path.exists(ifile):
			try:
				df = pd.read_csv(ifile)
			except:
				print('Need to skip empty or corrupt file: ', ifile)
				continue
		else:
			print('Extracted forecast files not found for: ', station_id)
			continue

		if 'tp_era5_mean_y' in df.columns:
			df = df.drop(columns=['tp_era5_mean_y', 'tp_era5_std_y']).rename(\
							columns={'tp_era5_mean_x': 'tp_era5_mean', 'tp_era5_std_x': 'tp_era5_std'})
			df.to_csv(ifile, index=False)

		ifile = os.path.join(ipath_station, '{0:s}.csv'.format(station_id))
		dfs = pd.read_csv(ifile).rename(columns={'DATE': 'time', 'PRCP': 'tp'}).loc[:, ['time', 'tp', 'PRCP_ATTRIBUTES']]
		df = df.merge(dfs, on='time', how='outer')
		df.loc[df['tp'] < 0., 'tp'] = np.nan

		## =========================================
		## moving average for ERA5

		df = df.loc[df['{0:s}_era5_mean'.format(variable_era5)].notnull(), :]
		df = df.groupby('time').last().reset_index()
		df['{0:s}_era5_mean'.format(variable_era5)] = df['{0:s}_era5_mean'.format(variable_era5)] * 1000.
		df['{0:s}_era5_std'.format(variable_era5)] = df['{0:s}_era5_std'.format(variable_era5)] * 1000.

		df['{0:s}_era5_mean'.format(variable_era5)] = circ_rolling(df['{0:s}_era5_mean'.format(variable_era5)], window=7)
		df['{0:s}_era5_std'.format(variable_era5)] = circ_rolling(df['{0:s}_era5_std'.format(variable_era5)], window=7)

		## =========================================

		# missing value
		df.loc[df['tp'].astype(float) == 99.99, 'tp'] = np.nan
		df.loc[df['PRCP_ATTRIBUTES'].astype(str) == 'I', 'tp'] = np.nan

		# inches to mm
		df['tp'] = df['tp'] * 25.4

		df = df.dropna(subset=['tp'])

		if df.shape[0] == 0:
			print('Station without observations: ', station_id)
			df_stations_out.loc[station_id, 'nobs'] = 0.
			continue

		## =========================================

		df['dev'] = (df[variable_label] - df['{0:s}_era5_mean'.format(variable_era5)]).abs() / df['{0:s}_era5_std'.format(variable_era5)]
		df.loc[df['dev'] > THRESHOLD, variable_label] = np.nan

		df = df.dropna(subset=[variable_label, '{0:s}_era5_mean'.format(variable_era5)])

		## =========================================

		nobs = df[variable_label].count()
		df_stations_out.loc[station_id, 'nobs'] = nobs

		df['anomaly_obs'] = df[variable_label] - df['{0:s}_era5_mean'.format(variable_era5)]
		for d in range(1, 8+1, 1):
			df['anomaly_model'] = df['{0:s}_d{1:02d}'.format(variable_label, d)] - df['{0:s}_era5_mean'.format(variable_era5)]
			df_stations_out.loc[station_id, 'corr_d{0:02d}'.format(d)] = \
					df.loc[:, ['anomaly_obs', 'anomaly_model']].corr().iloc[0, 1]

			df_stations_out.loc[station_id, 'corr_d{0:02d}_lvl'.format(d)] = \
					df[['{0:s}_d{1:02d}'.format(variable_label, d), variable_label]].corr().iloc[0, 1]

			## =========================================
			## RMSE skill score relative to climatology

			_tmp = df[['anomaly_obs', 'anomaly_model']].dropna()

			if len(_tmp) > 0:

				_rmse_f = np.sqrt(np.mean((_tmp['anomaly_model'] - _tmp['anomaly_obs'])**2))
				_rmse_ref = np.sqrt(np.mean((_tmp['anomaly_obs'])**2))

				df_stations_out.loc[station_id, 'rmsess_d{0:02d}'.format(d)] = \
						1 - _rmse_f / _rmse_ref if _rmse_ref > 0 else np.nan

			else:

				print('Only missing values')

				df_stations_out.loc[station_id, 'rmsess_d{0:02d}'.format(d)] = np.nan

			## =========================================
			## RPSS (terciles) using date-specific ERA5 std, with mean-bias removed from anomaly_model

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

				df_stations_out.loc[station_id, 'rpss_q3_d{0:02d}'.format(d)] = 1 - _rps_f / _rps_ref if _rps_ref > 0 else np.nan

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

				df_stations_out.loc[station_id, 'rpss_q5_d{0:02d}'.format(d)] = 1 - _rps_f5 / _rps_ref5 if _rps_ref5 > 0 else np.nan

			else:

				df_stations_out.loc[station_id, 'rpss_q3_d{0:02d}'.format(d)] = np.nan
				df_stations_out.loc[station_id, 'rpss_q5_d{0:02d}'.format(d)] = np.nan

	df_stations_out.to_csv(os.path.join(opath, ofile))
