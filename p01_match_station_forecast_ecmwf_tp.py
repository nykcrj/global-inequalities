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

## =============================== ##

variable_ecmwf = 'tp'
variable_era5 = 'tp'
variable_stations = 'precipitation'
variable_label = 'tp'
time_utc = 0

## =============================== ##
## create a station list for NOAA daily GSOD

if False:
	
	station_dict = []
	ipath = os.path.join(DATAPATH_STATIONS, 'noaa_isd_gsod')
	for year in YEARS:
		print(year)
		ifiles = os.listdir(os.path.join(ipath, str(year)))
		for ifile in ifiles:
			df = pd.read_csv(os.path.join(ipath, str(year), ifile))
			df.loc[df['PRCP'] < 0., 'PRCP'] = np.nan
			station = ifile.split('.')[0]
			nobs = df['PRCP'].count()
			lon = float(df['LONGITUDE'].values[0])
			lat = float(df['LATITUDE'].values[0])
			station_dict.append({'station': station, 'year': year, 'nobs': nobs, 'longitude': lon, 'latitude': lat})

	df_stations = pd.DataFrame(station_dict)
	df_stations.to_csv(os.path.join(ipath, 'GSOD_stationlist_precipitation.csv'), index=False)

	nyears = df_stations.loc[df_stations['nobs'] > 0., :].groupby('station')['year'].count()
	stations = nyears[nyears == 10].index.values
	df_stations.loc[df_stations['station'].isin(stations), :].to_csv(os.path.join(ipath, 'GSOD_stationlist_precipitation_continuous.csv'), index=False)

	import geopandas as gpd
	import matplotlib.pyplot as plt
	import matplotlib as mpl
	import seaborn as sns

	datafile = "countries.shp"
	gdf_countries = gpd.read_file(os.path.join(DATAPATH_SHAPES, datafile))

	gdf = gpd.GeoDataFrame(df_stations, geometry=gpd.points_from_xy(df_stations.longitude, df_stations.latitude)).set_crs('EPSG:4326')

	fig, ax = plt.subplots(figsize=(8,4))
	gdf_countries.plot(ax=ax, alpha=1., facecolor='#f0f0f0', lw=0.5, edgecolor='k')
	gdf.plot(ax=ax, alpha=1., facecolor='r', marker='o', edgecolor='none', markersize=6.)
	ax.set_xlim(-130., 180.)
	ax.set_ylim(-60., 75.)
	ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
	ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
	ax.set_xlabel(None)
	ax.set_ylabel(None)
	fig.savefig('./figures/map_points_stations_tp_2011-2020.png', bbox_inches='tight', dpi=400)

## =============================== ##

for year in YEARS:

	print(year)

	year_str = str(year)

	ipath = os.path.join(DATAPATH_STATIONS, 'noaa_isd_gsod')
	df_stations = pd.read_csv(os.path.join(ipath, 'GSOD_stationlist_precipitation_continuous.csv'))

	df_stations = df_stations.groupby('station').first()
	df_stations = df_stations.sort_index()
	
	opath = os.path.join(DATAPATH_FORECAST_MERGED, 'noaa_gsod_forecast_era5_tp')
	if not os.path.exists(opath):
		os.mkdir(opath)

	for station_id in df_stations.index.values:

		print(station_id)

		ofile = os.path.join(opath, str(year), '{0:s}_{1:d}_{2:s}.csv'.format(station_id, year, variable_label))

		## PREVENT OVERWRITING EXISTING FILES
		if os.path.exists(ofile):
			df_all = pd.read_csv(ofile)
		else:
			continue
		
		lat, lon = df_stations.loc[station_id, ['latitude', 'longitude']].values
		if pd.isnull(lat) or pd.isnull(lon):
			print('Station coordinates not found: ', station_id)
			continue

		## =========================================

		forecastdir = os.path.join(DATAPATH_FORECAST_ECMWF, 'ecmwf_utc{0:02d}_tp'.format(time_utc))

		for d in range(1, 8+1, 1):
			
			forecastfile = 'ecmwf_{0:04d}_utc{1:02d}_d{2:02d}_{3:s}_corrected.nc'.format(year, time_utc, d, variable_label)
			forecastfile_prior = 'ecmwf_{0:04d}_utc{1:02d}_d{2:02d}_{3:s}_corrected.nc'.format(year-1, time_utc, d, variable_label)

			tempfile1 = 'temp_{0:d}_{1:s}_d{2:02d}.nc'.format(year, station_id, d)
			tempfile2 = 'temp_{0:d}_{1:s}_d{2:02d}_prior.nc'.format(year, station_id, d)

			cdo_command = 'cdo -O -b 32 remapnn,lon={0:f}_lat={1:f} -setgridtype,regular {2:s} {3:s}'.format(\
					lon, lat,
					os.path.join(forecastdir, forecastfile),
					tempfile1
					)
			result = subprocess.check_output(cdo_command, shell=True)
			print(result)

			if (year > 2011) & (d > 0):
				cdo_command = 'cdo -O -b 32 remapnn,lon={0:f}_lat={1:f} -setgridtype,regular -selyear,{2:04d} {3:s} {4:s}'.format(\
						lon, lat, year,
						os.path.join(forecastdir, forecastfile_prior),
						tempfile2
						)
				result = subprocess.check_output(cdo_command, shell=True)
				print(result)

				cdo_command = 'cdo -O mergetime {0:s} {1:s} {0:s}'.format(\
					tempfile1,
					tempfile2)
				result = subprocess.check_output(cdo_command, shell=True)
				print(result)

				os.remove(tempfile2)

			df = xr.open_dataset(tempfile1).to_dataframe().reset_index().drop(columns=['lon', 'lat'])
			df = df.rename(columns={variable_ecmwf: '{0:s}_d{1:02d}'.format(variable_label, d)})
			if d == 1:
				df_all = df
			else:
				df_all = df_all.merge(df, on=['time'], how='outer')

			os.remove(tempfile1)
		
		## =========================================
		
		era5dir = os.path.join(DATAPATH_ERA5, 'era5')
		era5file = 'era5_1991-2020_{0:s}_daysum_ydaymean.nc'.format(variable_era5)

		tempfile = 'temp_{0:d}_{1:s}_era5.nc'.format(year, station_id)

		cdo_command = 'cdo -O -b 32 setyear,{0:d} -remapnn,lon={1:f}_lat={2:f} {3:s} {4:s}'.format(\
					year, lon, lat,
					os.path.join(era5dir, era5file),
					tempfile
					)
		result = subprocess.check_output(cdo_command, shell=True)
		print(result)

		df = xr.open_dataset(tempfile).to_dataframe().reset_index().drop(columns=['lon', 'lat'])
		df = df.rename(columns={'{0:s}'.format(variable_era5): '{0:s}_era5_mean'.format(variable_era5)})
		df['time'] = df['valid_time'].astype(str).apply(lambda x: x.split(' ')[0])
		df = df.drop(columns=['valid_time'])
		df_all = df_all.merge(df, on=['time'], how='outer')

		## ===

		era5dir = os.path.join(DATAPATH_ERA5, 'era5')
		era5file = 'era5_1991-2020_{0:s}_daysum_ydaystd.nc'.format(variable_era5)

		cdo_command = 'cdo -O -b 32 setyear,{0:d} -remapnn,lon={1:f}_lat={2:f} {3:s} {4:s}'.format(\
					year, lon, lat,
					os.path.join(era5dir, era5file),
					tempfile
					)
		result = subprocess.check_output(cdo_command, shell=True)
		print(result)

		df = xr.open_dataset(tempfile).to_dataframe().reset_index().drop(columns=['lon', 'lat'])
		df = df.rename(columns={'{0:s}'.format(variable_era5): '{0:s}_era5_std'.format(variable_era5)})
		df['time'] = df['valid_time'].astype(str).apply(lambda x: x.split(' ')[0])
		df = df.drop(columns=['valid_time'])
		df_all = df_all.merge(df, on=['time'], how='outer')

		## =========================================

		os.remove(tempfile)
				
		## =========================================

		df_all.to_csv(ofile, index=False)
		