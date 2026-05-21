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

df_area = pd.read_csv(os.path.join(DATAPATH, 'countries_landarea.csv'), sep=';')
iso2area = dict(zip(df_area['iso3'].values, df_area['Land area (sq. km)'].values))

## =============================== ##
## radiosondes

df = pd.read_csv(os.path.join(DATAPATH, 'radiosondes_1985-2020_nobs.csv'))
df = df.loc[df['year'].between(2011, 2020), :]
df = df.loc[df['nobs'] > 0., :]

df_coords = df.groupby('radiosonde_id').first().reset_index().loc[:, ['radiosonde_id', 'lon', 'lat']]
gdf = gpd.GeoDataFrame(df_coords, geometry=gpd.points_from_xy(df_coords.lon, df_coords.lat)).set_crs('EPSG:4326')

fig, ax = plt.subplots(figsize=(8,4))
gdf_countries.plot(ax=ax, alpha=1., facecolor='#f0f0f0', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., facecolor='#D40000', marker='o', edgecolor='none', markersize=6.)
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_points_radiosondes_2011-2020.png', bbox_inches='tight', dpi=400)

df_rs = df.groupby('iso3')['radiosonde_id'].count().reset_index()
df_rs['density_radiosondes'] = df_rs['radiosonde_id'] / df_rs['iso3'].apply(lambda x: iso2area.get(x, np.nan))
df_rs['density_radiosondes'] = df_rs['density_radiosondes'] * 1.e4

## ===============

dfs = df.copy()
dfs1 = dfs.loc[dfs['year'].between(2011, 2020), :].\
		groupby('radiosonde_id')['nobs'].sum().reset_index()
dfs2 = dfs.loc[dfs['year'].between(2011, 2020), :].\
		groupby('radiosonde_id')['nobs'].count().reset_index()
dfs = dfs1.merge(dfs2, on='radiosonde_id', suffixes=['1', '2'])
dfs['nobs'] = dfs['nobs1'] / dfs['nobs2'] / 365.
gdf = gdf.merge(dfs, on=['radiosonde_id'])

cmap = plt.cm.plasma_r
bounds = np.arange(0., 4.25, 0.25)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.2f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.12, 0.95, 0.76, 0.02])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of observations per day (mean 2011-2020)", size='medium')
gdf_countries.plot(ax=ax, alpha=1., facecolor='#D3D3D3', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column='nobs', lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=3.)
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_points_radiosondes_nobs_2011-2020.png', bbox_inches='tight', dpi=400)

## =============================== ##
## stations

df = pd.read_csv(os.path.join(DATAPATH, 'stations_1985-2020_nobs.csv'))
df = df.loc[df['year'].between(1985, 2020), :]
df = df.loc[(df['slp_utc12'] > 0.) | (df['slp_utc00'] > 0.), :]
df['nobs'] = (df['slp_utc12'] + df['slp_utc00'])
df['ntimes'] = (df['slp_utc12'] > 0.).astype(float) + (df['slp_utc00'] > 0.).astype(float)
df = df.loc[df['nobs'] > 0., :]

dfc = pd.read_csv(os.path.join(DATAPATH, 'stations_1985-2020_countries.csv'))
dfc = dfc.drop(columns=['lat', 'lon'])
df = df.merge(dfc, on=['station_id', 'year'], how='left')
df = df.sort_values(by=['station_id', 'year'], ascending=True)
dfg = df.groupby(['iso3', 'station_id']).last().reset_index()
dfg = (dfg.loc[dfg['year'].between(2011, 2020), :].groupby('iso3')['station_id'].count()).reset_index()

dfg['density_stations'] = dfg['station_id'] / dfg['iso3'].apply(lambda x: iso2area.get(x, np.nan))
dfg['density_stations'] = dfg['density_stations'] * 1.e4

gdf = gdf_countries.merge(dfg, on='iso3', how='left')
gdf = gdf.loc[~gdf.duplicated(), :]

cmap = plt.cm.Blues
bounds = np.arange(0., 2.2, 0.2)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.94, 0.16, 0.03, 0.68])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='vertical')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of stations per 10,000 km2", size='medium')
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column='density_stations', lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_density_2011-2020.png', bbox_inches='tight', dpi=400)

## ===============

df_coords = df.groupby('station_id').first().reset_index().loc[:, ['station_id', 'lon', 'lat']]
gdf = gpd.GeoDataFrame(df_coords, geometry=gpd.points_from_xy(df_coords.lon, df_coords.lat)).set_crs('EPSG:4326')

dfs = df.copy()
dfs1 = dfs.loc[dfs['year'].between(2011, 2020), :].\
		groupby('station_id')['nobs'].sum().reset_index()
dfs2 = dfs.loc[dfs['year'].between(2011, 2020), :].\
		groupby('station_id')['ntimes'].sum().reset_index()
dfs = dfs1.merge(dfs2, on='station_id')
dfs['nobs'] = dfs['nobs'] / dfs['ntimes'] / 365.
gdf = gdf.merge(dfs, on=['station_id'])

cmap = plt.cm.plasma_r
bounds = np.arange(0., 1.1, 0.1)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.1f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.12, 0.95, 0.76, 0.02])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='neither', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of observations per reporting time (mean 2011-2020)", size='medium')
gdf_countries.plot(ax=ax, alpha=1., facecolor='#D3D3D3', lw=0.5, edgecolor='k')
gdf.plot(ax=ax, alpha=1., column='nobs', lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=3.)
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_points_stations_nobs_2011-2020.png', bbox_inches='tight', dpi=400)

## =============================== ##

df = dfg.dropna(subset=['density_stations'])
df = df.sort_values(by=['density_stations'], ascending=False).set_index('iso3')
fig, ax = plt.subplots(figsize=(4,4))
for i, iso in enumerate(df.index.values):
	ax.bar(i, height=df.loc[iso, 'density_stations'], width=0.8, color='#08306bff')
#ax.set_xticks(np.arange(df.shape[0]))
#ax.set_xticklabels(df.index.values)
ax.set_xticks([])
ax.set_yscale('log')
sns.despine(ax=ax, offset=1.0, right=True, top=True)
fig.savefig('./figures/histogram_stationdensity.png',
            bbox_inches='tight', transparent=True, dpi=300)

## =============================== ##

def linear_fit_predictions(dataframe, variable_y, variables_x):
	formula = '{0:s} ~ {1:s}'.format(variable_y, ' + '.join(variables_x))
	res = sm.OLS.from_formula(formula=formula, data=dataframe).fit(missing='drop').get_robustcov_results()
	pred = res.get_prediction(dataframe).summary_frame(alpha=0.05)
	pred.loc[:, variables_x] = dataframe.loc[:, variables_x].values
	dx = res.summary2(float_format="%.5f").tables[1].iloc[:, [0, 1, 3]]
	return pred, dx

datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df_gdp = pd.read_csv(os.path.join(DATAPATH, datafile))
dfr = df.reset_index().merge(df_gdp, on=['iso3'], how='inner')
dfr = dfr.merge(df_rs, on=['iso3'], how='left')

dfr['log_gdp_pc_2011_2020'] = np.log(dfr['gdp_pc_2011_2020']).replace([-np.inf, np.inf], np.nan)
dfr['log_density_stations'] = np.log(dfr['density_stations']).replace([-np.inf, np.inf], np.nan)
dfr['log_density_radiosondes'] = np.log(dfr['density_radiosondes']).replace([-np.inf, np.inf], np.nan)
dfr = dfr.sort_values(by='log_gdp_pc_2011_2020', ascending=True)

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'log_density_stations'
dfs = dfr.dropna(subset=[xvariable, yvariable])

fig, ax = plt.subplots(figsize=(2,3))
ax.plot(dfs[xvariable], dfs[yvariable], 'o', markersize=2., color='#08306bff')
pred, dx = linear_fit_predictions(dfs, yvariable, [xvariable])
ax.plot(pred[xvariable], pred['mean'], '-', color='k', label='{0:3.2f} + {1:3.2f} x'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.']), lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='#08306bff', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('log Station density\n(10,000 km-2)')
sns.despine(ax=ax, offset=1.0, right=True, top=True)
fig.savefig('./figures/scatter_gdp_stationdensity.png',
			bbox_inches='tight', transparent=True, dpi=300)

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'log_density_radiosondes'
dfs = dfr.dropna(subset=[xvariable, yvariable])

fig, ax = plt.subplots(figsize=(2,3))
ax.plot(dfs[xvariable], dfs[yvariable], 'o', markersize=2., color='#D40000')
pred, dx = linear_fit_predictions(dfs, yvariable, [xvariable])
ax.plot(pred[xvariable], pred['mean'], '-', color='k', label='{0:3.2f} + {1:3.2f} x'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.']), lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='#D40000', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('log Radiosonde density\n(10,000 km-2)')
sns.despine(ax=ax, offset=1.0, left=True, top=True, right=False)
ax.yaxis.tick_right()
ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_gdp_radiosondedensity.png',
			bbox_inches='tight', transparent=True, dpi=300)

## =============================== ##
## stations by HEX

index_column = 'h3_{0:02d}'.format(HEX_RES)
gdf_hex = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_res{0:d}.shp'.format(HEX_RES)))
#df_iso = gdf_hex.sjoin(gdf_countries, how='left').loc[:, [index_column, 'iso3']]

FORECAST = 'ecmwf'
variable_label = 't2m'
utc_label = 'utc12'
ifile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}.csv'.format(HEX_RES, FORECAST, variable_label, utc_label)
df = pd.read_csv(os.path.join(DATAPATH, ifile))

gdf_hex = gdf_hex.merge(df, on='h3_02', how='outer')
gdf_hex['station_count'] = gdf_hex['station_count'].fillna(0)

cmap = plt.cm.Blues
cmap.set_under('red')
bounds = np.arange(1., 10., 1.)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.0f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.94, 0.16, 0.03, 0.68])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='vertical')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of stations", size='medium')
gdf_hex.plot(ax=ax, alpha=1., column='station_count', lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_stations_hex.png', bbox_inches='tight', dpi=400)

## ==========

index_column = 'h3_{0:02d}'.format(HEX_RES)
gdf_hex = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_res{0:d}.shp'.format(HEX_RES)))
#df_iso = gdf_hex.sjoin(gdf_countries, how='left').loc[:, [index_column, 'iso3']]

FORECAST = 'ecmwf'
variable_label = 'tp'
utc_label = 'daysum'
ifile = 'data_hex_res{0:0d}_{1:s}_{2:s}_{3:s}_subset.csv'.format(HEX_RES, FORECAST, variable_label, utc_label)
df = pd.read_csv(os.path.join(DATAPATH, ifile))

gdf_hex = gdf_hex.merge(df, on='h3_02', how='outer')
gdf_hex['station_count'] = gdf_hex['station_count'].fillna(0)

cmap = plt.cm.Blues
cmap.set_under('red')
bounds = np.arange(1., 10., 1.)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.0f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.94, 0.16, 0.03, 0.68])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='vertical')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of stations", size='medium')
gdf_hex.plot(ax=ax, alpha=1., column='station_count', lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_stations_hex_tp.png', bbox_inches='tight', dpi=400)


## ==========

index_column = 'h3_{0:02d}'.format(HEX_RES)
gdf_hex = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_res{0:d}.shp'.format(HEX_RES)))
#df_iso = gdf_hex.sjoin(gdf_countries, how='left').loc[:, [index_column, 'iso3']]

FORECAST = 'ecmwf_seasonal'
variable_label = 't2m'
ifile = 'data_hex_res{0:0d}_{1:s}_{2:s}.csv'.format(HEX_RES, FORECAST, variable_label)
df = pd.read_csv(os.path.join(DATAPATH, ifile))

gdf_hex = gdf_hex.merge(df, on='h3_02', how='outer')
gdf_hex['station_count'] = gdf_hex['station_count'].fillna(0)

cmap = plt.cm.Blues
cmap.set_under('red')
bounds = np.arange(1., 10., 1.)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.0f'

fig, ax = plt.subplots(figsize=(8,4))
ax2 = fig.add_axes([0.94, 0.16, 0.03, 0.68])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='vertical')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of stations", size='medium')
gdf_hex.plot(ax=ax, alpha=1., column='station_count', lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=1.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='none', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_stations_hex_seasonal.png', bbox_inches='tight', dpi=400)

## =============================== ##
## sea buoys

HEX_RES_OCEAN = 3

gdf_hex_oceans = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_oceans_res{0:d}.shp'.format(HEX_RES_OCEAN)))

ifile = 'buoys_deployment_1985-2020_h3_res{0:d}.csv'.format(HEX_RES_OCEAN)
df_nobs = pd.read_csv(os.path.join(DATAPATH, 'noaa_buoys', ifile))

index_column_ocean = 'h3_{0:02d}'.format(HEX_RES_OCEAN)
dfn = df_nobs.loc[df_nobs['year'].between(2011, 2020), :].groupby(index_column_ocean).mean().reset_index()
gdf = gdf_hex_oceans.merge(dfn, on=index_column_ocean, how='left')

VARIABLE = 'buoy_count'

cmap = plt.cm.jet_r
bounds = np.arange(0., 0.45, 0.05)
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
formatcode = '%.2f'

fig, ax = plt.subplots(figsize=(8,4))
gdf_countries.plot(ax=ax, alpha=0.5, facecolor='grey', lw=0.1, edgecolor='k')
ax2 = fig.add_axes([0.1, 0.95, 0.8, 0.02])
cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
				spacing='uniform', ticks=bounds, boundaries=bounds, format=formatcode,
				extend='max', orientation='horizontal')
cb.ax.tick_params(labelsize='medium')
cb.set_label(label="Number of buoys (mean 2011-2020)", size='medium')
gdf.plot(ax=ax, alpha=1., column=VARIABLE, lw=0.2, cmap=cmap, norm=norm, edgecolor='none', markersize=2.)
gdf_countries.plot(ax=ax, alpha=1., facecolor='#D3D3D3', lw=0.5, edgecolor='k')
ax.set_xlim(-130., 180.)
ax.set_ylim(-60., 75.)
ax.plot(ax.get_xlim(), [-23.5, -23.5], 'k--', linewidth=0.5)
ax.plot(ax.get_xlim(), [23.5, 23.5], 'k--', linewidth=0.5)
ax.set_xlabel(None)
ax.set_ylabel(None)
fig.savefig('./figures/map_hex{0:d}_{1:s}.png'.format(HEX_RES_OCEAN, VARIABLE), bbox_inches='tight', dpi=400)

## =============

index_column = 'h3_{0:02d}'.format(HEX_RES)
index_column_ocean = 'h3_{0:02d}_ocean'.format(HEX_RES_OCEAN)
gdf_hex = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_res{0:d}.shp'.format(HEX_RES)))

# get a list of coastal units
gdf_hex_oceans = gpd.read_file(os.path.join(DATAPATH, 'h3_hexagons', 'h3_hexagons_oceans_res{0:d}.shp'.format(HEX_RES_OCEAN))).rename(columns={'h3_{0:02d}'.format(HEX_RES_OCEAN): index_column_ocean})
gdf_hex['geometry'] = gdf_hex.geometry.buffer(0.1)
gdf_coast = gdf_hex.sjoin(gdf_hex_oceans, how='inner')
gdf_coast = gdf_coast.groupby('h3_{0:02d}'.format(HEX_RES)).count().reset_index().drop(columns=['geometry', 'h3_{0:02d}_ocean'.format(HEX_RES_OCEAN)])
gdf_coast = gdf_hex.merge(gdf_coast, on='h3_{0:02d}'.format(HEX_RES), how='right')
units_coast = gdf_coast['h3_{0:02d}'.format(HEX_RES)].unique()

# calculate mean number of buoys within 1000 km of each coastal unit, also area, and then density
gdf_coast_buffer = gdf_hex.loc[gdf_hex[index_column].isin(units_coast), :].to_crs(epsg=4087)
gdf_coast_buffer['geometry'] = gdf_coast_buffer['geometry'].buffer(1_000_000)
gdf_coast_buffer = gdf_coast_buffer.to_crs(gdf_hex.crs)
gdf_overlap = gdf_coast_buffer.sjoin(gdf_hex_oceans, how='inner')

gdf_ocean_area = gdf_hex_oceans.loc[gdf_hex_oceans[index_column_ocean].isin(gdf_overlap[index_column_ocean].unique()), :].to_crs(epsg=6933)
gdf_ocean_area['area'] = gdf_ocean_area.area
gdf_ocean_area = gdf_ocean_area.to_crs(gdf_hex_oceans.crs)

gdf_overlap = gdf_overlap.merge(dfn.rename(columns={'h3_{0:02d}'.format(HEX_RES_OCEAN): index_column_ocean}), on=index_column_ocean, how='left')
gdf_overlap = gdf_overlap.merge(gdf_ocean_area, on=index_column_ocean, how='left')

cols = ['buoy_count', 'area']
gdf_density = gdf_overlap.groupby(index_column)[cols].sum().reset_index()
gdf_density['buoy_density'] = gdf_density['buoy_count'] / gdf_density['area'] * 1.e12 # buoys per 1000 sqkm

# get iso code of coastal units, and average by country
df_data = pd.read_csv(os.path.join(DATAPATH, 'data_hex_res2_ecmwf_t2m_utc12.csv'))
df_data = df_data.groupby(index_column)['iso3'].first().reset_index()
gdf_density = gdf_density.merge(df_data, on=index_column, how='left')
dfm = gdf_density.groupby('iso3')['buoy_density'].mean().reset_index()

## =============================== ##

# get data on GDP per country
datafile = 'data_countries_weighted_ecmwf_2011-2020_t2m_utc12.csv'
df_gdp = pd.read_csv(os.path.join(DATAPATH, datafile))
dfr = df_gdp.merge(dfm, on=['iso3'], how='left')

dfr['log_gdp_pc_2011_2020'] = np.log(dfr['gdp_pc_2011_2020']).replace([-np.inf, np.inf], np.nan)
dfr['log_density_buoys'] = np.log(dfr['buoy_density']).replace([-np.inf, np.inf], np.nan)
dfr = dfr.sort_values(by='log_gdp_pc_2011_2020', ascending=True)

xvariable = 'log_gdp_pc_2011_2020'
yvariable = 'log_density_buoys'
dfs = dfr.dropna(subset=[xvariable, yvariable])

fig, ax = plt.subplots(figsize=(4,3))
ax.plot(dfs[xvariable], dfs[yvariable], 'o', markersize=2., color='m')
pred, dx = linear_fit_predictions(dfs, yvariable, [xvariable])
ax.plot(pred[xvariable], pred['mean'], '-', color='k', label='{0:3.2f} + {1:3.2f} x'.format(\
	dx.loc['Intercept', 'Coef.'], dx.loc[xvariable, 'Coef.']), lw=2.)
ax.fill_between(pred[xvariable], pred['mean_ci_lower'], pred['mean_ci_upper'], color='magenta', alpha=0.3)
ax.set_xlabel('log GDP pc PPP')
ax.set_ylabel('log Density of sea buoys \nwithin 1,000 km of the coast\n (1,000 km-2)')
sns.despine(ax=ax, offset=1.0, left=False, top=True, right=True)
#ax.yaxis.tick_right()
#ax.yaxis.set_label_position("right")
fig.savefig('./figures/scatter_gdp_buoydensity.pdf',
			bbox_inches='tight', transparent=True, dpi=300)