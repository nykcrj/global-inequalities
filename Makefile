.PHONY: figures clean

figures:
	#python3 ./p07_plot_cross-section.py
	python3 ./p07_explain_variation.py
	#python3 ./p08_plot_time-series.py
	#python3 ./p09_plot_maps.py
	#python3 ./p10_plot_frequencies.py
	#python3 ./p11_plot_fsoi.py
	#python3 ./p12_plot_national_forecasts_wmo.py

rename:
	mkdir -p figures_final
	cp ./figures/map_countries_corr_d01.png ./figures_final/figure_01a.png
	cp ./figures/scatter_coloured_log_gdp_pc_2011_2020_corr_d01_dots_oneplot.pdf ./figures_final/figure_01b.pdf
	cp ./figures/lines_incomegroup_wide.pdf ./figures_final/figure_01c.pdf
	cp ./figures/bars_robustness_vertical.pdf ./figures_final/figure_02a.pdf
	cp ./figures/map_countries_corr_d01_tp_horizontal.png ./figures_final/figure_02b.png
	cp ./figures/lines_incomegroup_tp.pdf ./figures_final/figure_02c.pdf
	cp ./figures/timeseries_incomegroups_10yr_windows_wide.pdf ./figures_final/figure_03a.pdf
	cp ./figures/bars_NH-SH.pdf ./figures_final/figure_03b.pdf
	cp ./figures/bars_tropics-extratropics.pdf ./figures_final/figure_03c.pdf
	cp ./figures/bars_variance_decomposition.pdf ./figures_final/figure_04a.pdf
	cp ./figures/scatter_gdp_stationdensity.png ./figures_final/figure_04b1.png
	cp ./figures/scatter_gdp_radiosondedensity.png ./figures_final/figure_04b2.png
	cp ./figures/map_density_2011-2020.png ./figures_final/figure_04c.png
	cp ./figures/map_points_radiosondes_2011-2020.png ./figures_final/figure_04d.png
	cp ./figures/violins_incomegroup_2011-2020_stations_frequency.pdf ./figures_final/figure_05a.pdf
	cp ./figures/violins_incomegroup_2011-2020_radiosondes_frequency.pdf ./figures_final/figure_05b.pdf
	cp ./figures/scatter_fsoi_kull.pdf ./figures_final/figure_05c.pdf
	cp ./figures/bars_national_forecast_wmo.pdf ./figures_final/figure_05d.pdf
	cp ./figures/map_income_group.png ./figures_final/figure_S01.png
	cp ./figures/map_countries_corr_analysis_d01.png ./figures_final/figure_S02a.png
	cp ./figures/scatter_log_gdp_pc_2011_2020_corr_analysis_d01.pdf ./figures_final/figure_S02b.pdf
	cp ./figures/map_countries_corr_d01_gfs.png ./figures_final/figure_S03a.png
	cp ./figures/scatter_log_gdp_pc_2011_2020_corr_d01_gfs.pdf ./figures_final/figure_S03b.pdf
	cp ./figures/map_countries_corr_d01_sp.png ./figures_final/figure_S04a.png
	cp ./figures/lines_incomegroup_sp.pdf ./figures_final/figure_S04b.pdf
	cp ./figures/map_countries_corr_m6_seasonal.png ./figures_final/figure_S05a.png
	cp ./figures/lines_incomegroup_seasonal.pdf ./figures_final/figure_S05b.pdf
	cp ./figures/map_regions.png ./figures_final/figure_S06a.png
	cp ./figures/scatter_log_gdp_pc_2015_corr_d01_regions.pdf ./figures_final/figure_S06b.pdf
	cp ./figures/scatter_log_gdp_pc_2015_corr_d01_regions_countries.pdf ./figures_final/figure_S06c.pdf
	cp ./figures/scatter_hdi_corr_d01.pdf ./figures_final/figure_S07a.pdf
	cp ./figures/scatter_totwealth_corr_d01.pdf ./figures_final/figure_S07b.pdf
	cp ./figures/map_countries_rmsess_d01.png ./figures_final/figure_S08a.png
	cp ./figures/scatter_log_gdp_pc_2011_2020_rmsess_d01.pdf ./figures_final/figure_S08b.pdf
	cp ./figures/map_countries_rpss_q5_d01.png ./figures_final/figure_S09a.png
	cp ./figures/scatter_log_gdp_pc_2011_2020_rpss_q5_d01.pdf ./figures_final/figure_S09b.pdf
	cp ./figures/map_countries_bias_d01.png ./figures_final/figure_S10a.png
	cp ./figures/scatter_log_gdp_pc_2011_2020_bias_d01.pdf ./figures_final/figure_S10b.pdf
	cp ./figures/timeseries_high_low_horizontal_lags.pdf ./figures_final/figure_S11a.pdf
	cp ./figures/boxplot_incomegroups_early_vs_late_bygroup.pdf ./figures_final/figure_S11b.pdf
	cp ./figures/bars_income.pdf ./figures_final/figure_S11c.pdf
	cp ./figures/bars_income_median.pdf ./figures_final/figure_S11d.pdf
	cp ./figures/timeseries_hemispheres_10yr_windows_all.pdf ./figures_final/figure_S12a.pdf
	cp ./figures/timeseries_hemispheres_10yr_windows_extratropics_analysis.pdf ./figures_final/figure_S12b.pdf
	cp ./figures/bars_NH.pdf ./figures_final/figure_S13a.pdf
	cp ./figures/bars_SH.pdf ./figures_final/figure_S13b.pdf
	cp ./figures/bars_extratropics.pdf ./figures_final/figure_S13c.pdf
	cp ./figures/bars_tropics.pdf ./figures_final/figure_S13d.pdf
	cp ./figures/map_points_stations_nobs_2011-2020.png ./figures_final/figure_S14a.png
	cp ./figures/map_points_radiosondes_nobs_2011-2020.png ./figures_final/figure_S14b.png
	cp ./figures/map_hex3_buoy_count.png ./figures_final/figure_S15.png
	cp ./figures/scatter_gdp_buoydensity.pdf ./figures_final/figure_S16.pdf
	cp ./figures/bars_variance_decomposition_robustness.pdf ./figures_final/figure_S18.pdf

all:
	make figures
	make rename

clean:
	find ./figures -type f \
		! -name 'map_regions.png' \
		! -name 'map_income_group.png' \
		-delete