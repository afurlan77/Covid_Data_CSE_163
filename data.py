'''
Data cleaning file
Cleans all three datasets in files folder sequentially
by removing NA and priming for merge.

Includes merging process between deaths data and SVI/Places
respectively to generated combined_places and combined_svi
dataframes.
'''

import pandas as pd
import numpy as np

# Deaths data processing

deaths = pd.read_csv('files/us-counties-2020.csv')
deaths = deaths[['fips', 'deaths']]
deaths_na = deaths.copy()
deaths = deaths.dropna()

annual_deaths = deaths.groupby('fips', as_index=False)['deaths'].max()
annual_deaths['fips'] = annual_deaths['fips'].astype(int)
# print(annual_deaths.head())

# Places data processing

places = pd.read_csv('files/PLACES__County_Data_(GIS_Friendly)_2021.csv')
places = places[['GHLTH_AdjPrev', 'CSMOKING_AdjPrev', 'COPD_AdjPrev',
                 'CHECKUP_AdjPrev', 'CASTHMA_AdjPrev', 'LPA_AdjPrev',
                 'MHLTH_AdjPrev', 'SLEEP_AdjPrev', 'PHLTH_AdjPrev',
                 'CountyFIPS', 'CountyName', 'TotalPopulation']]
places = places.replace('', np.nan)
places_na = places.copy()
places = places.dropna()

places['TotalPopulation'] = (places['TotalPopulation'].
                             str.replace(',', '').astype(int))

combined_places = places.merge(annual_deaths, left_on='CountyFIPS',
                               right_on='fips').drop(columns='fips')
combined_places['death_rate'] = (combined_places['deaths']
                                 / combined_places['TotalPopulation'] * 100)
# print(combined_places.head())

# SVI data processing

svi = pd.read_csv('files/SVI_2020_US_COUNTY.csv')
svi = svi[['COUNTY', 'ST_ABBR', 'FIPS', 'E_TOTPOP', 'RPL_THEMES', 'RPL_THEME1',
           'RPL_THEME2', 'RPL_THEME3', 'RPL_THEME4']]
# svi = svi.dropna()
svi_na = svi.copy()
svi = svi.replace(-999, np.nan).dropna()

combined_svi = svi.merge(annual_deaths, left_on='FIPS',
                         right_on='fips').drop(columns='fips')

combined_svi['death_rate'] = (combined_svi['deaths']/combined_svi['E_TOTPOP'])
combined_svi['death_rate'] *= 100
# print(combined_svi['death_rate'])
