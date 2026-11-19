import pandas as pd
import numpy as np

deaths = pd.read_csv('testing/deaths_testing.csv')
deaths = deaths.dropna()

annual_deaths = deaths.groupby('fips', as_index=False)['deaths'].max()
annual_deaths['fips'] = annual_deaths['fips'].astype(int)

assert (annual_deaths.loc[annual_deaths['fips'] == 4444, 'deaths'].item() == 2)


# Places data processing

places = pd.read_csv('testing/places_testing.csv')
places = places.replace('', np.nan)
places = places.dropna()

combined_places = places.merge(annual_deaths, left_on='CountyFIPS',
                               right_on='fips').drop(columns='fips')
combined_places['death_rate'] = (combined_places['deaths']
                                 / combined_places['TotalPopulation'] * 100)

assert (combined_places.loc[combined_places['CountyFIPS'] == 3333,
                            'death_rate'].item() == 10)

# SVI data processing

svi = pd.read_csv('testing/svi_testing.csv')
# svi = svi.dropna()
svi_na = svi.copy()
svi = svi.replace(-999, np.nan).dropna()

combined_svi = svi.merge(annual_deaths, left_on='FIPS',
                         right_on='fips').drop(columns='fips')

combined_svi['death_rate'] = (combined_svi['deaths']/combined_svi['E_TOTPOP'])
combined_svi['death_rate'] *= 100
