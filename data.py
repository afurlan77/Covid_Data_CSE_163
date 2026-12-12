'''
Data cleaning file
Cleans all three datasets in files folder
by getting rid of NA and set-up for merge.

Includes merging process between deaths data and SVI/Places
and generates combined_places and combined_svi
dataframe
'''

import pandas as pd
import numpy as np

health_cols = ['GHLTH_AdjPrev', 'CSMOKING_AdjPrev', 'COPD_AdjPrev',
               'CHECKUP_AdjPrev', 'CASTHMA_AdjPrev', 'LPA_AdjPrev',
               'MHLTH_AdjPrev', 'SLEEP_AdjPrev', 'PHLTH_AdjPrev',
               'DIABETES_AdjPrev', 'OBESITY_AdjPrev', 'CHD_AdjPrev',
               'KIDNEY_AdjPrev', 'BPHIGH_AdjPrev']


def load_deaths():
    '''
    Deaths data processing that filters NYT Covid deaths
    data (counts are cumulative)
    Na values and rows without FIPS are dropped
    '''

    deaths = pd.concat([pd.read_csv(f'files/us-counties-{year}.csv')
                        for year in [2020, 2021, 2022]])
    deaths = deaths[['date', 'fips', 'deaths']]
    deaths_na = deaths.copy()
    deaths = deaths.dropna()

    deaths['fips'] = deaths['fips'].astype(int)
    deaths['date'] = pd.to_datetime(deaths['date'])
    deaths = deaths.sort_values('date')

    return deaths, deaths_na


def get_annual_deaths(deaths):
    '''
    Takes deaths data (NYT) and returns
    total deaths at end of year for 2020
    '''
    annual_deaths = (deaths[deaths['date'] <= '2020-12-31']
                     .groupby('fips', as_index=False)['deaths'].last())
    # print(annual_deaths.head())

    return annual_deaths


def load_places():
    '''
    Processes places data (clean NA or missing vlaues)
    Reduces to health_cols (covid risk factors) and
    FIPS/County Name as identifiers
    '''

    places = pd.read_csv('files/PLACES__County_Data_(GIS_Friendly)_2021.csv')
    places = places[health_cols + ['CountyFIPS', 'CountyName']]
    places_na = places.copy()
    places = places.dropna()

    places['CountyFIPS'] = places['CountyFIPS'].astype(int)

    return places, places_na


def load_svi():
    '''
    Processes SVI data (clean NA or missing vlaues)
    Reduces to target columns (rpl themes), population and
    FIPS as identifier
    '''

    svi = pd.read_csv('files/SVI_2020_US_COUNTY.csv')
    svi = svi[['COUNTY', 'ST_ABBR', 'FIPS', 'E_TOTPOP', 'RPL_THEMES',
               'RPL_THEME1', 'RPL_THEME2', 'RPL_THEME3', 'RPL_THEME4',
               'EP_AGE65']]
    svi_na = svi.copy()
    svi = svi.replace(-999, np.nan).dropna()

    svi['FIPS'] = svi['FIPS'].astype(int)

    return svi, svi_na


def merge_svi(svi, annual_deaths):
    '''
    Accepts cleaned SVI data and combines with NYT
    annual deaths
    Returns SVI and deaths data combined
    '''
    combined_svi = svi.merge(annual_deaths, left_on='FIPS',
                             right_on='fips').drop(columns='fips')

    combined_svi['death_rate'] = (combined_svi['deaths'] /
                                  combined_svi['E_TOTPOP'])
    combined_svi['death_rate'] *= 100000
    # print(combined_svi['death_rate'])

    return combined_svi


def merge_places(places, combined_svi):
    '''
    Accepts cleaned PLACES data and combines with NYT
    annual deaths
    Returns PLACES and deaths data combined
    '''

    combined_places = places.merge(combined_svi[['FIPS', 'deaths',
                                                 'death_rate']],
                                   left_on='CountyFIPS',
                                   right_on='FIPS').drop(columns='FIPS')
    # print(combined_places.head())

    return combined_places


def merge_all(combined_svi, places):
    '''
    Accepts combined SVI and cleaned PLACES to combine
    using FIPS score
    Returns dataframe containing all three datasets
    '''

    combined_all = combined_svi.merge(places.drop(columns='CountyName'),
                                      left_on='FIPS',
                                      right_on='CountyFIPS'
                                      ).drop(columns='CountyFIPS')

    return combined_all


def merge_variants(deaths, svi):
    '''
    Accepts the cumulative deaths dataframe and
    cleaned SVI
    Returns SVI data with different dominant strains (original, delta, omicron)
    from all three NYT death rate files.
    '''

    variants = {
        'original': {'start': '2020-03-01', 'end': '2020-12-31'},
        'delta':    {'start': '2021-07-01', 'end': '2021-11-30'},
        'omicron':  {'start': '2021-12-01', 'end': '2022-03-31'}
    }

    variant_deaths = []

    for variant in variants:
        start = variants[variant]['start']
        end = variants[variant]['end']

        start_deaths = (deaths[deaths['date'] <= start]
                        .groupby('fips')['deaths'].last())
        end_deaths = (deaths[deaths['date'] <= end]
                      .groupby('fips')['deaths'].last())

        window = end_deaths - start_deaths

        window[window.isna()] = end_deaths[window.isna()]
        window[window < 0] = 0

        window = window.reset_index()
        window['variant'] = variant

        for row in window.values.tolist():
            variant_deaths.append(row)

    variant_deaths = pd.DataFrame(variant_deaths,
                                  columns=['fips', 'deaths', 'variant'])

    combined_variant = svi.merge(variant_deaths, left_on='FIPS',
                                 right_on='fips')

    combined_variant['death_rate'] = (combined_variant['deaths'] /
                                      combined_variant['E_TOTPOP'] * 100000)

    return combined_variant


def main():
    deaths, deaths_na = load_deaths()
    annual_deaths = get_annual_deaths(deaths)
    places, places_na = load_places()
    svi, svi_na = load_svi()

    combined_svi = merge_svi(svi, annual_deaths)
    combined_places = merge_places(places, combined_svi)
    combined_all = merge_all(combined_svi, places)
    combined_variant = merge_variants(deaths, svi)

    print(combined_svi.shape)
    print(combined_places.shape)
    print(combined_all.shape)
    print(combined_variant.shape)


if __name__ == '__main__':
    main()
