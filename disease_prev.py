'''
Analysis of places with respect to death rate for
research question 1

Runs a pearson t-test for correlation of predictors of death rate
from disease and general health risks using Places data.
'''

from data import (load_deaths, get_annual_deaths, load_places, load_svi,
                  merge_svi, merge_places, merge_all)
from functions import (z_standardize, calc_vif, vif_reduction,
                       calc_correlations, calc_ols)

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

disease_cols = ['DIABETES_AdjPrev', 'OBESITY_AdjPrev', 'CHD_AdjPrev',
                'KIDNEY_AdjPrev', 'BPHIGH_AdjPrev', 'COPD_AdjPrev',
                'CASTHMA_AdjPrev', 'CSMOKING_AdjPrev']
general_cols = ['GHLTH_AdjPrev', 'CHECKUP_AdjPrev', 'LPA_AdjPrev',
                'MHLTH_AdjPrev', 'SLEEP_AdjPrev', 'PHLTH_AdjPrev']
all_cols = disease_cols + general_cols


def disease_correlation(df):
    '''
    Accepts dataframe of places merged with NYT deaths
    to return pearson r and t-test correlation plot.
    '''

    df = df.copy()
    correlation = calc_correlations(df, all_cols, 'death_rate')

    correlation['group'] = 'General health'
    disease_rows = correlation['measure'].isin(disease_cols)

    correlation.loc[disease_rows, 'group'] = 'Disease'
    correlation['measure'] = correlation['measure'].str.replace('_AdjPrev', '')
    # print(correlation.head())

    correlation.to_csv('disease_correlation.csv', index=False)

    plt.figure(figsize=(8, 6))
    sns.barplot(data=correlation, x='pearson_r', y='measure', hue='group',
                dodge=False)
    plt.axvline(0, color='black')
    plt.xlabel('Pearson correlation with COVID-19 deaths per 100,000')
    plt.ylabel('Predictor')
    plt.title('Health measures vs county COVID-19 death rate (2020)')
    plt.savefig('disease_correlation.png', bbox_inches='tight')
    plt.close()


def disease_regression(df):
    '''
    Accepts DataFrame combining NYT deaths with PLACES data
    Returns plot of each predictor as coefficent of multiple
    regression with death_rate as the response
    '''

    model_df = df.copy()
    predictors = disease_cols + ['EP_AGE65']

    model_df = model_df.dropna(subset=predictors + ['death_rate', 'E_TOTPOP'])
    z_df = z_standardize(model_df, predictors)

    vif = calc_vif(z_df, predictors)
    vif.to_csv('disease_vif.csv', index=False)
    print(vif)

    ols, ols_table = calc_ols(z_df, predictors, 'death_rate')
    ols_table.to_csv('disease_ols.csv', index_label='predictor')

    keep, vif_reduced, dropped = vif_reduction(z_df, predictors)
    vif_reduced.to_csv('disease_vif_reduced.csv', index=False)
    print(vif_reduced)
    print(f'Dropped: {dropped}')

    ols_reduced, reduced_table = calc_ols(z_df, keep, 'death_rate')
    reduced_table.to_csv('disease_ols_reduced.csv', index_label='predictor')

    coefs = reduced_table.drop(index='const').sort_values('coef')
    labels = coefs.index.str.replace('_AdjPrev', '')
    labels = labels.str.replace('EP_AGE65', 'Age 65+')

    lower_err = coefs['coef'] - coefs['ci_low']
    upper_err = coefs['ci_high'] - coefs['coef']
    plt.errorbar(coefs['coef'], labels, xerr=[lower_err, upper_err],
                 fmt='o')
    plt.axvline(0, color='black')
    plt.xlabel('Change in deaths per 100,000 (per 1 SD increase)')
    plt.title('Chronic disease and age vs. COVID-19 death rate (2020)')
    plt.savefig('disease_coefficients.png', bbox_inches='tight')
    plt.close()


def main():
    deaths, deaths_na = load_deaths()
    places, places_na = load_places()
    svi, svi_na = load_svi()
    combined_svi = merge_svi(svi, get_annual_deaths(deaths))
    combined_places = merge_places(places, combined_svi)
    combined_all = merge_all(combined_svi, places)

    sns.set_theme()

    disease_correlation(combined_places)
    disease_regression(combined_all)


if __name__ == '__main__':
    main()
