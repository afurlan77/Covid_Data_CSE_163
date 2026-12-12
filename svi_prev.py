'''
Social vulnerability prevalence to answer
research question 2

Contains functions and main call to get data tables
and plots of SVI behavior
'''

from data import (load_deaths, get_annual_deaths, load_places, load_svi,
                  merge_svi, merge_all)
from functions import (calc_vif, calc_correlations, calc_ols,
                       z_standardize, vif_reduction)

import matplotlib.pyplot as plt
import seaborn as sns

theme_cols = ['RPL_THEME1', 'RPL_THEME2', 'RPL_THEME3', 'RPL_THEME4']
theme_names = {'RPL_THEMES': 'Overall SVI',
               'RPL_THEME1': 'Socioeconomic status',
               'RPL_THEME2': 'Household composition & disability',
               'RPL_THEME3': 'Minority status & language',
               'RPL_THEME4': 'Housing type & transportation'}

disease_cols = ['DIABETES_AdjPrev', 'OBESITY_AdjPrev', 'CHD_AdjPrev',
                'KIDNEY_AdjPrev', 'BPHIGH_AdjPrev', 'COPD_AdjPrev',
                'CASTHMA_AdjPrev', 'CSMOKING_AdjPrev']


def svi_correlation(df):
    '''
    Accepts a DataFrame of vulnerability data combined with
    death rate. Returns barplot of strongest
    correlated predictors with RPL_THEMES
    '''

    correlation = calc_correlations(df, ['RPL_THEMES'] + theme_cols,
                                    'death_rate')
    # print(correlation['head'])
    correlation['measure'] = correlation['measure'].map(theme_names)
    # print(correlation['measure'])
    correlation.to_csv('svi_correlation.csv', index=False)

    sns.barplot(data=correlation, x='pearson_r', y='measure')
    plt.xlabel('Pearson r with death rate')
    plt.savefig('svi_correlation.png', bbox_inches='tight')
    plt.close()


def theme_regression(df):
    '''
    Accepts a dataframe of vulnerability index (combined with NYT deaths)
    and returns a coefficients plot comparing influence on death rate.
    '''

    vif_themes = calc_vif(df, theme_cols)
    vif_themes.to_csv('svi_vif_themes.csv', index=False)
    # print(vif_themes)

    ols_themes, themes_table = calc_ols(df, theme_cols, 'death_rate')
    themes_table.to_csv('svi_ols_themes.csv', index_label='predictor')

    coefs = themes_table.drop(index='const').sort_values('coef')
    labels = coefs.index.map(theme_names)
    # print(labels)

    lower_err = coefs['coef'] - coefs['ci_low']
    upper_err = coefs['ci_high'] - coefs['coef']

    plt.errorbar(coefs['coef'], labels, xerr=[lower_err, upper_err],
                 fmt='o')

    plt.xlabel('Difference in deaths per 100,000')
    plt.savefig('svi_coefficients_themes.png', bbox_inches='tight')
    plt.close()


def combined_regression(df):
    '''
    Accepts a dataframe of SVI, PLACES and NYT deaths together
    and outputs a influence plot of mulitple linear
    regression output

    Returns coefficients_combined visualization
    '''

    model_df = df.copy()
    predictors = theme_cols + disease_cols

    model_df = model_df.dropna(subset=predictors + ['death_rate'])
    z_df = z_standardize(model_df, predictors)

    vif_combined = calc_vif(z_df, predictors)
    vif_combined.to_csv('vif_combined.csv', index=False)
    # print(vif_combined)

    ols_combined, combined_table = calc_ols(z_df, predictors, 'death_rate')
    combined_table.to_csv('ols_combined.csv', index_label='predictor')
    # print(combined_table.head())

    keep, vif_reduced, dropped = vif_reduction(z_df, predictors)
    vif_reduced.to_csv('vif_combined_reduced.csv', index=False)
    # print(vif_reduced)
    # print(f'Dropped: {dropped}')

    ols_reduced, reduced_table = calc_ols(z_df, keep, 'death_rate')
    reduced_table.to_csv('ols_combined_reduced.csv', index_label='predictor')

    coefs = reduced_table.drop(index='const').sort_values('coef')

    labels = []
    for name in coefs.index:
        if name in theme_names:
            labels.append(theme_names[name])
        else:
            labels.append(name.replace('_AdjPrev', ''))

    # print(labels)

    coefs['position'] = range(len(coefs))
    coefs['is_theme'] = coefs.index.isin(theme_cols)

    themes = coefs[coefs['is_theme']]
    diseases = coefs[~coefs['is_theme']]

    plt.errorbar(themes['coef'], themes['position'],
                 xerr=[themes['coef'] - themes['ci_low'],
                       themes['ci_high'] - themes['coef']],
                 fmt='o', label='SVI theme')
    plt.errorbar(diseases['coef'], diseases['position'],
                 xerr=[diseases['coef'] - diseases['ci_low'],
                       diseases['ci_high'] - diseases['coef']],
                 fmt='o', label='Chronic disease (PLACES)')

    plt.yticks(coefs['position'], labels)
    plt.xlabel('Change in deaths per 100,000 (normalized)')
    plt.legend()
    plt.savefig('coefficients_combined.png', bbox_inches='tight')
    plt.close()


def main():
    deaths, deaths_na = load_deaths()
    places, places_na = load_places()
    svi, svi_na = load_svi()
    combined_svi = merge_svi(svi, get_annual_deaths(deaths))
    combined_all = merge_all(combined_svi, places)

    df = combined_svi.copy()

    svi_correlation(df)
    theme_regression(df)
    combined_regression(combined_all)


if __name__ == '__main__':
    main()
