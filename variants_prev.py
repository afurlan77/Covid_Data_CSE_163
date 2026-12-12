'''
Vulnerability analysis by disease variant

Analysis of vulnerability with respect to death rate,
separated by disease variants (delta, omicron, original) for
research question 3

Generates pearson correlation and OLS coefficient plots.
'''

from data import load_deaths, load_svi, merge_variants
from functions import (z_standardize, calc_correlations, calc_ols)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

variants = ['original', 'delta', 'omicron']
variant_names = {'original': 'Original', 'delta': 'Delta',
                 'omicron': 'Omicron'}

theme_cols = ['RPL_THEME1', 'RPL_THEME2', 'RPL_THEME3', 'RPL_THEME4']
theme_names = {'RPL_THEMES': 'Overall SVI',
               'RPL_THEME1': 'Socioeconomic status',
               'RPL_THEME2': 'Household composition & disability',
               'RPL_THEME3': 'Minority status & language',
               'RPL_THEME4': 'Housing type & transportation'}
svi_cols = ['RPL_THEMES'] + theme_cols


def variant_correlation(df):
    '''
    Pearson correlations of the overall SVI and each theme with
    death rate, separately for each variant.
    '''

    corr_tables = []
    for variant in variants:
        variant_df = df[df['variant'] == variant]

        corr = calc_correlations(variant_df, svi_cols, 'death_rate')
        corr['variant'] = variant_names[variant]

        corr_tables.append(corr)

    correlation = pd.concat(corr_tables, ignore_index=True)
    correlation['measure'] = correlation['measure'].map(theme_names)
    correlation.to_csv('variants_correlation.csv', index=False)

    sns.barplot(data=correlation, x='pearson_r', y='measure', hue='variant')
    plt.xlabel('Pearson r with death rate')
    plt.savefig('variants_correlation.png', bbox_inches='tight')
    plt.close()


def variant_regression(df):
    '''
    Regression per disease variant
    '''

    ols_tables = []
    for variant in variants:
        variant_df = df[df['variant'] == variant]
        variant_df = z_standardize(variant_df, ['death_rate'])

        model, table = calc_ols(variant_df, theme_cols, 'death_rate')
        table['variant'] = variant_names[variant]
        table['r_squared'] = model.rsquared

        ols_tables.append(table)

    ols_variants = pd.concat(ols_tables)
    ols_variants.to_csv('variants_ols.csv', index_label='predictor')

    coefs = ols_variants.drop(index='const')
    arrange = {'Original': -0.2, 'Delta': 0, 'Omicron': 0.2}

    plt.figure(figsize=(9, 5))

    for variant, offset in arrange.items():
        var_coefs = coefs[coefs['variant'] == variant]

        y = []
        for name in var_coefs.index:
            y.append(theme_cols.index(name) + offset)

        lower_err = var_coefs['coef'] - var_coefs['ci_low']
        upper_err = var_coefs['ci_high'] - var_coefs['coef']
        plt.barh(y, var_coefs['coef'], height=0.2,
                 xerr=[lower_err, upper_err], label=variant)

    axis_ticks = []
    for col in theme_cols:
        axis_ticks.append(theme_names[col])

    plt.yticks(range(len(theme_cols)), axis_ticks)
    plt.xlabel('Coefficient (standardized death rate)')
    plt.legend()
    plt.savefig('variants_coefficients.png', bbox_inches='tight')
    plt.close()


def main():
    deaths, deaths_na = load_deaths()
    svi, svi_na = load_svi()
    combined_variant = merge_variants(deaths, svi)

    sns.set_theme()

    variant_correlation(combined_variant)
    variant_regression(combined_variant)


if __name__ == '__main__':
    main()
