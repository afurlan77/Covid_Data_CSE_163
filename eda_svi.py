'''
Code for the exploratory data analysis of the svi data
Uses cleaned data as combined_svi (and na-included subset svi_na) from data.py

Code to produce bar plot of all RL scores and scatterplot.
Also gives statistical analysis of quantitative values.
'''

from data import load_deaths, get_annual_deaths, load_svi, merge_svi

import seaborn as sns
import matplotlib.pyplot as plt

svi_cols = ['RPL_THEMES', 'RPL_THEME1', 'RPL_THEME2', 'RPL_THEME3',
            'RPL_THEME4']

quantitative = svi_cols + ['E_TOTPOP', 'deaths', 'death_rate']


def check_missing(df, df_na):
    '''
    Check for missing values retained after cleaning.
    Check number of rows taken out.
    '''

    dropped_vals = len(df_na) - len(df_na.dropna())
    # print(f'Number of rows dropped: \n {dropped_vals}')

    check = df.isna().sum()
    # print(f'Still missing values after filter: \n {check}')

    return dropped_vals, check


def summary_stats(df):
    '''
    Seven number summary for quantitative vars of interest.
    Get statistics for all quantitative export to csv
    '''

    seven_sum = df[quantitative].describe().drop('count')
    # print(seven_sum)

    seven_sum.to_csv("seven_sum_svi.csv")


def plot_scatter(df):
    '''
    Scatterplot of relationship between Covid-19 mediated death rate
    and total RPL Themes
    '''

    sns.regplot(data=df, x='RPL_THEMES', y='death_rate',
                line_kws={'color': 'blue'})
    plt.xlabel('Overall SVI level (0 to 1)')
    plt.ylabel('COVID-19 deaths per 100,000')
    plt.title('Overall social vulnerability vs. COVID-19 death rate by county')
    plt.savefig('svi_scatter.png', bbox_inches='tight')
    plt.close()


def plot_bar(df):
    '''
    Generates bar plot of pearson correlation between each SVI
    RPL theme and the death_rate
    '''

    corr = df[svi_cols].corrwith(df['death_rate'])
    corr.index = ['Overall', 'Socioeconomic', 'Household',
                  'Minority status', 'Housing & transport']
    corr.plot.bar(rot=30)
    plt.ylabel('Correlation with COVID-19 death rate')
    plt.title('Correlation of each SVI theme with COVID-19 death rate')
    plt.savefig('svi_bar.png', bbox_inches='tight')
    plt.close()


def main():
    deaths, deaths_na = load_deaths()
    svi, svi_na = load_svi()
    combined_svi = merge_svi(svi, get_annual_deaths(deaths))

    sns.set_theme()

    check_missing(combined_svi, svi_na)
    summary_stats(combined_svi)
    plot_scatter(combined_svi)
    plot_bar(combined_svi)


if __name__ == '__main__':
    main()
