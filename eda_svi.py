'''
Code for the exploratory data analysis of the svi data
Uses cleaned data as combined_svi (and na-included subset svi_na) from data.py

Code to produce bar plot of all RL scores and scatterplot.
Also gives statistical analysis of quantitative values.
'''

from data import combined_svi, svi_na

import seaborn as sns
import matplotlib.pyplot as plt

svi_cols = ['RPL_THEMES', 'RPL_THEME1', 'RPL_THEME2', 'RPL_THEME3',
            'RPL_THEME4']

'''
Check for missing values retained after cleaning.
Check number of rows taken out.
'''

dropped_vals = len(svi_na) - len(svi_na.dropna())
# print(f'Number of rows dropped: \n {dropped_vals}')

check = combined_svi.isna().sum()
# print(f'Still missing values after filter: \n {check}')

'''
Seven number summary for quantitative vars of interest.
Get statistics for all quantitative export to csv
'''

quantitative = svi_cols + ['E_TOTPOP', 'deaths', 'death_rate']
seven_sum = combined_svi[quantitative].describe().drop('count')
# print(seven_sum)

seven_sum.to_csv("seven_sum_svi.csv")


'''
ESA plots, looking for correlation between death rate
and alternat values
'''

sns.set_theme()

# Barplot

sns.regplot(data=combined_svi, x='RPL_THEMES', y='death_rate',
            line_kws={'color': 'blue'})
plt.xlabel('Overall SVI level (0 to 1)')
plt.ylabel('COVID-19 death rate (%)')
plt.title('Overall social vulnerability vs. COVID-19 death rate by county')
plt.savefig('svi_scatter.png', bbox_inches='tight')
plt.close()

# Scatterplot

corr = combined_svi[svi_cols].corrwith(combined_svi['death_rate'])
corr.index = ['Overall', 'Socioeconomic', 'Household',
              'Minority status', 'Housing & transport']
corr.plot.bar(rot=30)
plt.ylabel('Correlation with COVID-19 death rate')
plt.title('Correlation of each SVI theme with COVID-19 death rate')
plt.savefig('svi_bar.png', bbox_inches='tight')
plt.close()
