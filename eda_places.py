'''
Code for the exploratory data analysis of the places data
Uses cleaned data as combined_places (and na-included subset) from data.py

Code to produce heatmaps of highly correlated relationships.
Also gives statistical analsis of quantitative values.
'''

from data import combined_places, places_na

import matplotlib.pyplot as plt
import seaborn as sns

health_cols = ['GHLTH_AdjPrev', 'CSMOKING_AdjPrev', 'COPD_AdjPrev',
               'CHECKUP_AdjPrev', 'CASTHMA_AdjPrev', 'LPA_AdjPrev',
               'MHLTH_AdjPrev', 'SLEEP_AdjPrev', 'PHLTH_AdjPrev']

col_val = combined_places.columns
print(combined_places.shape)
# print(f'{col_val}, number of columns: {list(col_val)}')

'''
Check for missing values retained after cleaning.
Check number of rows taken out.
'''

dropped_vals = len(places_na) - len(places_na.dropna())
# print(f'Number of rows dropped: \n {dropped_vals}')

check = combined_places.isna().sum()
# print(f'Still missing values after filter: \n {check}')

'''
Seven number summary for quantitative vars of interest.
Get statistics for all quantitative export to csv
'''

quantitative = health_cols + ['deaths', 'death_rate']
seven_sum = combined_places[quantitative].describe()
# print(seven_sum)

seven_sum.to_csv("seven_sum_places.csv")

'''
ESA plots, looking for correlation between death rate
and alternat values
'''

sns.set_theme()

# Full correlation plot
corr = combined_places[quantitative].drop(columns='deaths').corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation of PLACES health metrics and COVID-19 death rate')
plt.savefig('places_heatmap.png', bbox_inches='tight')
plt.close()

# Comparative correlation plot, split by disease var vs. gen. var.

fig, (disease, general) = plt.subplots(1, 2, figsize=(12, 5),
                                       layout="constrained")

disease_factor = ['CASTHMA_AdjPrev', 'COPD_AdjPrev', 'CSMOKING_AdjPrev',
                  'death_rate']
disease_corr = (combined_places[disease_factor].corr())

sns.heatmap(disease_corr, annot=True, cmap="coolwarm", ax=disease)
disease.set_title("Correlation with covid death rate vs. lung disease")

general_factor = ['GHLTH_AdjPrev', 'CHECKUP_AdjPrev', 'LPA_AdjPrev',
                  'MHLTH_AdjPrev', 'SLEEP_AdjPrev', 'PHLTH_AdjPrev',
                  'death_rate']
general_corr = (combined_places[general_factor].corr())

sns.heatmap(general_corr, annot=True, cmap="coolwarm", ax=general)
general.set_title("Correlation with covid death rate vs. health qualifiers")

fig.savefig("disease_vs_general.png", bbox_inches="tight")

# death rate vs. general health variable scatterplot

fig2, report = plt.subplots(figsize=(8, 5))

sns.regplot(data=combined_places, x='GHLTH_AdjPrev', y='death_rate',
            line_kws={'color': 'blue'})
plt.xlabel('Adults reporting their health')
plt.ylabel('COVID-19 deaths percentage (%) pop. (2020)')
plt.title('Poor general health vs. COVID-19 death rate by county')
plt.savefig('places_scatter.png', bbox_inches='tight')
plt.close()
