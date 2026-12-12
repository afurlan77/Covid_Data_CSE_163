'''
Shared analysis functions
Callable functions for Z-standardization, VIF calculation, Pearson correlation
and OLS regression for multiple variables.
'''

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import pearsonr


def z_standardize(data, cols):
    '''
    Accepts dataset and retained columns
    Returns a copy of the data with columns as z-scores for mean (0, 1).

    Returns normalized version of data.
    '''

    out = data.copy()
    for col in cols:
        out[col] = (out[col] - out[col].mean()) / out[col].std()
    return out


def calc_vif(data, cols):
    '''
    Accepts a data set and target columns (predictors).
    Returns a DataFrame of each column (predictor) and its
    Variance Inflation Factor (VIF)
    '''
    X = sm.add_constant(data[cols])

    vif_values = []
    for i in range(1, X.shape[1]):
        vif_values.append(variance_inflation_factor(X.values, i))

    return pd.DataFrame({'predictor': cols, 'VIF': vif_values})


def calc_correlations(data, cols, target):
    '''
    Accepts a dataframe, columns of predictors and the response
    variable. Runs a Pearson r and t-test for correlations between
    response and column.

    Returns correlations results as a DataFrame.
    '''

    alpha = 0.05 / len(cols)

    rows = []
    for col in cols:
        r, p = pearsonr(data[col], data[target])
        rows.append({
            'measure': col,
            'pearson_r': r,
            'p_value': p,
            'significant': p < alpha,
        })

    return pd.DataFrame(rows).sort_values('pearson_r', ascending=False)


def vif_reduction(data, cols, threshold=10):
    '''
    Accepts a dataframe and columns (predictors).
    Has a default VIF threshold at 10 (looser threshold).

    Progressively drops the predictor with the highest VIF
    above threshold. Returns a list of retained predictors (keep),
    dataframe of VIF, and removed predictors (drop).

    '''
    keep = list(cols)
    dropped = []
    vif = calc_vif(data, keep)

    while vif['VIF'].max() > threshold:
        worst = vif.loc[vif['VIF'].idxmax(), 'predictor']
        keep.remove(worst)
        dropped.append(worst)
        vif = calc_vif(data, keep)

    return keep, vif, dropped


def calc_ols(data, cols, target):

    '''
    Accepts a dataframe, columns (predictors) and a target
    (response). Runs multiple linear regression.

    Returns the model and a Bonferroni correction
    dataframe with derived p_values and confidence intervals.
    '''

    X = sm.add_constant(data[cols])
    y = data[target]

    model = sm.OLS(y, X).fit()
    print(model.summary())

    alpha = 0.05 / len(cols)
    ci = model.conf_int(alpha=alpha)

    table = pd.DataFrame({
        'coef': model.params,
        'ci_low': ci[0],
        'ci_high': ci[1],
        'p_value': model.pvalues,
    })

    return model, table
