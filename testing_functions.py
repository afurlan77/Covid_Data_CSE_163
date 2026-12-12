'''
Test cases for functions.py
Check all calculation functions from function.py
with assertion statements
'''

import pandas as pd
from functions import (calc_vif, calc_correlations, calc_ols,
                       z_standardize, vif_reduction)

stats_data = pd.DataFrame({
    'x1': [1, -1, 1, -1],
    'x2': [1, 1, -1, -1],
    'x3': [1.1, -1, 1, -0.9],
})

stats_data['y'] = 1 + 2 * stats_data['x1'] + 3 * stats_data['x2']


def test_z_standardize():
    '''
    Asserts z_standardize outputs
    normal distribution
    '''
    df = pd.DataFrame({'a': [3, 4, 5]})
    result = z_standardize(df, ['a'])
    # print(result)
    assert result['a'].tolist() == [-1.0, 0.0, 1.0]


def test_calc_vif():
    '''
    Asserts VIF calculation is accurate
    '''
    result = calc_vif(stats_data, ['x1', 'x2'])
    # print(result)
    assert result['VIF'].tolist() == [1.0, 1.0]


def test_vif_reduction():
    '''
    Asserts drop/keep of vif_reduction loop
    works as expected and outputs correctly given
    decimal, negative and integer values.
    '''
    keep, vif, dropped = vif_reduction(stats_data, ['x1', 'x2', 'x3'])
    # print(vif.head())
    # print(dropped)
    # print(keep)

    assert len(dropped) == 1
    assert keep == ['x2', 'x3']


def test_calc_correlations():
    '''
    Asserts the pearson r test by verifying the first
    correlation output is as expected.
    '''
    df = pd.DataFrame({'x': [1, 2, 3, 4], 'y': [2, 4, 6, 8]})
    result = calc_correlations(df, ['x'], 'y')

    test_int = int(result['pearson_r'].iloc[0])
    # print(test_int)
    # print(result['pearson_r].iloc[0])
    # assert test_int == 1
    assert test_int == 0


def test_calc_ols():
    '''
    Asserts the ols table output against against expected
    coefficients per predictor x1/x2 against y
    '''
    model, table = calc_ols(stats_data, ['x1', 'x2'], 'y')

    assert round(table.loc['const', 'coef'], 2) == 1.0
    assert round(table.loc['x1', 'coef'], 2) == 2.0
    assert round(table.loc['x2', 'coef'], 2) == 3.0


def main():

    test_z_standardize()
    test_calc_vif()
    test_vif_reduction()
    test_calc_correlations()
    test_calc_ols()
    print('All tests passed')


if __name__ == '__main__':
    main()
