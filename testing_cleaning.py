'''
Test cases for data.py
Check all calculation data (expect load functions) from data.py
with assertion statements

'''

import pandas as pd
import data

deaths = pd.DataFrame({
    'date': pd.to_datetime(['2020-03-01', '2020-12-31', '2021-07-01',
                            '2021-11-30', '2022-03-31']),
    'fips': [1001, 1001, 1001, 1001, 1001],
    'deaths': [0, 50, 80, 120, 200],
})

svi = pd.DataFrame({
    'FIPS': [1001],
    'E_TOTPOP': [100000],
    'RPL_THEMES': [0.5],
})

places = pd.DataFrame({
    'CountyFIPS': [1001],
    'CountyName': ['Autauga'],
    'OBESITY_AdjPrev': [30.0],
})


def test_get_annual_deaths():
    '''
    Verify annual deaths calculation
    '''
    result = data.get_annual_deaths(deaths)
    assert result['deaths'].tolist() == [50]


def test_merge_svi():
    '''
    Verify SVI merge function
    '''
    result = data.merge_svi(svi, data.get_annual_deaths(deaths))
    assert result['deaths'].tolist() == [50]
    assert result['death_rate'].tolist() == [50.0]


def test_merge_places():
    '''
    Verify places merge function
    '''
    combined_svi = data.merge_svi(svi, data.get_annual_deaths(deaths))
    result = data.merge_places(places, combined_svi)
    assert result['death_rate'].tolist() == [50.0]
    assert 'OBESITY_AdjPrev' in result.columns


def test_merge_all():
    '''
    Verify combined merge function
    '''
    combined_svi = data.merge_svi(svi, data.get_annual_deaths(deaths))
    result = data.merge_all(combined_svi, places)
    assert 'RPL_THEMES' in result.columns
    assert 'OBESITY_AdjPrev' in result.columns


def test_merge_variants():
    '''
    Verify cross-years merge + varians of disease
    '''
    result = data.merge_variants(deaths, svi)
    assert result['variant'].tolist() == ['original', 'delta', 'omicron']
    assert result['deaths'].tolist() == [50, 40, 80]


def main():

    test_merge_variants()
    test_merge_all()
    test_merge_places()
    test_merge_svi()
    test_get_annual_deaths()
    print('All tests passed')


if __name__ == '__main__':
    main()
