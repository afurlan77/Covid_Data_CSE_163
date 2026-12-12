# ReadME COVID Data Analysis Project

This repository provides code to identify health and lifestyle factors that affected county-level COVID-19 death rates with the aim of answering the following questions:
* Did counties with more chronic disease prevalence have higher COVID-19 death rates in 2020?
* Do social vulnerability scores (CDC SVI) contribute to Covid-19 risk? If so, what most heavily contribute?
* How does the contribution of social vulnerabilities change as the pandemic progressed (by variant: original, delta, omicron)?

### Requirements

Before use, install the following libraries: 
```
pandas
numpy
matplotlib
seaborn
scipy
statsmodels
```
Install via pip for all:
```
pip install pandas numpy matplotlib seaborn scipy statsmodels
```
### Data

Files can be downloaded for use from the following pages:
* NYT Cumulative Covid-19 Deaths by county (get all three years 2020, 2021, 2022): [Here](https://github.com/nytimes/covid-20-data/blob/master/live/us-counties.csv)

* CDC PLACES County Data with GIS Compatibility (for 2021): [Here](https://data.cdc.gov/500-Cities-Places/PLACES-County-Data-GIS-Friendly-Format-2021-releas/kmvs-jkvx/about_data)
* CDC SVI/ATSDR County Data 2020: [Here](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html)

All files should be placed within the folder /files of main

### Orientation

Files (as csv) are stored within \files. All other programs are in the project folder.

|Filename | Description |
| ------------- | ------------- |
| data.py | Data cleaning and loading as well as merging by County FIPS score. Calculates additional variable the annual death_rate  |
| functions.py  | Methods library, contains general statistics functions for use in svi_prev.py, disease_prev.py and variants_prev.py |
| eda_places.py | Function for exploratory data analysis. Creates preliminary visuals of merged PLACES dataset |
| eda_svi.py | Function for exploratory data analysis. Creates preliminary visuals of merged SVI dataset |
| disease_prev.py | Runs Pearson correlation and multiple regression on merged PLACES. Plots results |
| svi_prev.py | Runs Pearson correlation and multiple regression on merged SVI. Runs multiple regression on merged SVI/PLACES/Deaths. Plots results |
| variants_prev.py | Runs Pearson correlation and multiple regression on SVI divided by viral strain. Plots results  |

To use any file either call in terminal as:
```
python (filename).py
python data.py
.
.
.
python variants_prev.py
```
Or run locally through an interpreter of choice (compatible with Python and installations).

### Testing

Repository contains two test files: testing_functions.py and testing_data.py.
Both can be run same as other filetypes.

Testing functions validate that methods in functions.py and data.py are running as expected.
