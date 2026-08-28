# Anticipating Utility Loss in k-Anonymization from Equivalence Class Distribution
 
Experimental code for the research article by Nour El Houda Hachemi,
M2 MIAGE IKSEM, Universite Paris 1 Pantheon-Sorbonne, 2026.
Supervisor: Rebecca Deneckere.
 
## Installation
 
Python 3.12.1 required.
 
```bash
pip install -r requirements.txt
```
 
requirements.txt:
```
pandas==2.2.3
numpy==1.26.4
matplotlib==3.10.3
seaborn==0.13.2
ucimlrepo==0.0.7
```
 
## Data
 
The Diabetes dataset is included in `data/diabetic_data_nettoyé.csv`.
It was preprocessed from UCI id=296: rows with missing values coded as "?" were removed,
and 12 variables were retained.
 
The four other datasets are downloaded automatically via `ucimlrepo`
when running their respective scripts.
 
## Order of execution
 
1. Run the 5 experiment scripts first (any order):
   - `full_experiment_analysis.py`
   - `experiment_adult.py`
   - `experiment_bank.py`
   - `experiment_credit.py`
   - `experiment_census_kdd.py`
2. Run `regression_psmall.py` : requires all 5 result CSV files to be present in `results/`.
3. Run `psmallspeed_vs_anonymspeed.py` : independent, can be run at any point.

The key relationship to observe is `p_small` vs `distortion` across datasets and k values.
 
## Structure
 
```
├── data/
│   └── diabetic_data_nettoyé.csv
├── src/
│   ├── full_experiment_analysis.py
│   ├── experiment_adult.py
│   ├── experiment_bank.py
│   ├── experiment_credit.py
│   ├── experiment_census_kdd.py
│   ├── regression_psmall.py
│   └── psmallspeed_vs_anonymspeed.py
└── results/
    ├── all_results.csv
    ├── all_results_adult.csv
    ├── all_results_bank.csv
    ├── all_results_credit.csv
    └── all_results_census_kdd.csv
```
