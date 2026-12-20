# Pocket park satisfaction survey

The analysis uses 361 responses retained after screening (Q29 = 5). Place [survey_data.xlsx](https://github.com/2eternalforever/pomi-pocket-park-satisfaction-modeling/blob/v1.2.0/data/survey_data.xlsx) in `data/` and keep the original column names.

## Run

From the repository root with Python 3.11 or later:

```bash
python -m pip install "numpy>=1.24" "pandas>=2.0" "scipy>=1.10" "scikit-learn>=1.4" "statsmodels>=0.14" "matplotlib>=3.9" "openpyxl>=3.1" "Pillow>=10" "threadpoolctl>=3"
python run.py
```

The scripts in `scripts/` run the factor, PCA, clustering and regression analyses, then check the results against the reported estimates. The scripts in `figures/` produce Figures 1–7.

| Command | Result |
| --- | --- |
| `python run.py analysis` | Tables in `outputs/tables/` and a validation report |
| `python run.py check` | Check existing tables without refitting models |
| `python run.py figures` | Generate 600 dpi PNGs and PDFs in `outputs/figures_v3/` using existing tables |
| `python run.py figures --only 4` | Generate Figure 4 alone |

Running a stage again replaces the corresponding output files.
