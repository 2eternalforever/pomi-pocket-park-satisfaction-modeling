<h1 align="center">Pocket Park Satisfaction</h1>

<p align="center">How closely do visitors’ ratings of individual park features match their overall satisfaction?</p>

<p align="center">
  <a href="data/survey_data.xlsx"><img alt="361 responses" src="https://img.shields.io/badge/Responses-361-376D86?style=flat-square"></a>
  <a href="outputs/tables/pca_variance.csv"><img alt="17 survey items" src="https://img.shields.io/badge/Rating_items-17-B45352?style=flat-square"></a>
  <a href="figures/"><img alt="7 figures" src="https://img.shields.io/badge/Figures-7-28766C?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/Code-MIT-495872?style=flat-square"></a>
</p>

<p align="center">
  <a href="#findings">Findings</a> ·
  <a href="#reproduce-the-analysis">Quick start</a> ·
  <a href="#figure-guide">Figure guide</a> ·
  <a href="outputs/tables/">Results</a> ·
  <a href="https://doi.org/10.5281/zenodo.23473218">Zenodo v1.2.0</a>
</p>

## Findings

For **334 of 361 respondents (92.5%)**, rounding the mean of 17 ratings reproduced their answer to the separate overall satisfaction question. This close agreement matters when interpreting the regression results. The models measure how well responses within the same questionnaire agree. Their performance in other parks or populations remains untested.

<p align="center">
  <a href="outputs/figures/Figure_7_preview.png"><img src="outputs/figures/Figure_7_preview.png" width="650" alt="Principal component analysis. The first component explains 54.1% of variance. Higher overall satisfaction scores cluster toward the right of the score plot."></a>
</p>

<p align="center"><sub>Principal component analysis · Archived plot from v1.2.0 · The current workflow presents these results in Figure 5.</sub></p>

The first principal component explains **54.1%** of the variation across the 17 ratings. All 17 coefficients point in the same direction, consistent with a shared tendency to rate park features higher or lower.

[Variance explained](outputs/tables/pca_variance.csv) · [Component coefficients](outputs/tables/pca_coefficients.csv) · [Holdout results](outputs/tables/holdout_metrics.csv)

## Reproduce the analysis

Use Python 3.11 or later. The [workbook](data/survey_data.xlsx) contains the 361 responses retained after respondents selected 5 on the self-reported care item (Q29). Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py
```

| To run one stage | Command |
| :--- | :--- |
| Fit models and regenerate the tables | `python run.py analysis` |
| Check the existing tables against the reported results | `python run.py check` |
| Draw all seven figures from the existing tables | `python run.py figures` |
| Draw a single figure | `python run.py figures --only 5` |

Each run replaces the matching output files. The [validation report](validation/numerical_validation.json) records the numerical checks.

## Figure guide

| Figures | Content | Source |
| :--- | :--- | :--- |
| 1–2 | Survey design and analysis workflow | [flow.py](figures/flow.py) |
| 3–4 | Visitor characteristics, park use and attribute ratings | [data.py](figures/data.py#L231) |
| 5 | Principal components and visitor clusters | [data.py](figures/data.py#L383) |
| 6–7 | Regression diagnostics and model comparisons | [data.py](figures/data.py#L591) |

The [figure script](figures/make_figures.py) writes 600 dpi PNGs and PDFs to `outputs/figures_v3/`. The [archived figures](outputs/figures/) use the earlier numbering.

<details>
<summary><strong>Analysis scripts</strong></summary>

- [Reliability and factor analysis](scripts/run_structure.py)
- [Principal component analysis](scripts/run_pca.py)
- [Cluster comparisons](scripts/run_cluster_checks.py)
- [Regression and nested cross-validation](scripts/run_models.py)
- [Out-of-bag permutation importance](scripts/oob_importance.py)
- [Numerical checks](scripts/check_against_manuscript.py)

</details>
