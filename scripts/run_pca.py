"""PCA variance and signed component coefficients."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_excel(ROOT / "data" / "survey_data.xlsx")
cols = [
    c
    for c in df
    if c.startswith(("Satisfaction_", "Facility_", "Impact_")) and c != "Satisfaction_Overall"
]
x = df[cols].to_numpy(float)
z = (x - x.mean(0)) / x.std(0, ddof=1)
pca = PCA().fit(z)
score = pca.transform(z)
coeff = pca.components_.copy()
if coeff[0].sum() < 0:
    coeff[0] *= -1
    score[:, 0] *= -1
if coeff[1, cols.index("Satisfaction_Maintenance")] < 0:
    coeff[1] *= -1
    score[:, 1] *= -1
ratio = pca.explained_variance_ratio_ * 100
cumulative = np.cumsum(ratio)
pd.DataFrame(
    {"component": np.arange(1, 18), "variance_percent": ratio, "cumulative_percent": cumulative}
).to_csv(ROOT / "outputs/tables/pca_variance.csv", index=False)
pd.DataFrame({"item": cols, "PC1_coefficient": coeff[0], "PC2_coefficient": coeff[1]}).to_csv(
    ROOT / "outputs/tables/pca_coefficients.csv", index=False
)
