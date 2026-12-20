# Pocket Park Satisfaction

We asked visitors to rate 17 features of the parks they use and to give a separate overall satisfaction score. We then compared those ratings to see how closely they agreed.

The [survey data](https://github.com/2eternalforever/pomi-pocket-park-satisfaction-modeling/blob/v1.2.0/data/survey_data.xlsx) include 361 responses. In 334 cases (92.5%), the average of the 17 ratings rounded to the same score the visitor gave for overall satisfaction.

## Running the analysis

Download [survey_data.xlsx](https://github.com/2eternalforever/pomi-pocket-park-satisfaction-modeling/raw/refs/tags/v1.2.0/data/survey_data.xlsx) and save it as `data/survey_data.xlsx` in the project folder.

With Python 3.11 or later, run:

```bash
python -m pip install "numpy>=1.24" "pandas>=2.0" "scipy>=1.10" "scikit-learn>=1.4" "statsmodels>=0.14" "matplotlib>=3.9" "openpyxl>=3.1" "Pillow>=10" "threadpoolctl>=3"
python run.py
```

Results are saved in `outputs/tables/` and plots in `outputs/figures_v3/`.

<details>
<summary>MIT License</summary>

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

</details>
