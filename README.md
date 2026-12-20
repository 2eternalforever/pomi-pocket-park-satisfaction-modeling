# Pocket Park Satisfaction

We asked visitors to rate 17 features of the parks they use and to give a separate overall satisfaction score. We then compared those ratings to see how closely they agreed.

The [survey data](data/survey_data.xlsx) include 361 responses. In 334 cases (92.5%), the average of the 17 ratings rounded to the same score the visitor gave for overall satisfaction.

## Running the analysis

Use Python 3.11 or later. From the project folder, run:

```bash
python -m pip install -r requirements.txt
python run.py
```

The [results](outputs/tables/) are already in the repository. To check them without fitting the models again, run `python run.py check`.
