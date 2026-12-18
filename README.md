# ED Insight Germany
**Can a weekly forecast beat a four-week average when reports arrive late and get revised?**

[Open the interactive dashboard](https://ed-insight-germany.streamlit.app/) · [Inspect the weekly predictions](docs/forecasts.csv) · [Review the method](docs/method.md) · [See delivery decisions](docs/delivery.md)

I built a forecasting pipeline for weekly visits per participating emergency department in Germany. I reconstructed the reports available each Thursday, compared five forecasting methods and deployed a six-page Streamlit dashboard. This repository lets you repeat the historical experiment offline.

![Ridge reduced mean absolute error by 5.28% over 48 weeks. It won 23 weeks and its intervals covered 72.9% of observations.](assets/backtest.png)

## What the backtest showed

Over 48 eligible weeks in 2026, Ridge cut mean absolute error by **2.20 visits per reporting department per week**. The four-week average was closer in 25 weeks. Three large Ridge gains in weeks 6–8 accounted for more than its net advantage across the entire period.

| Model | Mean absolute error ↓ | Root mean squared error ↓ | Weeks won | Coverage at 80% target |
|---|---:|---:|---:|---:|
| Four-week average | 41.61 | 58.00 | 25 | 77.08% |
| Ridge regression | **39.41** | **52.14** | 23 | 72.92% |

I retained Ridge under the original error criterion and kept the baseline visible for comparison. Both intervals fell short of their target. These retrospective results do not establish future accuracy or staffing savings.

## Explore the project

| Question | Where to look |
|---|---|
| How does demand change over time? | [Demand explorer](https://ed-insight-germany.streamlit.app/explorer) |
| How well did the models perform? | [Model performance](https://ed-insight-germany.streamlit.app/performance) |
| How did I prevent future information entering training? | [Feature construction](features.py) and [time-based tests](tests/test_walk_forward.py) |
| How are new forecasts tracked? | [Read-only operational archive](https://ed-insight-germany.streamlit.app/operational) |

## Reproduce the study

Use Python 3.13 in a fresh virtual environment. Run these commands from the repository root. The replay uses bundled public data and needs no accounts, database or API keys.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The script checks the input hashes, repeats selection and evaluation, compares all 96 model-week rows with the reference CSV and runs 20 tests. Inspect the generated files in selection/ and results/. To rerun only the tests after reproduction, use python -m unittest discover.

## Data and scope

[Robert Koch Institute and AKTIN emergency department registry](https://github.com/robert-koch-institut/AKTIN_Daten_zur_Aufenthaltsdauer_in_Notaufnahmen) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data notes](docs/method.md#data-provenance) describe the archived versions and transformations.

Independent portfolio study by [AliMs166](https://github.com/AliMs166). The reporting departments change over time. The target is a sample average. It cannot establish national totals or demand at a specific hospital. For demonstration only.

**Kurzfassung** · Prognose der wöchentlichen Fallzahlen je meldender Notaufnahme in Deutschland. Der historische Vergleich berücksichtigt Meldeverzug und nachträgliche Datenkorrekturen. Die Ridge-Regression senkte den mittleren absoluten Fehler über 48 Wochen um 5,28 % gegenüber dem gleitenden Vierwochendurchschnitt.
