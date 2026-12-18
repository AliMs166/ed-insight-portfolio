# Reconstructing a Thursday forecast

## What was knowable?

For a target week starting Monday, take the last archived report by the end of the previous Thursday in Berlin. Git commit time approximates publication. Use calendar lags 2 through 52, preserving gaps. Features without a historical release are ineligible. For 2026-W24 the report only reached W21 and W22 was required. The pipeline withheld that prediction.

[Feature construction](../features.py) separates the predictors available at each historical issue from the labels available at the current training cutoff. A later correction can update a training label once published. It cannot rewrite the earlier predictors. The scaler and regression coefficients are fitted afresh on eligible rows each week.

## Model selection

[Validation](../validation.py) compares the latest observation, four-week mean, same period 52 weeks earlier, linear regression and Ridge. Two predictor groups and four Ridge penalties give 13 candidate configurations. Of 46 validation forecasts per candidate, 45 had labels available at selection on 25 December 2025.

The winning regression used a penalty of 10 and eight predictors. These describe recent visits, four-week mean and variability, annual lag, two cyclical calendar terms, reporting count and its change. The best baseline was the four-week mean.

## Testing the decision

[Evaluation](../evaluation.py) holds the specifications fixed and expands training as observations arrive. The final 2026 score uses the December snapshot only after predictions have been generated. The reduced error on validation (13.6%) narrowed to 5.28% on test. Weekly errors are correlated, so treating the 48 comparisons as independent would overstate confidence.

[Intervals](../intervals.py) use the 22nd smallest absolute error among the latest 26 eligible historical predictions, with labels available by that issue. Add and subtract this radius from the point forecast. Ridge covered 35 of 48 weeks. Rechecking coverage during changes in participation is a priority for future work.

## Data provenance

Source: Robert Koch Institute and AKTIN registry, [AKTIN data on emergency department length of stay](https://github.com/robert-koch-institut/AKTIN_Daten_zur_Aufenthaltsdauer_in_Notaufnahmen), [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

- [Study snapshot](../data/aktin_20261215T170402Z.csv) contains 362 aggregate weeks from 2020-W01 to 2026-W49. The original Notaufnahme_Aufenthaltsdauer.csv was retrieved on 15 December 2026 at 17:04 UTC and renamed.
- [Release history](../data/releases.csv) extracts weekly means and reporting counts from [upstream revisions](https://github.com/robert-koch-institut/AKTIN_Daten_zur_Aufenthaltsdauer_in_Notaufnahmen/tree/79b8a68823a120e73919be2bfe98603d32c3628a) and adds commit identifiers and timestamps.
- Forecasts, errors and charts are independent calculations. No endorsement by the data providers is implied.
