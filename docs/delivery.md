# From question to deployment

**Decision to support** — Can a planning analyst see a weekly demand estimate, its uncertainty and the data available when it was issued?

I scoped this independent project around a reproducible historical comparison and a separate live archive. I used AI assistance for coding and testing. The public code covers the historical comparison. The hosted system runs separately.

~~~mermaid
flowchart LR
  A[Public RKI releases] --> B[Archived reports]
  B --> C[Thursday replay]
  C --> D[Model selection and backtest]
  D --> E[Streamlit study pages]
  A --> F[Scheduled GitHub Actions]
  F --> G[(Neon PostgreSQL)]
  G --> H[Read-only forecast page]
~~~

| Risk | Delivery decision | Acceptance evidence |
|---|---|---|
| Future revisions inflate accuracy | Rebuild each information cutoff | [Tests change unpublished values](../tests/test_evaluation.py) |
| Reporting delays | Require the exact input week | W24 excluded from both models |
| Overconfidence | Display observed interval coverage | 35 of 48 Ridge intervals covered |
| Duplicate weekly forecasts | Reuse the issued record on retries | Repeated runs left one forecast at sign-off |
| Public writes | Separate scheduled ingestion from read-only display | Verified read-only access across four archive tables |
| Data loss | Rehearse restoration into a fresh database | Restored 363 observations and one forecast, then compared every row |

At deployment review on 18 December 2026, all six pages loaded and 173 tests passed in the full application. The live forecast had no observed outcome yet. The public study has its own smaller test suite. The frozen study and the updating operational archive intentionally cover different dates.
