"""Three fixed forecasting rules and two trainable models."""

RECENT = ["visits_lag_2", "rolling_mean_4", "rolling_std_4"]
EXTENDED = RECENT + ["visits_lag_52", "week_sin", "week_cos",
                     "ed_count_lag_2", "ed_count_change"]
GROUPS = {"recent": RECENT, "extended": EXTENDED}
ALPHAS = (0.1, 1, 10, 100)


def baselines(row):
    """Feature engineering already applied the two-week publication offset."""
    return {
        "latest": row.visits_lag_2,
        "mean_4": row.rolling_mean_4,
        "seasonal": row.visits_lag_52,
    }


def regression(alpha=None):
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(StandardScaler(), model)
