import pandas as pd
import pytest

from outliers import get_bounds, treat_outliers


def _df():
    return pd.DataFrame(
        {
            "selling_price": [100, 110, 120, 130, 140, 10_000],
            "km_driven": [10, 11, 12, 13, 14, 15],
            "year": [2010, 2011, 2012, 2013, 2014, 2015],
        }
    )


def test_get_bounds_follows_iqr_rule():
    lower, upper = get_bounds(_df(), "selling_price")
    q1, q3 = 112.5, 137.5
    assert lower == pytest.approx(q1 - 1.5 * (q3 - q1))
    assert upper == pytest.approx(q3 + 1.5 * (q3 - q1))


def test_treat_outliers_clips_extreme_price_but_keeps_row_count():
    df = _df()
    _, upper = get_bounds(df, "selling_price")
    out = treat_outliers(df.copy())
    assert len(out) == len(df)
    assert out["selling_price"].max() == pytest.approx(upper)
    assert out["selling_price"].max() < 10_000


def test_treat_outliers_leaves_normal_values_untouched():
    out = treat_outliers(_df())
    assert list(out["km_driven"]) == [10, 11, 12, 13, 14, 15]
