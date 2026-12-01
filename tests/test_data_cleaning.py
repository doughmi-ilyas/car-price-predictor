import numpy as np
import pandas as pd

from data_cleaning import add_brand_model, drop_duplicates, impute_missing, replace_empty


def _cars():
    return pd.DataFrame(
        {
            "name": ["Maruti Swift Dzire VDI", "Hyundai i20 Sportz", "Maruti Swift Dzire VDI"],
            "year": [2014.0, np.nan, 2014.0],
            "km_driven": [80000.0, 45000.0, 80000.0],
            "fuel": ["Diesel", "Petrol", "Diesel"],
            "seller_type": ["Individual", "Dealer", "Individual"],
            "owner": ["First Owner", "", "First Owner"],
        }
    )


def test_brand_model_keeps_first_two_words_and_drops_name():
    df = add_brand_model(_cars())
    assert list(df["bm"]) == ["Maruti Swift", "Hyundai i20", "Maruti Swift"]
    assert "name" not in df.columns


def test_replace_empty_turns_blank_strings_into_nan():
    df = replace_empty(_cars())
    assert df["owner"].isna().sum() == 1


def test_impute_missing_uses_median_and_mode():
    df = impute_missing(replace_empty(_cars()))
    assert df.isna().sum().sum() == 0
    assert df.loc[1, "year"] == 2014.0
    assert df.loc[1, "owner"] == "First Owner"


def test_drop_duplicates_removes_identical_rows():
    assert len(drop_duplicates(_cars())) == 2
