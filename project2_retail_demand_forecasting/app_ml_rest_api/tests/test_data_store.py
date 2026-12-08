import pandas as pd

from api.data_store import DataStore


def test_finds_kaggle_training_csv_with_an_alternate_name(tmp_path):
    pd.DataFrame({
        "date": ["2017-01-01"],
        "store_nbr": [1],
        "family": ["BEVERAGES"],
        "sales": [12.5],
        "onpromotion": [0],
    }).to_csv(tmp_path / "favorita_data.csv", index=False)

    data = DataStore(tmp_path)

    assert data.available
    assert data.daily(1, "BEVERAGES").loc[0, "y"] == 12.5
