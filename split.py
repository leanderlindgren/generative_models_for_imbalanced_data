import pandas as pd

def split(
        data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    X_0 = (data[data["y"] == 0]).loc[:, data.columns != "y"]
    X_1 = (data[data["y"] == 1]).loc[:, data.columns != "y"]
    X = data.loc[:, data.columns != "y"]

    return X_0, X_1, X