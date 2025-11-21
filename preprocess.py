import pandas as pd

def load_dataset(path):
    df = pd.read_csv(path)
    return df

def add_effectiveness(df):
    df["effectiveness"] = df["focus_after"] - df["focus_before"]
    df["effectiveness"] = df["effectiveness"].apply(lambda x: max(0, x))
    return df

def encode_features(df):
    df_encoded = pd.get_dummies(df, columns=["break_type", "time_of_day"], drop_first=True)
    return df_encoded
