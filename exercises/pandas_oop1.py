import pandas as pd

class CSVLoader:
    def __init__(self, path):
        self.path = path
    def load(self):
        return pd.read_csv(self.path)

class DataCleaner:
    def __init__(self, fill_value=0):
        self.fill_value = fill_value
    def clean(self, df):
        # TODO: Returne a df that fills na values with self.fill_value and drop duplicates
        df = df.fillna(self.fill_value).drop_duplicates()
        return df

class Aggregator:
    def __init__(self, group_col):
        self.group_col = group_col
    def aggregate(self, df):
        return df.groupby(self.group_col).mean(numeric_only=True)

# Example
loader = CSVLoader("data.csv")
cleaner = DataCleaner(fill_value=0)
agg = Aggregator("category")
df = loader.load()
df = cleaner.clean(df)
print(agg.aggregate(df))