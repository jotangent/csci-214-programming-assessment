import pandas as pd

class BaseColumnTransformer:
    def __init__(self, col):
        self.col = col
    def transform(self, df):
        raise NotImplementedError

class NormalizeColumn(BaseColumnTransformer):
    # TODO: Create a normalized version of the dataframe using (x - min) / (max - min)
    def transform(self, df):
        min = df[self.col].min()
        max = df[self.col].max()
        
        try:
            df[self.col] = df[self.col].map(lambda x: (x - min) / (max - min))
        except ZeroDivisionError:
            raise ZeroDivisionError("max and min are the same.")
        except Exception as e:
            raise e
        return df

class EncodeCategory(BaseColumnTransformer):
    def transform(self, df):
        df[self.col] = df[self.col].astype("category").cat.codes
        return df

# Example
df = pd.DataFrame({"val":[10,20,30], "cat":["A","B","A"]})
norm = NormalizeColumn("val")
enc = EncodeCategory("cat")
df = norm.transform(df)
print(df)
df = enc.transform(df)
print(df)