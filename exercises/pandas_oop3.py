import pandas as pd

class DataFrameManager:
    def __init__(self, df1, df2):
        self.df1 = df1
        self.df2 = df2

class Merger:
    def __init__(self, key):
        self.key = key
    def merge(self, manager):
        # TODO: Return the merged version of self.df1 and self.df2 based on self.key
        return manager.df1.merge(manager.df2, on=self.key)

class Filter:
    def __init__(self, col, threshold):
        self.col = col
        self.threshold = threshold
    def filter(self, df):
        # TODO: Return a df filtered where self.col > self.threshold
        df = df[df[self.col] > self.threshold]
        return df

# Example
df1 = pd.DataFrame({"id":[1,2,3],"val1":[10,20,30]})
df2 = pd.DataFrame({"id":[1,2,3],"val2":[5,25,35]})
mgr = DataFrameManager(df1, df2)
merger = Merger("id")
flt = Filter("val2", 20)
merged = merger.merge(mgr)
print(flt.filter(merged))