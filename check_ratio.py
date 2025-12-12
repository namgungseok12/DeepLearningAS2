import pandas as pd

df = pd.read_csv("ENNI_train.csv")
print(df["group"].value_counts())
print("SLI 비율:", (df["group"] == "SLI").mean())
print("TD  비율:", (df["group"] == "TD").mean())
