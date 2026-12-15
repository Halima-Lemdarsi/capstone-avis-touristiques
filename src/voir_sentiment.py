import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 50)

df = pd.read_csv("data/processed/avis.csv")
print(df[["ville", "note_10", "sentiment", "titre"]].head(32762).to_string())
print()
print(df["sentiment"].value_counts())