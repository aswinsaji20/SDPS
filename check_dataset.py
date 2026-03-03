import pandas as pd

data = pd.read_csv("dataset/kc1.csv")

print("First 5 rows:")
print(data.head())

print("\nDataset Info:")
print(data.info())

print("\nClass Distribution:")
print(data['defects'].value_counts())