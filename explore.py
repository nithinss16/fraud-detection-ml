import pandas as pd

# Load the dataset
df = pd.read_csv('creditcard.csv')

# Basic info
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nClass distribution (0=Normal, 1=Fraud):")
print(df['Class'].value_counts())

print("\nFraud percentage:")
fraud_pct = df['Class'].value_counts(normalize=True) * 100
print(fraud_pct)

print("\nAny missing values?")
print(df.isnull().sum().sum())
