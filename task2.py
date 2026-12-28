# Data Analysis Project using Pandas

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------
# 1. Import Real World Dataset
# --------------------------------

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

print("\n----- ORIGINAL DATASET -----")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nStatistical Description:")
print(df.describe())
# --------------------------------
# 2. Handle Missing Values
# --------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill missing Embarked with mode
df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)

# Remove Cabin column because it has many missing values
df.drop(columns=['Cabin'], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# --------------------------------
# 3. Remove Duplicate Records
# --------------------------------

print("\nDuplicate Records:")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("\nDataset After Removing Duplicates:")
print(df.shape)

# --------------------------------
# 4. Filter Data
# --------------------------------

print("\nPassengers Older Than 30:")
print(df[df['Age'] > 30][['Name', 'Age', 'Sex']].head())

print("\nSurvived Passengers:")
print(df[df['Survived'] == 1][['Name', 'Age', 'Sex']].head())

# --------------------------------
# 5. Sort Data
# --------------------------------

print("\nPassengers Sorted By Age:")
print(df.sort_values(by='Age', ascending=False)[
    ['Name', 'Age']
].head(10))

# --------------------------------
# 6. Group and Aggregate Data
# --------------------------------

print("\nAverage Age By Gender:")
print(df.groupby('Sex')['Age'].mean())

print("\nSurvival Count By Gender:")
print(df.groupby('Sex')['Survived'].sum())

print("\nPassenger Class Analysis:")
print(df.groupby('Pclass').agg({
    'Age': 'mean',
    'Fare': 'mean',
    'Survived': 'sum'
}))

# --------------------------------
# 7. Relationship Between Variables
# --------------------------------

print("\nCorrelation Between Numerical Variables:")
print(df.select_dtypes(include=np.number).corr())

# --------------------------------
# 8. Data Visualization
# --------------------------------

sns.set_theme(style="whitegrid")

# Graph 1: Survival Count
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Survived')
plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()

# Graph 2: Age Distribution
plt.figure(figsize=(7, 5))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Graph 3: Survival By Gender
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Sex', hue='Survived')
plt.title("Survival Based on Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.show()

# Graph 4: Passenger Class and Fare
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x='Pclass', y='Fare')
plt.title("Passenger Class vs Ticket Fare")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.show()

# Graph 5: Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Heatmap")
plt.show()

# --------------------------------
# 9. Save Cleaned Dataset
# --------------------------------

df.to_csv("cleaned_titanic_data.csv", index=False)

print("\nCleaned dataset saved successfully!")

# --------------------------------
# 10. Data Analysis Summary
# --------------------------------

total = len(df)
survived = df['Survived'].sum()
not_survived = total - survived
survival_rate = (survived / total) * 100

print("\n========== DATA ANALYSIS SUMMARY ==========")

print("Total Passengers:", total)
print("Survived Passengers:", survived)
print("Not Survived Passengers:", not_survived)

print("Survival Rate:", round(survival_rate, 2), "%")

print("\nAverage Passenger Age:", round(df['Age'].mean(), 2))

print("\nAverage Ticket Fare:", round(df['Fare'].mean(), 2))

print("\nSurvival By Gender:")
print(df.groupby('Sex')['Survived'].mean() * 100)

print("\n========== ANALYSIS COMPLETED ==========")