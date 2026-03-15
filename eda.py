import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 데이터 불러오기
df = pd.read_csv("./data/raw/data_cardiovascular_risk.csv")

print("데이터 크기")
print(df.shape)

print("\n컬럼 목록")
print(df.columns)

print("\n결측치")
print(df.isnull().sum())

print("\n기초 통계")
print(df.describe())

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")

plt.title("Correlation Matrix")
plt.show()