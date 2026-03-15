import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. 데이터 불러오기
# =========================
df = pd.read_csv("/Users/admin/Desktop/practice_cardiovascular_risk/data/raw/data_cardiovascular_risk.csv.csv")

print("데이터 크기")
print(df.shape)

print("\n컬럼 목록")
print(df.columns)

print("\n데이터 미리보기")
print(df.head())

# =========================
# 2. 결측치 확인
# =========================
print("\n결측치 개수")
print(df.isnull().sum())

# 결측치 비율
missing_ratio = df.isnull().mean() * 100
print("\n결측치 비율 (%)")
print(missing_ratio)

# =========================
# 3. 결측치 처리
# =========================

# 숫자형 컬럼 → 평균으로 채우기
numeric_cols = df.select_dtypes(include=["int64","float64"]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# 문자형 컬럼 → 최빈값
categorical_cols = df.select_dtypes(include=["object"]).columns
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\n결측치 처리 후")
print(df.isnull().sum())

# =========================
# 4. 이상치 탐지 (Boxplot)
# =========================

plt.figure(figsize=(12,6))
sns.boxplot(data=df[numeric_cols])

plt.xticks(rotation=90)
plt.title("Outlier Detection (Boxplot)")

plt.savefig("plots/outlier_boxplot.png")   # ← 추가

plt.show()

# =========================
# 5. 이상치 제거 (IQR 방법)
# =========================

def remove_outliers_iqr(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        
        data = data[(data[col] >= lower) & (data[col] <= upper)]
        
    return data

df_clean = remove_outliers_iqr(df, numeric_cols)

print("\n이상치 제거 전 데이터 크기:", df.shape)
print("이상치 제거 후 데이터 크기:", df_clean.shape)

# =========================
# 6. 상관관계 분석
# =========================

plt.figure(figsize=(10,8))
sns.heatmap(df_clean.corr(numeric_only=True), annot=True, cmap="coolwarm")

plt.title("Correlation Matrix")

plt.savefig("plots/correlation_heatmap.png")   # ← 여기 추가

plt.show()

# =========================
# 7. 전처리된 데이터 저장
# =========================

df_clean.to_csv("data/processed/clean_data.csv", index=False)

print("\n전처리 완료 → data/processed/clean_data.csv 저장됨")