# Complete Guide: Exploratory Data Analysis for Churn Prediction

## Table of Contents

1. [What is Churn?](#what-is-churn)
2. [Types of Churn](#types-of-churn)
3. [Why Churn Matters](#why-churn-matters)
4. [Business Rules for EDA](#business-rules-for-eda)
5. [Patterns to Look For](#patterns-to-look-for)
6. [Step-by-Step Analysis](#step-by-step-analysis)
7. [Churn Metrics](#churn-metrics)
8. [Business Hypotheses](#business-hypotheses)

---

## What is Churn?

### Definition

**Churn** (or **attrition rate**) is the metric that measures **customer loss** over a given period. In the credit card / banking context:

- **Active Customer (Existing Customer)**: Continues using the bank's services
- **Churned Customer (Attrited Customer)**: Cancelled their card or ended the relationship

### Practical Examples

```
If a bank has 10,000 customers at the start of the year and
loses 500 customers during the year:

Churn Rate = (500 / 10,000) × 100 = 5%
```

### Why Do Customers Leave? (Common Reasons)

1. **Dissatisfaction with service**
2. **Better offers from competitors**
3. **Lack of engagement** (not using the card)
4. **Personal financial difficulties**
5. **Poor customer support**
6. **High fees / interest rates**
7. **Lack of benefits / rewards**

---

## Types of Churn

### 1. **Voluntary Churn**

Customer actively decides to leave (cancels the card)

- Motivation: Dissatisfaction, better offers, life change

### 2. **Involuntary Churn**

Bank terminates the relationship

- Motivation: Delinquency, fraud, prolonged inactivity

### 3. **Behavioural Churn** (Our Focus)

Customer is still formally a customer, but has **stopped using** the service

- Signals: Zero transactions, increasing inactivity

---

## Why Churn Matters

### Financial Impact

#### 1. **Customer Acquisition Cost (CAC)**

```
Marketing + Sales + Onboarding Costs
─────────────────────────────────────
       Number of New Customers

Average cost: $200 – $500 per customer in the banking sector
```

#### 2. **Customer Lifetime Value (CLV)**

```
CLV = (Average Monthly Revenue × Profit Margin) × Average Lifetime

Example:
- Monthly revenue: $50 (fees + interest)
- Margin: 40%
- Average lifetime: 5 years (60 months)

CLV = ($50 × 0.4) × 60 = $1,200
```

#### 3. **Cost of Losing a Customer**

```
Real Cost = CAC + Lost CLV + Replacement Cost

If CAC = $300 and CLV = $1,200:
Real Loss = $1,500 per customer!
```

#### 4. **The Golden Rule of Churn**

> **Retaining an existing customer costs 5–7× LESS than acquiring a new one**

### Benefits of Preventing Churn

- ✅ Reduced marketing costs
- ✅ Increased recurring revenue
- ✅ Higher Lifetime Value (LTV)
- ✅ Improved brand reputation
- ✅ More stable customer base

---

## Business Rules for EDA

### Rule 1: **Risk Segmentation**

Classify customers into churn-risk groups:

```python
# Example segmentation
def classify_churn_risk(row):
    """
    Business rule to classify churn risk
    """
    risk_score = 0

    # Inactivity is a strong indicator
    if row['Months_Inactive_12_mon'] >= 4:
        risk_score += 3
    elif row['Months_Inactive_12_mon'] >= 2:
        risk_score += 2

    # Low transaction volume
    if row['Total_Trans_Ct'] < 30:
        risk_score += 2

    # Sharp drop in transactions (Q4 vs Q1)
    if row['Total_Ct_Chng_Q4_Q1'] < 0.5:
        risk_score += 2

    # Low relationship count with bank
    if row['Total_Relationship_Count'] <= 2:
        risk_score += 1

    # Classification
    if risk_score >= 6:
        return 'High Risk'
    elif risk_score >= 3:
        return 'Medium Risk'
    else:
        return 'Low Risk'
```

### Rule 2: **Observation Window**

```
┌─────────────────┬──────────────┬──────────────┐
│    History      │ Observation  │  Prediction  │
│  (6–12 months)  │  (Current)   │   (Future)   │
└─────────────────┴──────────────┴──────────────┘

Our dataset: 12-month observation window
Target: Current status (Churned or Retained)
```

### Rule 3: **Engagement Metrics**

A "healthy" customer should have:

- **At least 1 transaction per month** (Total_Trans_Ct > 12/year)
- **Inactivity < 2 months** per year
- **Credit utilisation between 10–80%** (not too low, not too high)
- **Bank contacts < 4/year** (many contacts = problems)

### Rule 4: **RFM Adapted for Cards**

```
R = Recency  (How recent was the last transaction)
F = Frequency (How many transactions were made)
M = Monetary  (Total amount spent)

In our context:
R → Months_Inactive_12_mon (inverse)
F → Total_Trans_Ct
M → Total_Trans_Amt
```

### Rule 5: **Early Warning Signs**

🚨 **Red Flags for Imminent Churn:**

1. Growing inactivity (> 3 months without using)
2. Drop of >50% in transactions (Total_Ct_Chng_Q4_Q1 < 0.5)
3. Revolving balance = 0 (not using revolving credit)
4. Multiple contacts with customer service (unresolved issues)
5. High credit limit + low usage (customer has credit but doesn't use it)

---

## Patterns to Look For in EDA

### 1. **Demographic Patterns**

#### Age (Customer_Age)

```python
# Questions:
# - Is there an age group with higher churn?
# - Do young people (18–30) churn more than older ones (60+)?
# - Is middle age (40–50) more stable?

# Suggested analysis:
age_groups = pd.cut(df['Customer_Age'], bins=[0, 30, 40, 50, 60, 100],
                    labels=['Young', 'Adult', 'Middle-aged', 'Senior', 'Elderly'])
churn_by_age = df.groupby(age_groups)['Attrition_Flag'].apply(
    lambda x: (x == 'Attrited Customer').mean()
)
```

**Hypothesis**: Younger customers may churn more (they try more banks)

#### Gender (Gender)

```python
# Question: Is there a churn difference between men and women?
churn_by_gender = df.groupby('Gender')['Attrition_Flag'].value_counts(normalize=True)
```

#### Dependents (Dependent_count)

```python
# Hypothesis: Customers with more dependents are more stable
# (established family, less likely to switch banks)
```

#### Education (Education_Level)

```python
# Hypothesis: More educated customers are more demanding
# They may compare more offers and churn more easily
```

#### Marital Status (Marital_Status)

```python
# Hypothesis: Married customers are more stable than single/divorced
```

#### Income (Income_Category)

```python
# Hypothesis: Low income → higher fee sensitivity → higher churn
# High income → more options → may churn for better benefits
```

---

### 2. **Behavioural Patterns** (MOST IMPORTANT!)

#### Inactivity (Months_Inactive_12_mon)

```python
# GOLDEN RULE: Inactivity is the STRONGEST predictor of churn!

# Critical analysis:
inactive_analysis = df.groupby('Months_Inactive_12_mon').agg({
    'Attrition_Flag': lambda x: (x == 'Attrited Customer').mean(),
    'CLIENTNUM': 'count'
}).rename(columns={'Attrition_Flag': 'Churn_Rate', 'CLIENTNUM': 'Count'})

# Question: From how many inactive months does churn spike?
# Typical threshold: 3–4 months
```

**Expected Pattern:**

```
0–1 months inactive  → Churn ~5%   (Active customer)
2–3 months inactive  → Churn ~20%  (Watch out)
4–5 months inactive  → Churn ~50%  (High risk)
6+ months inactive   → Churn ~80%  (Imminent churn)
```

#### Transaction Frequency (Total_Trans_Ct)

```python
# Customers with fewer transactions have higher churn

# Analysis:
trans_quartiles = pd.qcut(df['Total_Trans_Ct'], q=4, labels=['Q1-Low', 'Q2', 'Q3', 'Q4-High'])
churn_by_trans = df.groupby(trans_quartiles)['Attrition_Flag'].apply(
    lambda x: (x == 'Attrited Customer').mean()
)

# Hypothesis: Q1 (low usage) → Very high churn
#             Q4 (high usage) → Very low churn
```

**Business Threshold:**

- < 20 transactions/year = Customer at risk
- < 10 transactions/year = Churn almost certain

#### Transaction Value (Total_Trans_Amt)

```python
# It's not just HOW MANY times they use it, but HOW MUCH they spend

# Create combined metric:
df['Avg_Trans_Value'] = df['Total_Trans_Amt'] / df['Total_Trans_Ct']

# Question: Do customers who spend less per transaction churn more?
```

#### Behaviour Change (Total_Ct_Chng_Q4_Q1)

```python
# CRITICAL PATTERN: A sharp drop in usage signals imminent churn!

# Analysis:
df['Behavior_Change'] = pd.cut(df['Total_Ct_Chng_Q4_Q1'],
                               bins=[0, 0.5, 0.8, 1.2, 100],
                               labels=['Sharp Drop', 'Drop', 'Stable', 'Growth'])

# Hypothesis:
# - Drop >50% (ratio < 0.5) → Very high churn risk
# - Growth → Very low churn risk
```

**Business Rule:**

```
Total_Ct_Chng_Q4_Q1 < 0.5  → RED ALERT (customer disengaging)
Total_Ct_Chng_Q4_Q1 > 1.5  → Healthy customer (increasing usage)
```

#### Bank Contacts (Contacts_Count_12_mon)

```python
# DUAL PATTERN:
# 1. Many contacts = Customer with problems → May churn
# 2. Zero contacts + inactivity = Already disengaged → Will churn

# Analysis:
contact_churn = df.groupby('Contacts_Count_12_mon')['Attrition_Flag'].apply(
    lambda x: (x == 'Attrited Customer').mean()
)

# Questions:
# - 0 contacts → Ghost customer?
# - 5+ contacts → Unresolved problems?
```

---

### 3. **Credit Patterns**

#### Utilisation Rate (Avg_Utilization_Ratio)

```python
# U-SHAPED PATTERN: Too low OR too high = problem!

# Low utilisation (< 10%)
# → Customer not using the card → Will cancel

# High utilisation (> 80%)
# → Financial difficulties → May default or switch

# Ideal: 20–50% (customer uses it, but with headroom)

# Analysis:
df['Utilization_Category'] = pd.cut(df['Avg_Utilization_Ratio'],
                                    bins=[0, 0.1, 0.3, 0.6, 0.8, 1.0],
                                    labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
```

#### Credit Limit (Credit_Limit)

```python
# Hypothesis 1: Very low limit → Customer dissatisfied → Churn
# Hypothesis 2: High limit + low usage → Under-utilisation → Churn

# Create metric:
df['Credit_Usage_Efficiency'] = df['Total_Revolving_Bal'] / df['Credit_Limit']
```

#### Revolving Balance (Total_Revolving_Bal)

```python
# Balance = 0 → Customer not using revolving credit
# May indicate they pay in full (debit-like behaviour) or don't use it

# Cross with Total_Trans_Ct:
# - High balance + High transactions = Healthy active customer
# - Zero balance + Low transactions = Churn risk
```

---

### 4. **Relationship Patterns**

#### Bank Relationships (Total_Relationship_Count)

```python
# KEY PATTERN: More products = Greater "stickiness"

# Products may include:
# - Current account
# - Savings account
# - Loan
# - Insurance
# - Investments

# Analysis:
relationship_churn = df.groupby('Total_Relationship_Count')['Attrition_Flag'].apply(
    lambda x: (x == 'Attrited Customer').mean()
)

# Hypothesis:
# - 1–2 products → High churn (easy to leave)
# - 5–6 products → Low churn (deeply integrated)
```

**Cross-Selling Rule:**

```
Customer with only 1 product = 50% chance of churn
Customer with 4+ products   = 10% chance of churn

Each additional product increases retention by ~15%
```

#### Customer Tenure (Months_on_book)

```python
# J-SHAPED PATTERN:
# - New customers (0–12 months) → High churn (still testing)
# - Established customers (36+ months) → Low churn (already loyal)

# Analysis:
tenure_groups = pd.cut(df['Months_on_book'],
                       bins=[0, 12, 24, 36, 48, 100],
                       labels=['New', 'Young', 'Established', 'Veteran', 'Loyal'])
```

**Typical Churn Curve:**

```
Month 1–6:   Churn 15–20% (critical period)
Month 7–12:  Churn 10–15%
Month 13–24: Churn 8–10%
Month 25+:   Churn 3–5%  (loyal customers)
```

---

### 5. **Product Patterns**

#### Card Type (Card_Category)

```python
# Categories: Blue, Silver, Gold, Platinum

# Hypothesis:
# - Blue (basic) → Higher churn (low commitment)
# - Gold/Platinum (premium) → Lower churn (better benefits)

# Analysis:
card_churn = df.groupby('Card_Category')['Attrition_Flag'].apply(
    lambda x: (x == 'Attrited Customer').mean()
)

# Cross with Income_Category:
# Gold with low income → may be burdened by annual fee → Churn
```

---

## Step-by-Step Analysis

### **STEP 1: Univariate Analysis**

#### A. Target Variable

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data/bank_data.csv')

# 1. Churn Distribution
print("=" * 50)
print("TARGET VARIABLE ANALYSIS: CHURN")
print("=" * 50)

churn_counts = df['Attrition_Flag'].value_counts()
churn_pct = df['Attrition_Flag'].value_counts(normalize=True) * 100

print("\nAbsolute Distribution:")
print(churn_counts)
print("\nPercentage Distribution:")
print(churn_pct)

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Countplot
sns.countplot(data=df, x='Attrition_Flag', ax=axes[0])
axes[0].set_title('Churn Distribution (Count)')
axes[0].set_xlabel('Customer Status')
axes[0].set_ylabel('Count')

# Pie chart
churn_pct.plot(kind='pie', autopct='%1.1f%%', ax=axes[1])
axes[1].set_title('Churn Distribution (%)')
axes[1].set_ylabel('')

plt.tight_layout()
plt.show()

# INTERPRETATION:
# If churn < 10%: Very imbalanced dataset (may need SMOTE)
# If churn 10–30%: Moderate imbalance
# If churn > 30%: Serious business problem!
```

#### B. Numerical Features

```python
# 2. Descriptive Statistics
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols.remove('CLIENTNUM')  # Remove ID column

print("\n" + "=" * 50)
print("DESCRIPTIVE STATISTICS — NUMERICAL FEATURES")
print("=" * 50)
print(df[numeric_cols].describe())

# 3. Distributions
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    if idx < len(axes):
        df[col].hist(bins=30, ax=axes[idx], edgecolor='black')
        axes[idx].set_title(f'Distribution: {col}')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

# 4. Detect Outliers (Boxplots)
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    if idx < len(axes):
        df.boxplot(column=col, ax=axes[idx])
        axes[idx].set_title(f'Boxplot: {col}')

plt.tight_layout()
plt.show()
```

#### C. Categorical Features

```python
# 5. Categorical Analysis
categorical_cols = ['Gender', 'Education_Level', 'Marital_Status',
                    'Income_Category', 'Card_Category']

print("\n" + "=" * 50)
print("CATEGORICAL FEATURES ANALYSIS")
print("=" * 50)

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())
    print(f"\nProportion (%):")
    print(df[col].value_counts(normalize=True) * 100)
    print("-" * 50)

# Visualisations
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()

for idx, col in enumerate(categorical_cols):
    df[col].value_counts().plot(kind='bar', ax=axes[idx])
    axes[idx].set_title(f'Distribution: {col}')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Count')
    axes[idx].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()
```

---

### **STEP 2: Bivariate Analysis (Target vs Features)**

#### A. Target vs Numerical

```python
# 6. Comparison: Churned vs Retained (Numerical Features)

print("\n" + "=" * 50)
print("COMPARISON: CHURNED vs RETAINED")
print("=" * 50)

# Separate groups
churned = df[df['Attrition_Flag'] == 'Attrited Customer']
retained = df[df['Attrition_Flag'] == 'Existing Customer']

# Group statistics
comparison = pd.DataFrame({
    'Churned_Mean': churned[numeric_cols].mean(),
    'Retained_Mean': retained[numeric_cols].mean(),
    'Difference': churned[numeric_cols].mean() - retained[numeric_cols].mean(),
    'Difference_%': ((churned[numeric_cols].mean() - retained[numeric_cols].mean()) /
                     retained[numeric_cols].mean() * 100)
})

print(comparison.sort_values('Difference_%', ascending=False))

# Visualisation: Overlapping Distributions
key_features = ['Months_Inactive_12_mon', 'Total_Trans_Ct', 'Total_Trans_Amt',
                'Total_Relationship_Count', 'Contacts_Count_12_mon',
                'Avg_Utilization_Ratio', 'Total_Ct_Chng_Q4_Q1']

fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.ravel()

for idx, col in enumerate(key_features):
    if idx < len(axes):
        # Overlapping histograms
        axes[idx].hist(retained[col], bins=30, alpha=0.5, label='Retained', color='green')
        axes[idx].hist(churned[col], bins=30, alpha=0.5, label='Churned', color='red')
        axes[idx].set_title(f'{col}')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
        axes[idx].legend()

plt.tight_layout()
plt.show()

# Comparative Boxplots
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.ravel()

for idx, col in enumerate(key_features):
    if idx < len(axes):
        df.boxplot(column=col, by='Attrition_Flag', ax=axes[idx])
        axes[idx].set_title(f'{col} by Status')
        axes[idx].set_xlabel('Status')
        axes[idx].set_ylabel(col)

plt.tight_layout()
plt.show()
```

#### B. Target vs Categorical

```python
# 7. Churn Rate by Category

print("\n" + "=" * 50)
print("CHURN RATE BY CATEGORY")
print("=" * 50)

for col in categorical_cols:
    print(f"\n{col}:")
    churn_rate = df.groupby(col)['Attrition_Flag'].apply(
        lambda x: (x == 'Attrited Customer').mean() * 100
    ).sort_values(ascending=False)
    print(churn_rate)
    print("-" * 50)

# Visualisations
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()

for idx, col in enumerate(categorical_cols):
    churn_rate = df.groupby(col)['Attrition_Flag'].apply(
        lambda x: (x == 'Attrited Customer').mean() * 100
    )
    churn_rate.plot(kind='bar', ax=axes[idx], color='coral')
    axes[idx].set_title(f'Churn Rate by {col}')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Churn Rate (%)')
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].axhline(y=df['Attrition_Flag'].apply(
        lambda x: x == 'Attrited Customer').mean() * 100,
        color='red', linestyle='--', label='Overall Average')
    axes[idx].legend()

plt.tight_layout()
plt.show()
```

---

### **STEP 3: Multivariate Analysis**

#### A. Correlations

```python
# 8. Correlation Matrix

# Create numeric target variable
df['Churn_Binary'] = (df['Attrition_Flag'] == 'Attrited Customer').astype(int)

# Correlation
correlation_matrix = df[numeric_cols + ['Churn_Binary']].corr()

# Visualisation
plt.figure(figsize=(14, 12))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=1)
plt.title('Correlation Matrix (including Churn)')
plt.tight_layout()
plt.show()

# Correlation with Churn specifically
churn_correlation = correlation_matrix['Churn_Binary'].sort_values(ascending=False)
print("\n" + "=" * 50)
print("CORRELATION WITH CHURN")
print("=" * 50)
print(churn_correlation)

# Top correlated features
top_positive = churn_correlation[churn_correlation > 0].head(6)
top_negative = churn_correlation[churn_correlation < 0].head(6)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

top_positive.plot(kind='barh', ax=axes[0], color='red')
axes[0].set_title('Top Features: Positive Correlation with Churn')
axes[0].set_xlabel('Correlation')

top_negative.plot(kind='barh', ax=axes[1], color='green')
axes[1].set_title('Top Features: Negative Correlation with Churn')
axes[1].set_xlabel('Correlation')

plt.tight_layout()
plt.show()
```

#### B. Cross-Tabulation Analysis

```python
# 9. Cross Analysis: Card_Category × Income_Category

cross_tab = pd.crosstab(df['Card_Category'], df['Income_Category'],
                        values=df['Churn_Binary'], aggfunc='mean') * 100

print("\n" + "=" * 50)
print("CHURN RATE: Card_Category × Income_Category")
print("=" * 50)
print(cross_tab)

# Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(cross_tab, annot=True, fmt='.1f', cmap='RdYlGn_r',
            cbar_kws={'label': 'Churn Rate (%)'})
plt.title('Churn Rate by Card Type and Income Category')
plt.xlabel('Income Category')
plt.ylabel('Card Type')
plt.tight_layout()
plt.show()
```

---

### **STEP 4: Behavioural Pattern Analysis**

#### A. RFM Segmentation

```python
# 10. RFM Analysis for Cards

# R = Recency (inverse of inactivity)
df['Recency_Score'] = pd.cut(df['Months_Inactive_12_mon'],
                              bins=[0, 1, 2, 4, 12],
                              labels=[4, 3, 2, 1])  # Lower inactivity = higher score

# F = Frequency
df['Frequency_Score'] = pd.qcut(df['Total_Trans_Ct'], q=4,
                                labels=[1, 2, 3, 4])  # Quartiles

# M = Monetary
df['Monetary_Score'] = pd.qcut(df['Total_Trans_Amt'], q=4,
                               labels=[1, 2, 3, 4])  # Quartiles

# RFM Score (simple sum)
df['RFM_Score'] = (df['Recency_Score'].astype(int) +
                   df['Frequency_Score'].astype(int) +
                   df['Monetary_Score'].astype(int))

# Segments
def rfm_segment(score):
    if score >= 10:
        return 'Champions'
    elif score >= 8:
        return 'Loyal'
    elif score >= 6:
        return 'At Risk'
    else:
        return 'Lost'

df['RFM_Segment'] = df['RFM_Score'].apply(rfm_segment)

# Churn rate by segment
rfm_churn = df.groupby('RFM_Segment')['Churn_Binary'].mean() * 100
print("\n" + "=" * 50)
print("CHURN RATE BY RFM SEGMENT")
print("=" * 50)
print(rfm_churn.sort_values(ascending=False))

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Segment distribution
df['RFM_Segment'].value_counts().plot(kind='bar', ax=axes[0], color='skyblue')
axes[0].set_title('Customer Distribution by RFM Segment')
axes[0].set_xlabel('Segment')
axes[0].set_ylabel('Number of Customers')
axes[0].tick_params(axis='x', rotation=45)

# Churn rate
rfm_churn.plot(kind='bar', ax=axes[1], color='coral')
axes[1].set_title('Churn Rate by RFM Segment')
axes[1].set_xlabel('Segment')
axes[1].set_ylabel('Churn Rate (%)')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()
```

#### B. Trend Analysis (Q4 vs Q1)

```python
# 11. Behaviour Change Analysis

# Categorise change
df['Behavior_Trend'] = pd.cut(df['Total_Ct_Chng_Q4_Q1'],
                               bins=[0, 0.5, 0.8, 1.2, 10],
                               labels=['Sharp Drop', 'Slight Drop',
                                       'Stable', 'Growth'])

trend_churn = df.groupby('Behavior_Trend')['Churn_Binary'].mean() * 100
print("\n" + "=" * 50)
print("CHURN RATE BY BEHAVIOUR TREND")
print("=" * 50)
print(trend_churn)

# Visualisation
plt.figure(figsize=(10, 6))
trend_churn.plot(kind='bar', color=['red', 'orange', 'yellow', 'green'])
plt.title('Churn Rate by Behaviour Trend (Q4 vs Q1)')
plt.xlabel('Trend')
plt.ylabel('Churn Rate (%)')
plt.axhline(y=df['Churn_Binary'].mean() * 100, color='black',
            linestyle='--', label='Overall Average')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

---

## Churn Metrics

### Basic Metrics

#### 1. **Churn Rate**

```python
def calculate_churn_rate(df, period='total'):
    """
    Calculate churn rate.

    Args:
        df: DataFrame
        period: 'total', 'monthly', 'quarterly'

    Returns:
        Churn rate as a percentage
    """
    total_customers = len(df)
    churned_customers = len(df[df['Attrition_Flag'] == 'Attrited Customer'])

    churn_rate = (churned_customers / total_customers) * 100

    return churn_rate

# Usage
churn_rate = calculate_churn_rate(df)
print(f"Churn Rate: {churn_rate:.2f}%")
```

**Interpretation:**

- < 5%: Excellent
- 5–10%: Good
- 10–20%: Attention needed
- \> 20%: Critical

#### 2. **Retention Rate**

```python
def calculate_retention_rate(df):
    """
    Calculate retention rate (inverse of churn)
    """
    churn_rate = calculate_churn_rate(df)
    retention_rate = 100 - churn_rate

    return retention_rate

retention_rate = calculate_retention_rate(df)
print(f"Retention Rate: {retention_rate:.2f}%")
```

#### 3. **Customer Lifetime (Average Lifetime)**

```python
def calculate_avg_lifetime(df):
    """
    Calculate average customer lifetime.

    Formula: 1 / Churn Rate (as decimal)
    """
    churn_rate_decimal = calculate_churn_rate(df) / 100

    if churn_rate_decimal > 0:
        avg_lifetime_months = 1 / churn_rate_decimal
        avg_lifetime_years = avg_lifetime_months / 12
        return avg_lifetime_months, avg_lifetime_years
    else:
        return float('inf'), float('inf')

months, years = calculate_avg_lifetime(df)
print(f"Average Lifetime: {months:.1f} months ({years:.1f} years)")
```

**Example:**

```
If Churn Rate = 10% per year
Lifetime = 1 / 0.10 = 10 years

If Churn Rate = 20% per year
Lifetime = 1 / 0.20 = 5 years
```

#### 4. **Churn Velocity**

```python
def analyze_churn_velocity(df):
    """
    Analyses how many inactive months precede churn
    """
    churned = df[df['Attrition_Flag'] == 'Attrited Customer']

    avg_inactive_months = churned['Months_Inactive_12_mon'].mean()
    median_inactive_months = churned['Months_Inactive_12_mon'].median()

    print(f"Inactive months (mean) before churn: {avg_inactive_months:.1f}")
    print(f"Inactive months (median) before churn: {median_inactive_months:.1f}")

    return avg_inactive_months, median_inactive_months

analyze_churn_velocity(df)
```

---

### Advanced Metrics

#### 5. **Churn Probability Score (CPS)**

```python
def calculate_churn_probability_score(row):
    """
    Calculates churn probability based on business rules.

    Score from 0–100 (higher = greater risk)
    """
    score = 0

    # Inactivity (weight 30)
    if row['Months_Inactive_12_mon'] >= 4:
        score += 30
    elif row['Months_Inactive_12_mon'] >= 2:
        score += 15
    elif row['Months_Inactive_12_mon'] >= 1:
        score += 5

    # Transactions (weight 25)
    if row['Total_Trans_Ct'] < 20:
        score += 25
    elif row['Total_Trans_Ct'] < 40:
        score += 15
    elif row['Total_Trans_Ct'] < 60:
        score += 5

    # Behaviour change (weight 20)
    if row['Total_Ct_Chng_Q4_Q1'] < 0.5:
        score += 20
    elif row['Total_Ct_Chng_Q4_Q1'] < 0.8:
        score += 10

    # Relationship count (weight 15)
    if row['Total_Relationship_Count'] <= 2:
        score += 15
    elif row['Total_Relationship_Count'] <= 3:
        score += 8

    # Utilisation (weight 10)
    if row['Avg_Utilization_Ratio'] == 0:
        score += 10
    elif row['Avg_Utilization_Ratio'] < 0.1:
        score += 5

    return min(score, 100)  # Cap at 100

# Apply
df['Churn_Probability_Score'] = df.apply(calculate_churn_probability_score, axis=1)

# Categorise risk
df['Churn_Risk_Category'] = pd.cut(df['Churn_Probability_Score'],
                                    bins=[0, 30, 60, 100],
                                    labels=['Low', 'Medium', 'High'])

# Validate against real target
risk_validation = df.groupby('Churn_Risk_Category')['Churn_Binary'].mean() * 100
print("\n" + "=" * 50)
print("RISK SCORE VALIDATION")
print("=" * 50)
print(risk_validation)
```

#### 6. **Early Warning Score**

```python
def calculate_early_warning_score(df):
    """
    Identifies early signs of churn in active customers
    """
    # Active customers exhibiting risk signals
    at_risk = df[
        (df['Attrition_Flag'] == 'Existing Customer') &
        (
            (df['Months_Inactive_12_mon'] >= 2) |
            (df['Total_Ct_Chng_Q4_Q1'] < 0.7) |
            (df['Total_Trans_Ct'] < 30) |
            (df['Contacts_Count_12_mon'] >= 4)
        )
    ]

    print(f"\nCustomers with Warning Signs: {len(at_risk)}")
    print(f"% of Active Base: {len(at_risk) / len(df[df['Attrition_Flag'] == 'Existing Customer']) * 100:.1f}%")

    return at_risk

at_risk_customers = calculate_early_warning_score(df)
```

---

## Business Hypotheses

### Hypotheses to Test in EDA

#### **H1: Inactivity Predicts Churn**

```python
# Hypothesis: Customers with 3+ inactive months have a churn rate >50%

inactive_3plus = df[df['Months_Inactive_12_mon'] >= 3]
churn_rate_inactive = (inactive_3plus['Churn_Binary'].mean()) * 100

print(f"Churn Rate (3+ months inactive): {churn_rate_inactive:.1f}%")
# Expected result: > 50%
```

#### **H2: Transaction Drop Indicates Disengagement**

```python
# Hypothesis: Drop >50% in transactions (Q4 vs Q1) → Churn >40%

sharp_decline = df[df['Total_Ct_Chng_Q4_Q1'] < 0.5]
churn_rate_decline = (sharp_decline['Churn_Binary'].mean()) * 100

print(f"Churn Rate (>50% transaction drop): {churn_rate_decline:.1f}%")
# Expected result: > 40%
```

#### **H3: Low Relationship Count = Low Loyalty**

```python
# Hypothesis: Customers with 1–2 products have 3× more churn than those with 5+ products

low_relationship = df[df['Total_Relationship_Count'] <= 2]['Churn_Binary'].mean() * 100
high_relationship = df[df['Total_Relationship_Count'] >= 5]['Churn_Binary'].mean() * 100

ratio = low_relationship / high_relationship

print(f"Churn (1–2 products): {low_relationship:.1f}%")
print(f"Churn (5+ products): {high_relationship:.1f}%")
print(f"Ratio: {ratio:.1f}×")
# Expected result: ratio > 2
```

#### **H4: New Customers Are More Volatile**

```python
# Hypothesis: Customers with <12 months have 2× more churn

new_customers = df[df['Months_on_book'] <= 12]['Churn_Binary'].mean() * 100
established = df[df['Months_on_book'] > 24]['Churn_Binary'].mean() * 100

print(f"Churn (new <12m): {new_customers:.1f}%")
print(f"Churn (established >24m): {established:.1f}%")
```

#### **H5: Extreme Utilisation (Very Low or Very High) = Risk**

```python
# Hypothesis: Utilisation <10% or >80% has higher churn than 20–60%

low_util = df[df['Avg_Utilization_Ratio'] < 0.1]['Churn_Binary'].mean() * 100
high_util = df[df['Avg_Utilization_Ratio'] > 0.8]['Churn_Binary'].mean() * 100
optimal_util = df[(df['Avg_Utilization_Ratio'] >= 0.2) &
                   (df['Avg_Utilization_Ratio'] <= 0.6)]['Churn_Binary'].mean() * 100

print(f"Churn (utilisation <10%): {low_util:.1f}%")
print(f"Churn (optimal utilisation 20–60%): {optimal_util:.1f}%")
print(f"Churn (utilisation >80%): {high_util:.1f}%")
```

#### **H6: Card Category Matters**

```python
# Hypothesis: Blue (basic) has higher churn than Gold/Platinum

card_churn = df.groupby('Card_Category')['Churn_Binary'].mean() * 100
print(card_churn.sort_values(ascending=False))
```

#### **H7: Frequent Contacts = Unresolved Problems**

```python
# Hypothesis: 4+ contacts per year correlates with churn

high_contact = df[df['Contacts_Count_12_mon'] >= 4]['Churn_Binary'].mean() * 100
low_contact = df[df['Contacts_Count_12_mon'] <= 2]['Churn_Binary'].mean() * 100

print(f"Churn (4+ contacts): {high_contact:.1f}%")
print(f"Churn (0–2 contacts): {low_contact:.1f}%")
```

---

## EDA Checklist

### Before Modelling, Make Sure You Have

- [ ] **Understood the overall Churn Rate of the dataset**
- [ ] **Identified the TOP 5 features most correlated with churn**
- [ ] **Validated business hypotheses (at least 5)**
- [ ] **Created customer segmentation (e.g. RFM, risk)**
- [ ] **Identified inactivity patterns**
- [ ] **Analysed behaviour trends (Q4 vs Q1)**
- [ ] **Compared distributions between churned and retained**
- [ ] **Detected outliers and anomalous values**
- [ ] **Checked class imbalance**
- [ ] **Documented actionable business insights**

---

## Actionable Insights (Examples)

After the EDA, you should be able to answer:

### 1. **Who are the highest-risk customers?**

```
High-Risk Profile:
- 3+ months inactive
- <30 transactions/year
- 1–2 products with the bank
- >50% transaction drop Q4 vs Q1
- Blue card
```

### 2. **When to intervene?**

```
Early Warning Signs:
- First month of inactivity
- First quarterly transaction drop >30%
- Frequent customer service contacts (>3 times)
```

### 3. **How to intervene?**

```
Suggested Actions:
- Cross-sell products (increase relationship count)
- Personalised offers (cashback, points)
- Credit limit improvement (if under-utilised)
- Card upgrade (Blue → Gold)
- Re-engagement campaign (email, push notification)
```

### 4. **What ROI can be expected?**

```
If CAC = $300 and CLV = $1,200:
Preventing 1% churn in 10,000 customers = 100 customers saved
Savings = 100 × $1,500 = $150,000

If campaign costs $50/customer:
Cost = 100 × $50 = $5,000
ROI = ($150,000 – $5,000) / $5,000 = 2,900%
```

---

## Next Steps

After completing this EDA:

1. **Document Findings**: Create an executive report with insights
2. **Feature Engineering**: Create features based on discovered patterns
3. **Modelling**: Train ML models
4. **Deployment**: Build a churn scoring system
5. **Monitoring**: Dashboard to track churn rate over time

---

## References and Resources

- **Books**:
  - *Customer Churn Prediction* — Bart Baesens
  - *Data Science for Business* — Foster Provost

- **Frameworks**:
  - CRISP-DM
  - RFM Analysis
  - Cohort Analysis

- **Metrics**:
  - Churn Rate, Retention Rate
  - Customer Lifetime Value (CLV)
  - Net Promoter Score (NPS)

---

> **Remember**: EDA is not just about statistics — it's about **understanding customer behaviour** and **generating actionable insights** for the business!
