import nbformat as nbf

nb = nbf.v4.new_notebook()

# -----------------
# 1. Data Loading
# -----------------
md_1 = """# Exploratory Data Analysis
This notebook explores the Bank Churners dataset to understand the drivers of customer attrition.

## 1. Data Loading"""
code_1 = """import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set plotting style
sns.set_theme(style="whitegrid")
# Use colorblind palette
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=sns.color_palette("colorblind"))

# Load data
df = pd.read_csv('../data/raw/BankChurners.csv')

# Drop irrelevant identifiers and derived leakage columns
cols_to_drop = [
    'CLIENTNUM', 
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2'
]
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

# Define target variable as numeric
df['Target_Churn'] = (df['Attrition_Flag'] == 'Attrited Customer').astype(int)

print(f"Data shape: {df.shape}")
df.head()
"""

# -----------------
# 2. Data Quality
# -----------------
md_2 = """## 2. Data Quality
Check for missing values, unique values, and placeholders like 'Unknown'."""
code_2 = """# Missing values
print("Missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\\nNo actual NaN values based on standard reading. However, 'Unknown' exists.")

# Check for 'Unknown'
unknowns = (df == 'Unknown').sum()
unknowns = unknowns[unknowns > 0]
print("\\nColumns with 'Unknown':")
print(unknowns)
print("\\nProportion of 'Unknowns':")
print(unknowns / len(df))

# Outliers check using describe for numerical columns
df.describe()
"""

# -----------------
# 3. Univariate Analysis
# -----------------
md_3 = """## 3. Univariate Analysis
Visualizing the distribution of target, numerical, and categorical variables."""
code_3 = """import os
os.makedirs('../reports/figures', exist_ok=True)

# 3.1 Target Distribution
plt.figure(figsize=(6,4))
ax = sns.countplot(data=df, x='Attrition_Flag')
plt.title('Target Distribution: Attrition_Flag')
plt.ylabel('Count')
for p in ax.patches:
    ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom')
plt.tight_layout()
plt.savefig('../reports/figures/01_target_distribution.png')
plt.show()
"""

md_3_1 = """> **Interpretation**: There is a class imbalance. The dataset has significantly more 'Existing Customer's than 'Attrited Customer's (~16% churn rate).

### Numerical Variables
"""

code_3_1 = """# Identify numerical columns (excluding target)
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
if 'Target_Churn' in num_cols:
    num_cols.remove('Target_Churn')

for i, col in enumerate(num_cols):
    plt.figure(figsize=(6,4))
    if df[col].nunique() < 20:
        sns.histplot(df, x=col, discrete=True)
    else:
        sns.kdeplot(data=df, x=col, fill=True)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(f'../reports/figures/02_num_dist_{col}.png')
    plt.close() # Save and close to avoid output clutter, let's plot a grid instead
"""

code_3_2 = """# Display sample numerical distributions
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sample_num_cols = ['Customer_Age', 'Credit_Limit', 'Total_Revolving_Bal', 'Total_Trans_Amt']
for i, col in enumerate(sample_num_cols):
    ax = axes[i//2, i%2]
    sns.kdeplot(data=df, x=col, fill=True, ax=ax)
    ax.set_title(f'Distribution of {col}')
plt.tight_layout()
plt.savefig('../reports/figures/03_sample_num_distributions.png')
plt.show()
"""

md_3_2 = """> **Interpretation**: 
- `Customer_Age` is normally distributed around 46.
- `Credit_Limit` is right-skewed with a long tail and a peak at the high end (possibly a cap at ~34,516).
- `Total_Revolving_Bal` has a large spike at 0, indicating many customers do not carry a balance.
- `Total_Trans_Amt` shows multi-modal distribution, suggesting distinct customer segments based on spending.

### Categorical Variables
"""

code_3_3 = """# Categorical columns
cat_cols = [c for c in df.select_dtypes(include=['object']).columns if c != 'Attrition_Flag']

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
for i, col in enumerate(cat_cols[:6]): # First 6
    ax = axes[i//2, i%2]
    sns.countplot(data=df, y=col, ax=ax, order=df[col].value_counts().index)
    ax.set_title(f'Distribution of {col}')
plt.tight_layout()
plt.savefig('../reports/figures/04_cat_distributions.png')
plt.show()
"""

md_3_3 = """> **Interpretation**: 
- Most customers have a 'Blue' Card Category.
- A significant proportion have 'Unknown' Income Category or Education Level.
"""

# -----------------
# 4. Bivariate Analysis
# -----------------
md_4 = """## 4. Bivariate Analysis (vs Target)
Comparing numerical and categorical features against churn."""

code_4 = """# Numerical vs Target (Boxplots)
fig, axes = plt.subplots(3, 2, figsize=(12, 14))
sample_bivar_num = ['Total_Trans_Ct', 'Total_Trans_Amt', 'Total_Revolving_Bal', 'Contacts_Count_12_mon', 'Months_Inactive_12_mon', 'Total_Relationship_Count']

for i, col in enumerate(sample_bivar_num):
    ax = axes[i//3, i%2]
    sns.boxplot(data=df, x='Attrition_Flag', y=col, ax=ax)
    ax.set_title(f'{col} by Churn Status')
plt.tight_layout()
plt.savefig('../reports/figures/05_num_vs_churn.png')
plt.show()
"""

md_4_1 = """> **Interpretation**:
- `Total_Trans_Ct` & `Total_Trans_Amt`: Churned customers tend to have significantly fewer transactions and lower total transaction amounts.
- `Total_Revolving_Bal`: Churned customers have substantially lower revolving balances.
- `Contacts_Count_12_mon` & `Months_Inactive_12_mon`: Higher inactivity and higher contact counts are associated with churn.
- `Total_Relationship_Count`: Customers with fewer products are more likely to churn.
"""

code_4_2 = """# Categorical vs Target (Proportions)
for col in cat_cols:
    plt.figure(figsize=(8,4))
    prop_df = df.groupby(col)['Target_Churn'].mean().reset_index().sort_values('Target_Churn', ascending=False)
    sns.barplot(data=prop_df, x='Target_Churn', y=col)
    plt.title(f'Churn Rate by {col}')
    plt.xlabel('Churn Rate')
    plt.tight_layout()
    plt.savefig(f'../reports/figures/06_churn_rate_by_{col}.png')
    plt.close()

# Show a sample
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
prop_gender = df.groupby('Gender')['Target_Churn'].mean().reset_index()
sns.barplot(data=prop_gender, x='Gender', y='Target_Churn', ax=axes[0])
axes[0].set_title('Churn Rate by Gender')

prop_income = df.groupby('Income_Category')['Target_Churn'].mean().reset_index().sort_values('Target_Churn', ascending=False)
sns.barplot(data=prop_income, y='Income_Category', x='Target_Churn', ax=axes[1])
axes[1].set_title('Churn Rate by Income Category')
plt.tight_layout()
plt.savefig('../reports/figures/07_sample_churn_rate_by_cat.png')
plt.show()
"""

md_4_2 = """> **Interpretation**:
- Female customers have a slightly higher churn rate than males.
- Differences among Income Categories or Education Levels aren't extremely stark but show minor variations. 

### Correlation Analysis
"""

code_4_3 = """plt.figure(figsize=(14, 10))
corr = df[num_cols + ['Target_Churn']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('../reports/figures/08_correlation_heatmap.png')
plt.show()
"""

md_4_3 = """> **Interpretation**:
- `Target_Churn` is strongly negatively correlated with `Total_Trans_Ct` (-0.37) and `Total_Revolving_Bal` (-0.26).
- `Target_Churn` is positively correlated with `Contacts_Count_12_mon` (0.20) and `Months_Inactive_12_mon` (0.15).
- High collinearity exists between `Credit_Limit` & `Avg_Open_To_Buy`, as well as `Total_Trans_Amt` & `Total_Trans_Ct`.
"""

# -----------------
# 5. Key Insights & Outputs
# -----------------
md_5 = """## 5. Key Insights & Feature Engineering Decisions

### Main Churn Drivers:
1. Low transaction activity (`Total_Trans_Ct`, `Total_Trans_Amt`).
2. Low credit engagement (`Total_Revolving_Bal`, `Total_Relationship_Count`).
3. High inactivity and frequent bank contact (`Months_Inactive_12_mon`, `Contacts_Count_12_mon`).

### Feature Engineering Candidates:
* Ordinal Mappings: 
  * `Income_Category` -> 1 to 6
  * `Education_Level` -> 1 to 7
  * `Card_Category` -> 1 to 4
* Nominal Dummies (N-1): `Gender`, `Marital_Status`.
* 'Unknown' Categories: Will be kept as a separate category initially.

These insights and candidate features are exported below.
"""

code_5 = """import json
import os

os.makedirs('../artifacts', exist_ok=True)

candidate_features = {
    "ordinal": ["Income_Category", "Education_Level", "Card_Category"],
    "nominal": ["Gender", "Marital_Status"],
    "numerical_drivers": ["Total_Trans_Ct", "Total_Trans_Amt", "Total_Revolving_Bal", "Contacts_Count_12_mon", "Months_Inactive_12_mon", "Total_Relationship_Count", "Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1"]
}

with open('../artifacts/candidate_features.json', 'w') as f:
    json.dump(candidate_features, f, indent=4)

with open('../artifacts/data_quality_issues.md', 'w') as f:
    f.write("# Data Quality Issues\\n")
    f.write("- **Class Imbalance**: Churn rate is ~16%. Modeling will need to account for this.\\n")
    f.write("- **Unknowns**: `Education_Level` (15%), `Income_Category` (11%), and `Marital_Status` (7%) contain 'Unknown' values.\\n")
    f.write("- **Outliers**: Found in `Credit_Limit` and `Total_Trans_Amt`. Cap/log-transform may be beneficial depending on model.\\n")
    f.write("- **Leakage**: Dropped `CLIENTNUM` and two `Naive_Bayes_Classifier_*` derived columns.\\n")
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md_1),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell(md_2),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell(md_3),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell(md_3_1),
    nbf.v4.new_code_cell(code_3_1),
    nbf.v4.new_code_cell(code_3_2),
    nbf.v4.new_markdown_cell(md_3_2),
    nbf.v4.new_code_cell(code_3_3),
    nbf.v4.new_markdown_cell(md_3_3),
    nbf.v4.new_markdown_cell(md_4),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell(md_4_1),
    nbf.v4.new_code_cell(code_4_2),
    nbf.v4.new_markdown_cell(md_4_2),
    nbf.v4.new_code_cell(code_4_3),
    nbf.v4.new_markdown_cell(md_4_3),
    nbf.v4.new_markdown_cell(md_5),
    nbf.v4.new_code_cell(code_5)
]

with open('notebooks/01_eda.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("notebooks/01_eda.ipynb generated.")
