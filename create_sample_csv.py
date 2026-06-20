import pandas as pd
import os

df = pd.read_csv('data/raw/BankChurners.csv')
leakage_cols = [
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2',
    'Attrition_Flag'
]
df = df.drop(columns=[col for col in leakage_cols if col in df.columns])

# Sample 10 rows
sample_df = df.sample(10, random_state=42)

# Save
os.makedirs('data/processed', exist_ok=True)
sample_df.to_csv('data/processed/sample_batch_prediction_input.csv', index=False)
print("Sample batch CSV created successfully.")
