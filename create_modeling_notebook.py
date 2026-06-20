import nbformat as nbf

nb = nbf.v4.new_notebook()

# -----------------
# 1. Imports & Setup
# -----------------
md_1 = """# Churn Prediction Modeling
This notebook builds and evaluates machine learning models to predict customer churn."""
code_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score
import xgboost as xgb
import lightgbm as lgb
import optuna

import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=sns.color_palette("colorblind"))
"""

# -----------------
# 2. Data Loading & Splits
# -----------------
md_2 = """## 1. Data Loading & Leakage Prevention"""
code_2 = """df = pd.read_csv('../data/raw/BankChurners.csv')

# Exclude leakage variables and identifiers
leakage_cols = [
    'CLIENTNUM', 
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2'
]
df = df.drop(columns=[col for col in leakage_cols if col in df.columns])

# Define target
df['Target_Churn'] = (df['Attrition_Flag'] == 'Attrited Customer').astype(int)
df = df.drop(columns=['Attrition_Flag'])

print(f"Data shape after cleanup: {df.shape}")
"""

md_3 = """## 2. Train / Validation / Test Split (70/15/15)"""
code_3 = """X = df.drop(columns=['Target_Churn'])
y = df['Target_Churn']

# First split: 70% Train, 30% Temp (Val + Test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# Second split: 50% of Temp to Val (15% total), 50% to Test (15% total)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print(f"Train size: {X_train.shape[0]} ({X_train.shape[0]/len(df):.0%})")
print(f"Val size:   {X_val.shape[0]} ({X_val.shape[0]/len(df):.0%})")
print(f"Test size:  {X_test.shape[0]} ({X_test.shape[0]/len(df):.0%})")
"""

# -----------------
# 3. Preprocessing
# -----------------
md_4 = """## 3. Preprocessing Pipeline
We define a scikit-learn `ColumnTransformer` to handle ordinal, nominal, and numerical features cleanly, avoiding leakage between train and inference."""
code_4 = """# Define feature lists
ordinal_cols = ['Income_Category', 'Education_Level', 'Card_Category']
nominal_cols = ['Gender', 'Marital_Status']
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Define categories in hierarchical order for ordinal encoding
income_cats = ['Unknown', 'Less than $40K', '$40K - $60K', '$60K - $80K', '$80K - $120K', '$120K +']
edu_cats = ['Unknown', 'Uneducated', 'High School', 'College', 'Graduate', 'Post-Graduate', 'Doctorate']
card_cats = ['Blue', 'Silver', 'Gold', 'Platinum']

# Transformers
ordinal_transformer = Pipeline(steps=[
    ('ordinal', OrdinalEncoder(categories=[income_cats, edu_cats, card_cats], handle_unknown='use_encoded_value', unknown_value=-1))
])

nominal_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
])

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('ord', ordinal_transformer, ordinal_cols),
        ('nom', nominal_transformer, nominal_cols)
    ])
"""

# -----------------
# 4. Modeling
# -----------------
md_5 = """## 4. Modeling & Optuna Tuning
We'll train a Baseline Logistic Regression, followed by tuning Random Forest, XGBoost, and LightGBM using Optuna."""
code_5 = """# Utility to evaluate and store metrics
results = {}

def evaluate_model(model, name):
    res = {}
    for X_data, y_data, split_name in [(X_train, y_train, 'Train'), (X_val, y_val, 'Validation'), (X_test, y_test, 'Test')]:
        preds = model.predict(X_data)
        probs = model.predict_proba(X_data)[:, 1]
        res[split_name] = {
            'ROC-AUC': roc_auc_score(y_data, probs),
            'Precision': precision_score(y_data, preds),
            'Recall': recall_score(y_data, preds),
            'F1': f1_score(y_data, preds)
        }
    results[name] = res
    print(f"--- {name} ---")
    print(f"Val ROC-AUC: {res['Validation']['ROC-AUC']:.4f} | Val Recall: {res['Validation']['Recall']:.4f}")
    return res

# 4.1 Baseline: Logistic Regression
baseline_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', LogisticRegression(random_state=42, max_iter=1000))])
baseline_pipe.fit(X_train, y_train)
evaluate_model(baseline_pipe, 'Baseline (LogReg)')
"""

code_6 = """# 4.2 Optuna Tuning Helper
def tune_model(model_cls, param_distributions, name, n_trials=15):
    def objective(trial):
        params = {}
        for k, v in param_distributions.items():
            if isinstance(v, list):
                if isinstance(v[0], float):
                    params[k] = trial.suggest_float(k, v[0], v[1], log=v[2] if len(v)>2 else False)
                else:
                    params[k] = trial.suggest_int(k, v[0], v[1])
            elif isinstance(v, tuple): # Categorical
                params[k] = trial.suggest_categorical(k, v)
        
        clf = model_cls(**params, random_state=42)
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, probs)
    
    study = optuna.create_study(direction='maximize')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    best_params = study.best_params
    print(f"Best params for {name}: {best_params}")
    
    best_clf = model_cls(**best_params, random_state=42)
    best_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', best_clf)])
    best_pipe.fit(X_train, y_train)
    evaluate_model(best_pipe, name)
    return best_pipe

# Hyperparameter spaces
rf_params = {
    'n_estimators': [50, 200],
    'max_depth': [5, 20],
    'min_samples_split': [2, 10]
}

xgb_params = {
    'n_estimators': [50, 200],
    'max_depth': [3, 10],
    'learning_rate': [0.01, 0.3, True]
}

lgb_params = {
    'n_estimators': [50, 200],
    'max_depth': [3, 10],
    'learning_rate': [0.01, 0.3, True]
}

print("\\nTuning Random Forest...")
rf_pipe = tune_model(RandomForestClassifier, rf_params, 'Random Forest', n_trials=15)

print("\\nTuning XGBoost...")
xgb_pipe = tune_model(xgb.XGBClassifier, xgb_params, 'XGBoost', n_trials=15)

print("\\nTuning LightGBM...")
lgb_pipe = tune_model(lgb.LGBMClassifier, lgb_params, 'LightGBM', n_trials=15)
"""

# -----------------
# 5. Model Comparison
# -----------------
md_7 = """## 5. Model Comparison"""
code_7 = """import os
os.makedirs('../reports/figures', exist_ok=True)

# Flatten results for DataFrame
rows = []
for model_name, metrics in results.items():
    for split_name, scores in metrics.items():
        rows.append({
            'Model': model_name,
            'Split': split_name,
            'ROC-AUC': scores['ROC-AUC'],
            'Precision': scores['Precision'],
            'Recall': scores['Recall'],
            'F1': scores['F1']
        })
res_df = pd.DataFrame(rows)

# Save tabular results
res_df.to_csv('../reports/model_evaluation_summary.csv', index=False)

# Bar chart of ROC-AUC
plt.figure(figsize=(10,6))
sns.barplot(data=res_df[res_df['Split'] == 'Validation'], x='Model', y='ROC-AUC', hue='Model')
plt.title('Validation ROC-AUC by Model')
plt.ylim(0.8, 1.0)
plt.savefig('../reports/figures/09_model_comparison_rocauc.png')
plt.show()

# ROC Curves on Validation
plt.figure(figsize=(8,6))
for name, pipe in [('Baseline (LogReg)', baseline_pipe), ('Random Forest', rf_pipe), ('XGBoost', xgb_pipe), ('LightGBM', lgb_pipe)]:
    probs = pipe.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['Validation']['ROC-AUC']:.3f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Validation ROC Curves')
plt.legend()
plt.savefig('../reports/figures/10_roc_curves_comparison.png')
plt.show()
"""

# -----------------
# 6. Final Model & Threshold
# -----------------
md_8 = """## 6. Threshold Selection & Final Evaluation
We select the best model based on Validation ROC-AUC, then tune the classification threshold to ensure High Recall (we want to catch potential churners)."""
code_8 = """# Select best model
best_model_name = res_df[res_df['Split'] == 'Validation'].sort_values('ROC-AUC', ascending=False).iloc[0]['Model']
print(f"Selected Best Model: {best_model_name}")

if best_model_name == 'Random Forest': final_pipe = rf_pipe
elif best_model_name == 'XGBoost': final_pipe = xgb_pipe
elif best_model_name == 'LightGBM': final_pipe = lgb_pipe
else: final_pipe = baseline_pipe

# Threshold Tuning on Validation
probs_val = final_pipe.predict_proba(X_val)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_val, probs_val)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
f1_scores = np.nan_to_num(f1_scores)

# Find threshold that maximizes F1 and maintains Recall >= 0.60
valid_idx = np.where(recalls[:-1] >= 0.60)[0]
if len(valid_idx) > 0:
    best_idx = valid_idx[np.argmax(f1_scores[valid_idx])]
    best_threshold = thresholds[best_idx]
else:
    best_threshold = 0.5 # fallback

plt.figure(figsize=(8,5))
plt.plot(thresholds, precisions[:-1], 'b--', label='Precision')
plt.plot(thresholds, recalls[:-1], 'g-', label='Recall')
plt.plot(thresholds, f1_scores[:-1], 'r-', label='F1 Score')
plt.axvline(best_threshold, color='k', linestyle=':', label=f'Selected Threshold ({best_threshold:.2f})')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision-Recall vs Threshold (Validation)')
plt.legend()
plt.savefig('../reports/figures/11_threshold_tuning.png')
plt.show()

print(f"Selected Threshold: {best_threshold:.3f}")

# Evaluate Final Model on TEST set with selected threshold
probs_test = final_pipe.predict_proba(X_test)[:, 1]
preds_test = (probs_test >= best_threshold).astype(int)

print("\\n--- Final Test Set Evaluation ---")
print(f"ROC-AUC: {roc_auc_score(y_test, probs_test):.4f}")
print(f"Recall:  {recall_score(y_test, preds_test):.4f}")
print(f"Precision: {precision_score(y_test, preds_test):.4f}")
print(f"F1 Score: {f1_score(y_test, preds_test):.4f}")
"""

# -----------------
# 7. Feature Importance
# -----------------
md_9 = """## 7. Feature Importance"""
code_9 = """# Extract feature names from ColumnTransformer
num_features = numeric_cols
ord_features = ordinal_cols
# OneHotEncoder feature names
try:
    nom_features = preprocessor.named_transformers_['nom'].named_steps['onehot'].get_feature_names_out(nominal_cols).tolist()
except:
    nom_features = nominal_cols # Fallback
    
all_features = num_features + ord_features + nom_features

# Plot Native Importance if available
if hasattr(final_pipe.named_steps['classifier'], 'feature_importances_'):
    importances = final_pipe.named_steps['classifier'].feature_importances_
    imp_df = pd.DataFrame({'Feature': all_features, 'Importance': importances}).sort_values('Importance', ascending=False).head(15)
    
    plt.figure(figsize=(10,6))
    sns.barplot(data=imp_df, x='Importance', y='Feature')
    plt.title(f'Top 15 Feature Importances ({best_model_name})')
    plt.tight_layout()
    plt.savefig('../reports/figures/12_feature_importance.png')
    plt.show()
else:
    print("Model does not have native feature importances.")
"""

# -----------------
# 8. Saving Artifacts
# -----------------
md_10 = """## 8. Saving Artifacts"""
code_10 = """os.makedirs('../artifacts/models', exist_ok=True)
os.makedirs('../artifacts/predictions', exist_ok=True)

# Save Pipeline
joblib.dump(final_pipe, '../artifacts/models/final_model_pipeline.pkl')

# Save Predictions
test_export = X_test.copy()
test_export['True_Target'] = y_test
test_export['Predicted_Probability'] = probs_test
test_export['Predicted_Class'] = preds_test
test_export.to_csv('../artifacts/predictions/test_predictions.csv', index=False)

print("Pipeline and Predictions saved successfully.")
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md_1), nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell(md_2), nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell(md_3), nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell(md_4), nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell(md_5), nbf.v4.new_code_cell(code_5),
    nbf.v4.new_code_cell(code_6),
    nbf.v4.new_markdown_cell(md_7), nbf.v4.new_code_cell(code_7),
    nbf.v4.new_markdown_cell(md_8), nbf.v4.new_code_cell(code_8),
    nbf.v4.new_markdown_cell(md_9), nbf.v4.new_code_cell(code_9),
    nbf.v4.new_markdown_cell(md_10), nbf.v4.new_code_cell(code_10)
]

with open('notebooks/02_modeling.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("notebooks/02_modeling.ipynb generated.")
