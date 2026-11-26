import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import platform
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)

RANDOM_STATE = 42
sns.set_theme(style='whitegrid')
output_dir = Path('report_outputs')
output_dir.mkdir(exist_ok=True)
print('Python:', platform.python_version())
print('Scikit-learn:', sklearn.__version__)
print('Pandas:', pd.__version__)

from ucimlrepo import fetch_ucirepo

# Fetch the official UCI dataset
online_shoppers_purchasing_intention_dataset = fetch_ucirepo(id=468)

# Extract features and target as pandas DataFrames
X = online_shoppers_purchasing_intention_dataset.data.features
y = online_shoppers_purchasing_intention_dataset.data.targets

# Display official metadata and variable information
print(online_shoppers_purchasing_intention_dataset.metadata)
print(online_shoppers_purchasing_intention_dataset.variables)

# Combine features and target for exploratory analysis and cleaning
df = pd.concat([X, y], axis=1)
raw_data = df.copy()
print(raw_data.head())
print('Dataset dimensions:', raw_data.shape)
raw_data.info()

characteristics = pd.DataFrame({
    'Parameter': ['Dataset Name', 'Source', 'Total Instances', 'Total Features', 'Target Variable', 'Problem Type'],
    'Description': ['Online Shoppers Purchasing Intention', 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', len(raw_data), raw_data.shape[1]-1, 'Revenue', 'Binary Classification']
})
print(characteristics)
feature_types = raw_data.dtypes.astype(str).rename('Data Type').to_frame()
print(feature_types)
characteristics.to_csv(output_dir / 'dataset_characteristics.csv', index=False)
feature_types.to_csv(output_dir / 'feature_types.csv')

print('Missing values per column:')
print(raw_data.isna().sum())
print('Duplicate rows:', raw_data.duplicated().sum())
data = raw_data.dropna().drop_duplicates().copy()
# Convert the binary target to 0 (no purchase) and 1 (purchase).
target = data['Revenue'].astype(str).str.strip().str.lower()
data['Revenue'] = target.map({'true': 1, 'false': 0, '1': 1, '0': 0})
assert data['Revenue'].notna().all(), 'Unexpected Revenue labels'
data['Revenue'] = data['Revenue'].astype(int)
assert data['Revenue'].nunique() == 2, 'Both target classes are required'
print('Rows before cleaning:', len(raw_data))
print('Rows after cleaning:', len(data))
print(data.describe(include='all').T)
counts = data['Revenue'].value_counts().sort_index()
class_distribution = pd.DataFrame({'Count': counts, 'Percentage': counts / len(data) * 100})
print(class_distribution)
plt.figure(figsize=(6, 4))
sns.countplot(data=data, x='Revenue', order=[0, 1])
plt.xticks([0, 1], ['No Purchase', 'Purchase'])
plt.title('Purchase Class Distribution')
plt.ylabel('Number of Sessions')
plt.tight_layout()
plt.savefig(output_dir / 'class_distribution.png', dpi=200)
plt.show()

continuous = ['Administrative', 'Administrative_Duration', 'Informational',
              'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
              'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay']
data[continuous].hist(figsize=(13, 9), bins=25, edgecolor='white')
plt.suptitle('Numerical Feature Distributions', y=1.01)
plt.tight_layout()
plt.savefig(output_dir / 'feature_distributions.png', dpi=200, bbox_inches='tight')
plt.show()

plt.figure(figsize=(11, 8))
sns.heatmap(data[continuous + ['Revenue']].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Matrix: Numerical Features and Revenue')
plt.tight_layout()
plt.savefig(output_dir / 'correlation_heatmap.png', dpi=200)
plt.show()

plt.figure(figsize=(10, 4))
month_rates = data.groupby('Month')['Revenue'].mean().sort_values(ascending=False) * 100
month_rates.plot(kind='bar')
plt.title('Purchase Rate by Month')
plt.ylabel('Purchase Rate (%)')
plt.tight_layout()
plt.savefig(output_dir / 'monthly_purchase_rate.png', dpi=200)
plt.show()

X = data.drop(columns='Revenue')
y = data['Revenue']
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp)
splits = pd.DataFrame({'Dataset': ['Training', 'Validation', 'Testing'],
                       'Number of Samples': [len(X_train), len(X_val), len(X_test)]})
splits['Percentage'] = 100 * splits['Number of Samples'] / len(data)
print(splits.round(2))
splits.to_csv(output_dir / 'dataset_splits.csv', index=False)

categorical = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
# One-hot encoding: learn the set of columns from training only.
X_train_encoded = pd.get_dummies(X_train, columns=categorical, dtype=int)
X_val_encoded = pd.get_dummies(X_val, columns=categorical, dtype=int).reindex(columns=X_train_encoded.columns, fill_value=0)
X_test_encoded = pd.get_dummies(X_test, columns=categorical, dtype=int).reindex(columns=X_train_encoded.columns, fill_value=0)
print('Features before encoding:', X_train.shape[1])
print('Features after encoding:', X_train_encoded.shape[1])
print(X_train_encoded.head())

# Standardize numerical features only; keep one-hot indicators as 0/1.
scaler = StandardScaler()
X_train_scaled = X_train_encoded.astype(float).copy()
X_val_scaled = X_val_encoded.astype(float).copy()
X_test_scaled = X_test_encoded.astype(float).copy()
X_train_scaled[continuous] = scaler.fit_transform(X_train_encoded[continuous])
X_val_scaled[continuous] = scaler.transform(X_val_encoded[continuous])
X_test_scaled[continuous] = scaler.transform(X_test_encoded[continuous])
print(X_train_scaled[continuous].head())

def evaluate_model(name, actual, predicted, probabilities):
    results = {'Algorithm': name,
               'Accuracy': accuracy_score(actual, predicted),
               'Precision': precision_score(actual, predicted, zero_division=0),
               'Recall': recall_score(actual, predicted, zero_division=0),
               'F1-score': f1_score(actual, predicted, zero_division=0),
               'ROC-AUC': roc_auc_score(actual, probabilities)}
    print(pd.DataFrame([results]).round(4))
    print(classification_report(actual, predicted, target_names=['No Purchase', 'Purchase'], zero_division=0))
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Purchase', 'Purchase'], yticklabels=['No Purchase', 'Purchase'])
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')
    plt.title(name + ' — Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / (name.replace(' ', '_') + '_confusion_matrix.png'), dpi=200)
    plt.show()
    return results

lr_trials = []
lr_models = []
for value in [0.01, 0.1, 1, 10]:
    model = LogisticRegression(C=value, max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    val_predictions = model.predict(X_val_scaled)
    score = f1_score(y_val, val_predictions, zero_division=0)
    lr_trials.append({'C': value, 'Validation Accuracy': accuracy_score(y_val, val_predictions), 'Validation F1': score})
    lr_models.append(model)
lr_tuning = pd.DataFrame(lr_trials)
print(lr_tuning.round(4))
lr_tuning.to_csv(output_dir / 'lr_tuning.csv', index=False)
lr_best_index = int(lr_tuning['Validation F1'].idxmax())
lr_model = lr_models[lr_best_index]
print('Selected hyperparameters:', lr_model.get_params())

y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_results = evaluate_model('Logistic Regression', y_test, y_pred_lr, y_prob_lr)

knn_trials = []
knn_models = []
for value in [3, 5, 7, 9, 11, 15]:
    model = KNeighborsClassifier(n_neighbors=value)
    model.fit(X_train_scaled, y_train)
    val_predictions = model.predict(X_val_scaled)
    score = f1_score(y_val, val_predictions, zero_division=0)
    knn_trials.append({'k': value, 'Validation Accuracy': accuracy_score(y_val, val_predictions), 'Validation F1': score})
    knn_models.append(model)
knn_tuning = pd.DataFrame(knn_trials)
print(knn_tuning.round(4))
knn_tuning.to_csv(output_dir / 'knn_tuning.csv', index=False)
knn_best_index = int(knn_tuning['Validation F1'].idxmax())
knn_model = knn_models[knn_best_index]
print('Selected hyperparameters:', knn_model.get_params())

y_pred_knn = knn_model.predict(X_test_scaled)
y_prob_knn = knn_model.predict_proba(X_test_scaled)[:, 1]
knn_results = evaluate_model('K-Nearest Neighbours (KNN)', y_test, y_pred_knn, y_prob_knn)

rf_trials = []
rf_models = []
for value in [5, 10, 15, None]:
    model = RandomForestClassifier(n_estimators=100, max_depth=value, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train_encoded, y_train)
    val_predictions = model.predict(X_val_encoded)
    score = f1_score(y_val, val_predictions, zero_division=0)
    rf_trials.append({'max_depth': value, 'Validation Accuracy': accuracy_score(y_val, val_predictions), 'Validation F1': score})
    rf_models.append(model)
rf_tuning = pd.DataFrame(rf_trials)
print(rf_tuning.round(4))
rf_tuning.to_csv(output_dir / 'rf_tuning.csv', index=False)
rf_best_index = int(rf_tuning['Validation F1'].idxmax())
rf_model = rf_models[rf_best_index]
print('Selected hyperparameters:', rf_model.get_params())

y_pred_rf = rf_model.predict(X_test_encoded)
y_prob_rf = rf_model.predict_proba(X_test_encoded)[:, 1]
rf_results = evaluate_model('Random Forest', y_test, y_pred_rf, y_prob_rf)

comparison = pd.DataFrame([lr_results, knn_results, rf_results])
print(comparison.round(4))
comparison.to_csv(output_dir / 'model_comparison.csv', index=False)
print('Highest test F1-score:', comparison.loc[comparison['F1-score'].idxmax(), 'Algorithm'])
print('Highest test accuracy:', comparison.loc[comparison['Accuracy'].idxmax(), 'Algorithm'])
print('Highest test ROC-AUC:', comparison.loc[comparison['ROC-AUC'].idxmax(), 'Algorithm'])
validation_scores = pd.Series({'Logistic Regression': lr_tuning['Validation F1'].max(),
                               'K-Nearest Neighbours (KNN)': knn_tuning['Validation F1'].max(),
                               'Random Forest': rf_tuning['Validation F1'].max()})
print('Preferred model based on validation F1:', validation_scores.idxmax())

ax = comparison.set_index('Algorithm').plot(kind='bar', figsize=(11, 5), rot=0)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Score (0–1)')
ax.set_title('Comparison of Classification Models')
ax.legend(loc='upper center', ncol=5)
plt.tight_layout()
plt.savefig(output_dir / 'model_comparison.png', dpi=200)
plt.show()

plt.figure(figsize=(7, 6))
for name, probabilities in [('Logistic Regression', y_prob_lr), ('KNN', y_prob_knn), ('Random Forest', y_prob_rf)]:
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    auc_score = roc_auc_score(y_test, probabilities)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
plt.plot([0, 1], [0, 1], '--', label='Random classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(output_dir / 'roc_curves.png', dpi=200)
plt.show()

importance = pd.Series(rf_model.feature_importances_, index=X_train_encoded.columns).sort_values(ascending=False)
print(importance.head(10).rename('Importance').to_frame())
importance.head(10).sort_values().plot(kind='barh', figsize=(8, 5))
plt.xlabel('Feature Importance')
plt.title('Top 10 Random Forest Features')
plt.tight_layout()
plt.savefig(output_dir / 'feature_importance.png', dpi=200)
plt.show()

sample = X_test[['PageValues', 'ProductRelated', 'ExitRates', 'VisitorType']].head(10).copy()
sample['Actual'] = y_test.head(10).map({0: 'No Purchase', 1: 'Purchase'})
for name, predictions in [('Logistic Regression', y_pred_lr), ('KNN', y_pred_knn), ('Random Forest', y_pred_rf)]:
    sample[name] = np.where(predictions[:10] == 1, 'Purchase', 'No Purchase')
print(sample)
sample.to_csv(output_dir / 'sample_predictions.csv', index=False)
print('Report tables and figures saved in:', output_dir.resolve())
