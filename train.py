import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load data ──────────────────────────────────────────────────
df = pd.read_csv('creditcard.csv')
print("Dataset loaded:", df.shape)

# ── 2. Features and target ────────────────────────────────────────
# We drop 'Time' - it's just seconds elapsed, not useful
# 'Class' is our target (0=normal, 1=fraud)
X = df.drop(['Time', 'Class'], axis=1)
y = df['Class']

print("Features shape:", X.shape)
print("Fraud cases:", y.sum())

# ── 3. Scale 'Amount' ─────────────────────────────────────────────
# V1-V28 are already scaled (PCA was applied)
# But 'Amount' is raw dollars - we need to scale it too
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])
print("Amount column scaled.")

# ── 4. Train/test split ───────────────────────────────────────────
# stratify=y ensures both splits have same fraud ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# ── 5. Apply SMOTE to training data only ─────────────────────────
# SMOTE creates synthetic fraud samples to balance the classes
# IMPORTANT: only apply to training data, never to test data
print("\nApplying SMOTE to balance training data...")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print("After SMOTE - Class distribution:")
print(pd.Series(y_train_sm).value_counts())

# ── 6. Train three models ─────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
}

print("\n" + "="*60)
print("MODEL RESULTS")
print("="*60)

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    results[name] = {'model': model, 'auc': auc, 'pred': y_pred}

    print(f"\n{name} - AUC-ROC: {auc:.4f}")
    print(classification_report(y_test, y_pred,
          target_names=['Normal', 'Fraud']))

# ── 7. Show best model ────────────────────────────────────────────
best = max(results, key=lambda x: results[x]['auc'])
print(f"\nBest model: {best} (AUC-ROC: {results[best]['auc']:.4f})")
