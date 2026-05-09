import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── Load and prepare data (same as before) ────────────────────────
df = pd.read_csv('creditcard.csv')
X = df.drop(['Time', 'Class'], axis=1)
y = df['Class']

scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# ── Train XGBoost (our best model) ───────────────────────────────
print("Training XGBoost...")
model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
model.fit(X_train_sm, y_train_sm)

# ── SHAP Analysis ─────────────────────────────────────────────────
print("Calculating SHAP values (this takes a minute)...")

# Use a sample of test data to speed things up
X_sample = X_test.sample(500, random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# ── Plot 1: Feature Importance (Summary Plot) ─────────────────────
print("Generating plots...")
plt.figure()
shap.summary_plot(shap_values, X_sample, show=False)
plt.title("SHAP Feature Importance - XGBoost Fraud Detection")
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_summary.png")

# ── Plot 2: Bar chart of mean importance ─────────────────────────
plt.figure()
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
plt.title("Mean SHAP Values - Feature Importance")
plt.tight_layout()
plt.savefig('shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_bar.png")

# ── Print top features ────────────────────────────────────────────
mean_shap = pd.DataFrame({
    'feature': X_sample.columns,
    'importance': np.abs(shap_values).mean(axis=0)
}).sort_values('importance', ascending=False)

print("\nTop 10 most important features:")
print(mean_shap.head(10).to_string(index=False))
print("\nDone! Check shap_summary.png and shap_bar.png")
