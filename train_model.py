"""
train_model.py — CSI-based Earthquake/Activity Classifier
Trains a Random Forest model on collected CSI data.
Run: python train_model.py
"""

import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ── Configuration ─────────────────────────────────────────────────────────────
CATEGORIES   = ['quiet', 'human', 'seismic']
DATA_DIR     = 'data'
MODEL_PATH   = 'model/csi_classifier.pkl'
SCALER_PATH  = 'model/scaler.pkl'

# ── Feature Extraction ────────────────────────────────────────────────────────
def extract_features(sample):
    """
    Extract a rich feature vector from one CSI sample.
    Input : sample shape (N_packets, 128)
    Output: 1D feature vector
    """
    # Per-subcarrier temporal statistics (how each subcarrier changes over time)
    t_mean = np.mean(sample, axis=0)          # 128 — channel shape
    t_std  = np.std(sample,  axis=0)          # 128 — fluctuation per subcarrier
    t_var  = np.var(sample,  axis=0)          # 128 — variance per subcarrier

    # Amplitude features (treat pairs as complex: |CSI|)
    half = sample.shape[1] // 2
    amplitude = np.sqrt(sample[:, :half].astype(np.float32)**2 +
                        sample[:, half:].astype(np.float32)**2)  # (N, 64)
    amp_mean = np.mean(amplitude, axis=0)     # 64
    amp_std  = np.std(amplitude,  axis=0)     # 64

    # Global summary statistics
    global_feats = np.array([
        np.mean(t_var),                       # avg temporal variance
        np.std(t_var),                        # spread of variance across subcarriers
        np.max(t_var),                        # peak variance subcarrier
        np.percentile(t_var, 90),             # 90th-percentile variance
        np.percentile(t_var, 10),             # 10th-percentile variance
        np.mean(np.abs(sample)),              # mean absolute amplitude
        np.std(sample),                       # global std
        np.mean(amplitude),                   # mean |CSI|
        np.std(amplitude),                    # std |CSI|
    ])

    return np.concatenate([t_mean, t_std, amp_mean, amp_std, global_feats])
    # Total: 128 + 128 + 64 + 64 + 9 = 393 features

# ── Load Data ─────────────────────────────────────────────────────────────────
print("Loading data...")
X_list, y_list = [], []

for label_idx, cat in enumerate(CATEGORIES):
    folder = f'{DATA_DIR}/{cat}'
    files  = sorted([f for f in os.listdir(folder) if f.endswith('.npy')])
    print(f"  {cat:8}: {len(files)} samples")
    for f in files:
        sample = np.load(f'{folder}/{f}')
        X_list.append(extract_features(sample))
        y_list.append(label_idx)

X = np.array(X_list)
y = np.array(y_list)
print(f"\nDataset shape : {X.shape}  ({len(CATEGORIES)} classes)")

# ── Scale Features ────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Cross-Validation (full dataset) ───────────────────────────────────────────
print("\n=== 5-Fold Stratified Cross-Validation ===")
clf_cv = RandomForestClassifier(n_estimators=200, max_depth=None,
                                 random_state=42, n_jobs=-1)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf_cv, X_scaled, y, cv=cv, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
print(f"Per-fold   : {[f'{s*100:.1f}%' for s in cv_scores]}")

# ── Train/Test Split ──────────────────────────────────────────────────────────
print("\n=== Train / Test Split (80/20) ===")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42)

clf = RandomForestClassifier(n_estimators=200, max_depth=None,
                              random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print(f"Test Accuracy: {accuracy_score(y_test, y_pred)*100:.1f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))

# ── Confusion Matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.title('Confusion Matrix — CSI Classifier')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=120)
plt.show()
print("Saved: confusion_matrix.png")

# ── Feature Importance ────────────────────────────────────────────────────────
importances = clf.feature_importances_
plt.figure(figsize=(12, 3))
plt.bar(range(len(importances)), importances, width=1.0, color='steelblue', alpha=0.8)
plt.title('Feature Importances (Random Forest)')
plt.xlabel('Feature Index')
plt.ylabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=120)
plt.show()
print("Saved: feature_importance.png")

# ── Save Model ────────────────────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
joblib.dump(clf,    MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
print(f"\nModel saved : {MODEL_PATH}")
print(f"Scaler saved: {SCALER_PATH}")
print("\nDone! Run predict.py for real-time detection.")
