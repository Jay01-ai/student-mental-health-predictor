"""
Student Mental Health Burnout Predictor
Author: Jay Taleja
Description: Predicts student burnout risk using survey-based features
             like sleep hours, screen time, and academic workload.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── 1. Generate synthetic survey dataset ─────────────────────────────────────
np.random.seed(42)
n = 300

sleep_hours     = np.random.normal(6.5, 1.2, n).clip(3, 10)
screen_time     = np.random.normal(5.0, 1.5, n).clip(1, 12)
study_hours     = np.random.normal(4.0, 1.0, n).clip(1, 10)
social_activity = np.random.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3])   # low/med/high
anxiety_score   = np.random.randint(1, 11, n)

# Burnout label: 1 if high risk, 0 if low risk
burnout = (
    (sleep_hours < 6) |
    (screen_time > 7) |
    (anxiety_score > 7) |
    (study_hours > 7)
).astype(int)

df = pd.DataFrame({
    "sleep_hours":     sleep_hours,
    "screen_time_hrs": screen_time,
    "study_hours":     study_hours,
    "social_activity": social_activity,
    "anxiety_score":   anxiety_score,
    "burnout":         burnout
})

print("Dataset shape:", df.shape)
print("\nClass distribution:\n", df["burnout"].value_counts())
print("\nSample data:\n", df.head())

# ── 2. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Feature Distribution by Burnout Risk", fontsize=14, fontweight="bold")

for ax, col, color in zip(axes, ["sleep_hours", "screen_time_hrs", "anxiety_score"],
                          ["#2196F3", "#FF5722", "#9C27B0"]):
    df.groupby("burnout")[col].plot(kind="kde", ax=ax, legend=True)
    ax.set_title(col.replace("_", " ").title())
    ax.set_xlabel(col)
    ax.legend(["No Burnout", "Burnout"], title="Label")

plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150)
plt.show()
print("EDA plot saved → eda_distributions.png")

# ── 3. Preprocessing ──────────────────────────────────────────────────────────
X = df.drop("burnout", axis=1)
y = df["burnout"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 4. Model training ─────────────────────────────────────────────────────────
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# ── 5. Evaluation ─────────────────────────────────────────────────────────────
y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred,
      target_names=["No Burnout", "Burnout"]))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["No Burnout", "Burnout"])
ax.set_yticklabels(["No Burnout", "Burnout"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
ax.set_title(f"Confusion Matrix (Accuracy: {accuracy*100:.1f}%)", fontweight="bold")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved → confusion_matrix.png")
