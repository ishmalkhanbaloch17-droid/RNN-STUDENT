"""
train_rnn.py
============
RNN-Based Student Performance Evaluator
Tasks 1 → 8: Load, preprocess, train, evaluate, and save the model.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

from rnn_model import SimpleRNN

np.random.seed(42)


# ──────────────────────────────────────────────────────────────────────────────
# TASK 1 — Understand the Dataset
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("TASK 1 — Dataset Overview")
print("=" * 60)

df = pd.read_excel("dataset.xlsx")

print(f"\nShape  : {df.shape}  ({df.shape[0]} students, {df.shape[1]} columns)")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())

print("""
Column descriptions
-------------------
  attendance  : % of classes attended                  (0–100)
  assignment  : marks scored in assignments             (0–100)
  quiz        : marks scored in quizzes                 (0–100)
  mid         : marks scored in mid-term exam           (0–100)
  study_hours : average daily self-study hours          (0–24)
  result      : PASS (1) or FAIL (0)  ← TARGET

Problem type → CLASSIFICATION  (binary: 0 or 1)

Why RNN for this dataset?
-------------------------
An RNN treats each student's 5 features as an ordered SEQUENCE:
  attendance → assignment → quiz → mid → study_hours

At each step the RNN updates a "hidden state" — a memory vector
that accumulates context from all previous features. This lets the
network capture interactions like:
  "Low attendance AND low assignment → hidden state signals risk
   even before seeing the quiz score."
This temporal / sequential reasoning is the core strength of RNNs.
""")

print("Class distribution:")
print(df["result"].value_counts().rename({0: "Fail (0)", 1: "Pass (1)"}))


# ──────────────────────────────────────────────────────────────────────────────
# TASK 3 — Data Preprocessing
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 3 — Data Preprocessing")
print("=" * 60)

FEATURE_COLS = ["attendance", "assignment", "quiz", "mid", "study_hours"]
X = df[FEATURE_COLS].values
y = df["result"].values

print(f"\nInput  (X) shape : {X.shape}")
print(f"Target (y) shape : {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("""
Why scaling is required for RNN
--------------------------------
The RNN computes:  h_t = tanh( W_xh · x_t + W_hh · h_{t-1} + b )

The tanh function saturates (output ≈ ±1) when input magnitudes are large.
A raw attendance value of 90 would push tanh into saturation immediately,
making the gradient nearly zero (vanishing gradient) and preventing learning.

StandardScaler maps all features to mean=0, std=1 → inputs stay in the
linear region of tanh → gradients flow cleanly through BPTT.
""")


# ──────────────────────────────────────────────────────────────────────────────
# TASK 4 — Build RNN Model
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("TASK 4 — Build RNN Model")
print("=" * 60)

print("""
RNN Concepts
------------
  Neurons         : Each hidden neuron stores one element of the hidden
                    state vector h_t. With hidden_size=16, we have a 16-
                    dimensional memory at each time step.

  Recurrent Weights (W_hh) : This weight matrix connects h_{t-1} to h_t.
                    It is the "memory" — shared across ALL time steps.
                    This weight sharing is what makes RNNs parameter-efficient.

  Activation (tanh): Chosen over ReLU for RNNs because tanh is bounded
                    [-1, 1], preventing hidden states from growing
                    unboundedly as they are multiplied across many steps.

  BPTT            : Backpropagation Through Time — we "unroll" the RNN
                    across all T time steps and compute gradients backwards
                    through each step. Gradient clipping prevents explosion.

Architecture
------------
  Input  size  : 1  (one feature per time step)
  Sequence len : 5  (5 features = 5 time steps)
  Hidden size  : 16 neurons
  Output size  : 1  (sigmoid → Pass probability)

  Equations
  ---------
  h_t = tanh( W_xh · x_t  +  W_hh · h_{t-1}  +  b_h )   [recurrent step]
  y   = sigmoid( W_hy · h_T  +  b_y )                      [output from last h]

Parameter count
---------------
""")

H, I, O = 16, 1, 1
params = H*I + H*H + O*H + H + O
print(f"  W_xh : {H} × {I} = {H*I}")
print(f"  W_hh : {H} × {H} = {H*H}   ← recurrent weights")
print(f"  W_hy : {O} × {H} = {O*H}")
print(f"  b_h  : {H}")
print(f"  b_y  : {O}")
print(f"  ─────────────────")
print(f"  Total: {params} trainable parameters")


# ──────────────────────────────────────────────────────────────────────────────
# TASK 5 — Train the Model
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 5 — Train RNN")
print("=" * 60)

rnn = SimpleRNN(input_size=1, hidden_size=16, output_size=1,
                learning_rate=0.005)

print("\nTraining RNN via Backpropagation Through Time (BPTT)…\n")
rnn.fit(X_train_scaled, y_train, epochs=200, verbose=True)
print("\nTraining complete! ✅")


# ──────────────────────────────────────────────────────────────────────────────
# TASK 6 — Evaluate Model
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 6 — Model Evaluation")
print("=" * 60)

y_pred_prob = rnn.predict_proba(X_test_scaled)
y_pred      = rnn.predict(X_test_scaled)
acc         = accuracy_score(y_test, y_pred)

print(f"\nAccuracy : {acc * 100:.2f}%")
print("""
What this accuracy means
------------------------
The RNN correctly predicted Pass or Fail for {acc:.0f}% of students
it had never seen during training.

Mistakes the model makes
------------------------
False Positive (FP): Predicts Pass but student actually Fails
  → These students might not get extra help they need.
False Negative (FN): Predicts Fail but student actually Passes
  → Unnecessary concern raised about a student who would pass.

In education, FNs are usually less harmful than FPs, so a lower
decision threshold (e.g. 0.4 instead of 0.5) could be considered.
""".format(acc=acc * 100))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title("Confusion Matrix — RNN Student Evaluator")

# ── Plot 2: Training Loss Curve ───────────────────────────────────────────────
axes[1].plot(rnn.loss_history, color="#e74c3c", linewidth=2)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Binary Cross-Entropy Loss")
axes[1].set_title("RNN Training Loss Curve")
axes[1].grid(True, alpha=0.3)
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("rnn_evaluation.png", dpi=150)
print("Evaluation plots saved → rnn_evaluation.png")


# ──────────────────────────────────────────────────────────────────────────────
# TASK 7 — Evaluation Function
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 7 — evaluate_student() function (demo)")
print("=" * 60)

def evaluate_student(attendance, assignment, quiz, mid, study_hours,
                     _rnn=rnn, _scaler=scaler):
    """
    Predict whether a new student will Pass (1) or Fail (0) using the RNN.

    The 5 features are treated as a TIME SEQUENCE fed one-by-one into the RNN:
        Step 1: attendance  → h1
        Step 2: assignment  → h2  (informed by h1)
        Step 3: quiz        → h3  (informed by h2)
        Step 4: mid         → h4  (informed by h3)
        Step 5: study_hours → h5  (informed by h4)
    Final prediction comes from h5 passed through the output layer.

    Parameters
    ----------
    attendance, assignment, quiz, mid, study_hours : numeric

    Returns
    -------
    dict with prediction, label, probability_pass, interpretation
    """
    features        = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = _scaler.transform(features)
    prob_pass       = float(_rnn.predict_proba(features_scaled)[0])
    prob_fail       = 1.0 - prob_pass
    pred            = 1 if prob_pass >= 0.5 else 0
    label           = "Pass ✅" if pred == 1 else "Fail ❌"

    if prob_pass >= 0.80:
        interpretation = "Strong performance indicators — very likely to pass."
    elif prob_pass >= 0.60:
        interpretation = "Moderate chance. Improvement in weak areas recommended."
    elif prob_pass >= 0.40:
        interpretation = "Borderline — significant effort needed to pass."
    else:
        interpretation = "High failure risk — immediate academic support needed."

    return {
        "prediction"       : pred,
        "label"            : label,
        "probability_pass" : round(prob_pass, 4),
        "probability_fail" : round(prob_fail, 4),
        "interpretation"   : interpretation,
    }

print()
examples = [
    (90, 95, 88, 80, 10, "High achiever"),
    (40, 30, 25, 20,  1, "Struggling student"),
    (75, 70, 65, 60,  6, "Average student"),
    (60, 50, 45, 40,  3, "Below-average student"),
]
for att, asgn, quiz, mid, sh, desc in examples:
    r = evaluate_student(att, asgn, quiz, mid, sh)
    print(f"  [{desc:<22}]  →  {r['label']}   "
          f"Pass prob: {r['probability_pass']:.1%}")


# ──────────────────────────────────────────────────────────────────────────────
# TASK 8 — Save Model
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 8 — Saving RNN & Scaler")
print("=" * 60)

rnn.save("rnn_weights.npz")
joblib.dump(scaler, "scaler.joblib")
print("Saved → rnn_weights.npz")
print("Saved → scaler.joblib")

print("""
Why BOTH must be saved
----------------------
rnn_weights.npz : Contains all learned weight matrices (W_xh, W_hh, W_hy)
                  and bias vectors. These encode the learned function.
scaler.joblib   : Contains the mean and std computed from training data.
                  The RNN ONLY understands scaled inputs (mean=0, std=1).
                  Feeding raw values would shift the sequence values far
                  outside the range the RNN was trained on → wrong predictions.
""")

print("=" * 60)
print("RNN Training Pipeline Complete! ✅")
print("=" * 60)
