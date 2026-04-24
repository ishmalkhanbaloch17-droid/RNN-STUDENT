"""
predict.py
==========
Reusable RNN evaluation module.
Loads saved weights + scaler and exposes evaluate_student().
Also contains a command-line interface (Task 9 Option A).
"""

import numpy as np
import joblib
import os

from rnn_model import SimpleRNN


def load_artifacts(weights_path="rnn_weights.npz", scaler_path="scaler.joblib"):
    """Load trained RNN weights and scaler from disk."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"'{weights_path}' not found. Run train_rnn.py first."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"'{scaler_path}' not found. Run train_rnn.py first."
        )
    rnn    = SimpleRNN.load(weights_path)
    scaler = joblib.load(scaler_path)
    return rnn, scaler


def evaluate_student(attendance, assignment, quiz, mid, study_hours,
                     rnn=None, scaler=None):
    """
    Predict Pass or Fail for a new student using the trained RNN.

    The RNN processes features as a sequence of 5 time steps:
      t=1: attendance  →  t=2: assignment  →  t=3: quiz
      t=4: mid         →  t=5: study_hours  →  output

    Parameters
    ----------
    attendance   : float  – attendance %       (0–100)
    assignment   : float  – assignment score   (0–100)
    quiz         : float  – quiz score         (0–100)
    mid          : float  – mid-term score     (0–100)
    study_hours  : float  – daily study hours  (0–24)

    Returns
    -------
    dict:
        prediction       : 0 (Fail) or 1 (Pass)
        label            : "Fail ❌" or "Pass ✅"
        probability_pass : float
        probability_fail : float
        interpretation   : plain-English explanation
    """
    if rnn is None or scaler is None:
        rnn, scaler = load_artifacts()

    features        = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)
    prob_pass       = float(rnn.predict_proba(features_scaled)[0])
    prob_fail       = 1.0 - prob_pass
    pred            = 1 if prob_pass >= 0.5 else 0
    label           = "Pass ✅" if pred == 1 else "Fail ❌"

    if prob_pass >= 0.80:
        interpretation = "Strong performance — very likely to pass."
    elif prob_pass >= 0.60:
        interpretation = "Moderate chance. Focus on weaker subjects."
    elif prob_pass >= 0.40:
        interpretation = "Borderline — significant improvement needed."
    else:
        interpretation = "High failure risk — immediate intervention recommended."

    return {
        "prediction"       : pred,
        "label"            : label,
        "probability_pass" : round(prob_pass, 4),
        "probability_fail" : round(prob_fail, 4),
        "interpretation"   : interpretation,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Command-Line Interface (Task 9 Option A)
# ──────────────────────────────────────────────────────────────────────────────

def _get_float(prompt, lo, hi):
    while True:
        try:
            val = float(input(prompt))
            if lo <= val <= hi:
                return val
            print(f"  ⚠  Enter a value between {lo} and {hi}.")
        except ValueError:
            print("  ⚠  Invalid input. Enter a number.")


def run_cli():
    print("\n" + "=" * 55)
    print("  🎓  RNN Student Performance Evaluator  (CLI)")
    print("=" * 55)

    rnn, scaler = load_artifacts()

    while True:
        print("\nEnter student details:\n")
        attendance  = _get_float("  Attendance   (0–100) : ", 0, 100)
        assignment  = _get_float("  Assignment   (0–100) : ", 0, 100)
        quiz        = _get_float("  Quiz         (0–100) : ", 0, 100)
        mid         = _get_float("  Mid-term     (0–100) : ", 0, 100)
        study_hours = _get_float("  Study hours  (0–24 ) : ", 0, 24)

        r = evaluate_student(attendance, assignment, quiz, mid, study_hours,
                             rnn=rnn, scaler=scaler)

        print("\n" + "-" * 55)
        print(f"  Prediction       : {r['label']}")
        print(f"  Pass probability : {r['probability_pass']:.1%}")
        print(f"  Fail probability : {r['probability_fail']:.1%}")
        print(f"  Interpretation   : {r['interpretation']}")
        print("-" * 55)

        again = input("\nEvaluate another student? (y/n): ").strip().lower()
        if again != "y":
            break

    print("\nGoodbye! 👋\n")


if __name__ == "__main__":
    run_cli()
