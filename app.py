"""
app.py
======
Streamlit UI for the RNN Student Performance Evaluator.

Run with:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rnn_model import SimpleRNN


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RNN Student Evaluator",
    page_icon="🧠",
    layout="centered",
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    rnn    = SimpleRNN.load("rnn_weights.npz")
    scaler = joblib.load("scaler.joblib")
    return rnn, scaler

try:
    rnn, scaler = load_model()
    model_ok = True
except FileNotFoundError:
    model_ok = False


# ── Helpers ───────────────────────────────────────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    features        = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)
    prob_pass       = float(rnn.predict_proba(features_scaled)[0])
    prob_fail       = 1.0 - prob_pass
    pred            = 1 if prob_pass >= 0.5 else 0
    return pred, prob_fail, prob_pass

def tier(prob_pass):
    if prob_pass >= 0.80: return "High 🟢",   "#2ecc71"
    if prob_pass >= 0.55: return "Medium 🟡",  "#f39c12"
    return "Low 🔴", "#e74c3c"

FEATURES = ["attendance", "assignment", "quiz", "mid", "study_hours"]


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🧠 RNN Student Performance Evaluator")
st.markdown(
    "Uses a **Recurrent Neural Network (RNN)** built from scratch with NumPy.  \n"
    "Your 5 academic features are processed as a **time sequence** — the RNN "
    "maintains a hidden memory that updates after reading each feature."
)

# Explain the sequence
with st.expander("ℹ️ How the RNN reads a student (click to expand)"):
    st.markdown("""
    ```
    attendance → [RNN cell] → h₁
                               ↓
    assignment → [RNN cell] → h₂
                               ↓
    quiz       → [RNN cell] → h₃
                               ↓
    mid        → [RNN cell] → h₄
                               ↓
    study_hrs  → [RNN cell] → h₅ → sigmoid → Pass/Fail probability
    ```
    Each hidden state **h** carries memory of all previous features.  
    `h_t = tanh( W_xh · x_t + W_hh · h_{t-1} + b )`
    """)

st.markdown("---")

if not model_ok:
    st.error(
        "⚠️ Model files not found.  \n"
        "Run `python train_rnn.py` first to train and save the RNN."
    )
    st.stop()

# ── Sliders ───────────────────────────────────────────────────────────────────
st.subheader("📋 Student Profile")

col1, col2 = st.columns(2)
with col1:
    attendance  = st.slider("Attendance (%)",     0, 100, 75)
    assignment  = st.slider("Assignment Score",   0, 100, 70)
    study_hours = st.slider("Daily Study Hours",  0,  24,  5)
with col2:
    quiz = st.slider("Quiz Score",     0, 100, 65)
    mid  = st.slider("Mid-Term Score", 0, 100, 60)

st.markdown("---")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔍 Evaluate with RNN", use_container_width=True):
    pred, prob_fail, prob_pass = evaluate_student(
        attendance, assignment, quiz, mid, study_hours
    )
    tier_label, tier_color = tier(prob_pass)

    st.markdown("### 📊 RNN Prediction")

    if pred == 1:
        st.success(f"## ✅  PASS   (Confidence: {prob_pass:.1%})")
    else:
        st.error(f"## ❌  FAIL   (Confidence: {prob_fail:.1%})")

    st.info(f"**Performance Tier:** {tier_label}")

    # Probability bar chart
    fig, ax = plt.subplots(figsize=(5, 2.5))
    bars = ax.barh(["Fail", "Pass"], [prob_fail, prob_pass],
                   color=["#e74c3c", "#2ecc71"], edgecolor="white")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.set_title("RNN Confidence")
    for bar, val in zip(bars, [prob_fail, prob_pass]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Sequence visualisation — show hidden state magnitude per step
    st.markdown("#### 🔄 RNN Hidden State Activity (per time step)")
    features_scaled = scaler.transform(
        np.array([[attendance, assignment, quiz, mid, study_hours]])
    )
    x_seq = features_scaled[0].reshape(-1, 1)

    h = np.zeros((rnn.hidden_size, 1))
    h_norms = []
    for t in range(len(x_seq)):
        z = rnn.W_xh @ x_seq[t:t+1].T + rnn.W_hh @ h + rnn.b_h
        h = np.tanh(z)
        h_norms.append(float(np.linalg.norm(h)))

    fig2, ax2 = plt.subplots(figsize=(6, 2.8))
    ax2.plot(FEATURES, h_norms, "o-", color="#3498db", linewidth=2, markersize=8)
    ax2.fill_between(range(5), h_norms, alpha=0.15, color="#3498db")
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(FEATURES, rotation=15, ha="right")
    ax2.set_ylabel("‖h_t‖  (memory magnitude)")
    ax2.set_title("How the RNN's memory evolves across the sequence")
    ax2.grid(True, alpha=0.3)
    ax2.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    # Interpretation
    st.markdown("#### 💡 Interpretation")
    if prob_pass >= 0.80:
        st.write("Strong performance across all indicators — very likely to pass.")
    elif prob_pass >= 0.60:
        st.write("Moderate chance. Improving quiz and mid-term scores would help.")
    elif prob_pass >= 0.40:
        st.write("Borderline — significant effort needed in multiple areas.")
    else:
        st.write("High failure risk — immediate academic support is recommended.")

    # Input table
    st.markdown("#### 📌 Input Summary")
    st.table({
        "Feature" : ["Attendance", "Assignment", "Quiz", "Mid-Term", "Study Hours"],
        "Value"   : [attendance, assignment, quiz, mid, study_hours],
    })

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("RNN built from scratch with NumPy · Backpropagation Through Time (BPTT) · Deep Learning Assignment")
