"""
rnn_model.py
============
A clean, from-scratch RNN implementation using only NumPy.
No TensorFlow or PyTorch required.

Architecture
------------
Each student's 5 features are treated as a SEQUENCE of 5 time steps,
where the RNN processes one feature at a time and builds up a hidden
state that captures the cumulative "picture" of the student.

Time step 1: attendance  → hidden state h1
Time step 2: assignment  → hidden state h2  (uses h1)
Time step 3: quiz        → hidden state h3  (uses h2)
Time step 4: mid         → hidden state h4  (uses h3)
Time step 5: study_hours → hidden state h5  (uses h4)
Output: Dense layer on h5 → Pass/Fail probability
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Activation functions
# ──────────────────────────────────────────────────────────────────────────────

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1.0 - np.tanh(x) ** 2

def sigmoid(x):
    # Numerically stable sigmoid
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


# ──────────────────────────────────────────────────────────────────────────────
# RNN Class
# ──────────────────────────────────────────────────────────────────────────────

class SimpleRNN:
    """
    Vanilla RNN for binary classification.

    Parameters
    ----------
    input_size   : number of features per time step (1 here — each step is 1 feature)
    hidden_size  : number of hidden neurons (the "memory" capacity)
    output_size  : 1 for binary classification
    learning_rate: step size for gradient descent
    """

    def __init__(self, input_size=1, hidden_size=16, output_size=1,
                 learning_rate=0.001):
        self.input_size    = input_size
        self.hidden_size   = hidden_size
        self.output_size   = output_size
        self.lr            = learning_rate
        self._init_weights()

    def _init_weights(self):
        """Xavier / Glorot initialisation for stable gradients."""
        scale_xh = np.sqrt(2.0 / (self.input_size  + self.hidden_size))
        scale_hh = np.sqrt(2.0 / (self.hidden_size + self.hidden_size))
        scale_hy = np.sqrt(2.0 / (self.hidden_size + self.output_size))

        # Input → Hidden weights
        self.W_xh = np.random.randn(self.hidden_size, self.input_size)  * scale_xh
        # Hidden → Hidden (recurrent) weights  ← this is the RNN's "memory"
        self.W_hh = np.random.randn(self.hidden_size, self.hidden_size) * scale_hh
        # Hidden → Output weights
        self.W_hy = np.random.randn(self.output_size, self.hidden_size) * scale_hy

        # Biases
        self.b_h = np.zeros((self.hidden_size, 1))
        self.b_y = np.zeros((self.output_size, 1))

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(self, x_sequence):
        """
        x_sequence : shape (T, input_size)  — T time steps
        Returns: output probability, list of hidden states, list of pre-activations
        """
        T = x_sequence.shape[0]
        h = np.zeros((self.hidden_size, 1))   # initial hidden state = zeros

        self.h_states = [h]          # store all hidden states for BPTT
        self.z_states = []           # pre-activation values
        self.x_inputs = []           # store inputs for BPTT

        for t in range(T):
            x_t = x_sequence[t].reshape(-1, 1)   # (input_size, 1)
            self.x_inputs.append(x_t)

            # Core RNN equation:
            # h_t = tanh( W_xh · x_t  +  W_hh · h_{t-1}  +  b_h )
            z_t = self.W_xh @ x_t + self.W_hh @ h + self.b_h
            h   = tanh(z_t)

            self.z_states.append(z_t)
            self.h_states.append(h)

        # Output layer — only uses the LAST hidden state
        # y = sigmoid( W_hy · h_T + b_y )
        y_raw = self.W_hy @ h + self.b_y
        y_out = sigmoid(y_raw)

        self.last_h  = h
        self.y_raw   = y_raw
        self.y_out   = y_out
        return float(y_out.flatten()[0])

    # ── Loss ──────────────────────────────────────────────────────────────────

    @staticmethod
    def binary_cross_entropy(y_true, y_pred, eps=1e-8):
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    # ── Backward pass (BPTT — Backpropagation Through Time) ───────────────────

    def backward(self, y_true):
        """
        Computes gradients via Backpropagation Through Time (BPTT).
        Clips gradients to [-5, 5] to prevent exploding gradients.
        """
        T = len(self.x_inputs)

        # Gradient of loss w.r.t. output
        dL_dy = self.y_out - y_true          # BCE gradient w.r.t. sigmoid output

        # Output layer gradients
        dW_hy = dL_dy * self.last_h.T
        db_y  = dL_dy

        # Gradient flowing back into last hidden state
        dh_next = self.W_hy.T * dL_dy

        # Accumulate gradients for recurrent weights
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h  = np.zeros_like(self.b_h)

        # BPTT — unroll through time steps
        for t in reversed(range(T)):
            # Gradient through tanh activation
            dz = dh_next * tanh_derivative(self.z_states[t])

            dW_xh += dz @ self.x_inputs[t].T
            dW_hh += dz @ self.h_states[t].T   # h_{t-1} is h_states[t]
            db_h  += dz

            # Pass gradient to previous time step
            dh_next = self.W_hh.T @ dz

        # Gradient clipping — prevents exploding gradients (common in RNNs)
        clip = 5.0
        for grad in [dW_xh, dW_hh, dW_hy, db_h, db_y]:
            np.clip(grad, -clip, clip, out=grad)

        # Gradient descent update
        self.W_xh -= self.lr * dW_xh
        self.W_hh -= self.lr * dW_hh
        self.W_hy -= self.lr * dW_hy
        self.b_h  -= self.lr * db_h
        self.b_y  -= self.lr * db_y

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X_train, y_train, epochs=200, verbose=True):
        """
        Train the RNN one sample at a time (online / stochastic gradient descent).

        X_train : (n_samples, T)  — each row is a sequence of T feature values
        y_train : (n_samples,)    — binary labels
        """
        n = len(X_train)
        self.loss_history = []

        for epoch in range(1, epochs + 1):
            # Shuffle training data each epoch
            idx = np.random.permutation(n)
            X_shuffled = X_train[idx]
            y_shuffled = y_train[idx]

            epoch_loss = 0.0

            for i in range(n):
                x_seq = X_shuffled[i].reshape(-1, self.input_size)
                y_true = float(y_shuffled[i])

                y_pred    = self.forward(x_seq)
                loss      = self.binary_cross_entropy(y_true, y_pred)
                epoch_loss += loss
                self.backward(y_true)

            avg_loss = epoch_loss / n
            self.loss_history.append(avg_loss)

            if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == epochs):
                print(f"  Epoch {epoch:>3}/{epochs}  |  Loss: {avg_loss:.4f}")

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_proba(self, X):
        """Return Pass probability for each sample."""
        probs = []
        for i in range(len(X)):
            x_seq = X[i].reshape(-1, self.input_size)
            prob  = self.forward(x_seq)
            probs.append(prob)
        return np.array(probs)

    def predict(self, X, threshold=0.5):
        """Return binary predictions (0 or 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path="rnn_weights.npz"):
        np.savez(path,
                 W_xh=self.W_xh, W_hh=self.W_hh, W_hy=self.W_hy,
                 b_h=self.b_h,   b_y=self.b_y,
                 input_size=[self.input_size],
                 hidden_size=[self.hidden_size],
                 output_size=[self.output_size],
                 lr=[self.lr])
        print(f"RNN weights saved → {path}")

    @classmethod
    def load(cls, path="rnn_weights.npz"):
        data   = np.load(path)
        rnn    = cls(input_size  = int(data["input_size"][0]),
                     hidden_size = int(data["hidden_size"][0]),
                     output_size = int(data["output_size"][0]),
                     learning_rate = float(data["lr"][0]))
        rnn.W_xh = data["W_xh"]
        rnn.W_hh = data["W_hh"]
        rnn.W_hy = data["W_hy"]
        rnn.b_h  = data["b_h"]
        rnn.b_y  = data["b_y"]
        return rnn
