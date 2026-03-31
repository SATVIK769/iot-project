from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

app = Flask(__name__)
CORS(app)  # Allow React frontend to call this API

# ─────────────────────────────────────────
# Train & save model on startup
# ─────────────────────────────────────────
scaler = StandardScaler()
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=3,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)

def train_model():
    """Load parsed_data.csv, simulate features, train model."""
    # ── Load your Cooja log CSV ──
    # Change this path to where your parsed_data.csv actually is
    CSV_PATH = os.path.join(os.path.dirname(__file__), 'parsed_data.csv')

    df = pd.read_csv(CSV_PATH)
    n  = len(df)

    np.random.seed(42)
    df['pir_value']   = np.clip(np.random.randint(0, 100, n) + np.random.normal(0, 10, n), 0, 100)
    df['rssi']        = np.random.randint(-90, -40, n)
    df['temperature'] = np.random.randint(20, 40, n)
    df['time_diff']   = df['time'].diff().fillna(0)
    df['is_sink']     = (df['sender_id'] == 1).astype(int)

    # Labels
    df['motion'] = ((df['pir_value'] > 55) & (df['rssi'] > -75)).astype(int)
    noise_mask   = np.random.random(n) < 0.15
    df.loc[noise_mask, 'motion'] = 1 - df.loc[noise_mask, 'motion']

    features = ['pir_value', 'rssi', 'temperature', 'time_diff', 'sender_id', 'is_sink']
    X = df[features]
    y = df['motion']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler.fit(X_train)
    model.fit(scaler.transform(X_train), y_train)
    print(f"[WSN] Model trained on {len(df)} samples.")

train_model()

# ─────────────────────────────────────────
# Distance estimation helper
# Estimates distance moved based on RSSI using
# log-distance path loss model:  d = 10^((TxPower - RSSI) / (10 * n))
# TxPower ≈ -40 dBm (1m reference), path-loss exponent n=3 for indoor WSN
# ─────────────────────────────────────────
def estimate_distance(rssi: float, pir_value: float) -> float:
    TX_POWER   = -40.0   # dBm at 1 metre
    PATH_LOSS_EXP = 3.0  # indoor environment
    distance = 10 ** ((TX_POWER - rssi) / (10 * PATH_LOSS_EXP))
    # Scale slightly by PIR — higher PIR → subject is closer
    pir_factor = 1.0 - (pir_value / 200.0)   # 0.5 – 1.0
    return round(distance * pir_factor, 2)


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        features = np.array([[
            float(data['pir_value']),
            float(data['rssi']),
            float(data['temperature']),
            float(data['time_diff']),
            float(data['sender_id']),
            int(data['is_sink'])
        ]])

        scaled   = scaler.transform(features)
        pred     = model.predict(scaled)[0]
        proba    = model.predict_proba(scaled)[0]
        confidence = round(float(max(proba)) * 100, 1)

        motion_detected = bool(pred == 1)
        distance = estimate_distance(float(data['rssi']), float(data['pir_value'])) if motion_detected else 0.0

        return jsonify({
            'motion_detected': motion_detected,
            'label':           'Motion Detected' if motion_detected else 'No Motion',
            'confidence':      confidence,
            'distance_m':      distance,
            'proba_motion':    round(float(proba[1]) * 100, 1),
            'proba_no_motion': round(float(proba[0]) * 100, 1),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'RandomForestClassifier', 'trees': 50})


if __name__ == '__main__':
    app.run(debug=True, port=5000)