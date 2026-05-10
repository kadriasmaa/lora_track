# server.py
# Serveur Flask — API REST pour LORA TRACK
# Lit le port série Arduino + Modèle ML + API Flutter
# PFE 2026
#
# Installation :
#   pip install flask flask-cors numpy pyserial pandas

from flask import Flask, jsonify, request
from flask_cors import CORS
import pickle
import json
import numpy as np
import serial
import threading
import time
import pandas as pd
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ─── Configuration ─────────────────────────────────────────────────────────────
SERIAL_PORT = "COM4"   # Modifier si nécessaire
BAUD_RATE   = 9600
OBSTACLE    = 0        # 0 = pas d'obstacle, 1 = obstacle

# ─── Chargement du modèle ML ───────────────────────────────────────────────────
print("Chargement du modèle ML...")

with open("lora_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model_info.json", "r") as f:
    model_info = json.load(f)

print(f"Modèle chargé : {model_info['best_model']}")
print(f"MAE           : {model_info['mae']} m")
print(f"R²            : {model_info['r2']}")

# ─── Stockage dernière mesure ──────────────────────────────────────────────────
latest_data = {
    "rssi":        0.0,
    "snr":         0.0,
    "temperature": 0.0,
    "humidity":    0.0,
    "obstacle":    0,
    "distance":    0.0,
    "status":      "normal",
    "timestamp":   datetime.now().isoformat(),
    "connected":   False
}

ALERT_THRESHOLD = 100.0

# ─── Fonctions ─────────────────────────────────────────────────────────────────
def predict_distance(rssi, snr, temperature, humidity, obstacle):
    features = pd.DataFrame(
        [[rssi, snr, temperature, humidity, obstacle]],
        columns=["rssi", "snr", "temperature", "humidity", "obstacle"]
    )

    # Le modèle prédit log(distance)
    log_distance = model.predict(features)[0]
    distance = np.exp(log_distance)

    return round(float(distance), 4)


def compute_status(distance):
    return "danger" if distance > ALERT_THRESHOLD else "normal"


def parse_csv_line(line):
    """
    Format Arduino :
    temperature,humidity,rssi,snr
    Exemple :
    23.40,58.80,-31,10.00
    """
    line = line.strip()
    parts = line.split(",")

    if len(parts) == 4:
        try:
            return {
                "temperature": float(parts[0]),
                "humidity":    float(parts[1]),
                "rssi":        float(parts[2]),
                "snr":         float(parts[3]),
            }
        except:
            pass

    return None


# ─── Thread lecture série ──────────────────────────────────────────────────────
def read_serial():
    global latest_data

    while True:
        try:
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)

            print(f"[OK] Arduino connecté sur {SERIAL_PORT}")
            latest_data["connected"] = True

            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()

                if not line:
                    continue

                parsed = parse_csv_line(line)

                if parsed is None:
                    continue

                temperature = parsed["temperature"]
                humidity    = parsed["humidity"]
                rssi        = parsed["rssi"]
                snr         = parsed["snr"]

                distance = predict_distance(
                    rssi, snr, temperature, humidity, OBSTACLE
                )

                status = compute_status(distance)

                latest_data = {
                    "rssi":        rssi,
                    "snr":         snr,
                    "temperature": temperature,
                    "humidity":    humidity,
                    "obstacle":    OBSTACLE,
                    "distance":    distance,
                    "status":      status,
                    "timestamp":   datetime.now().isoformat(),
                    "connected":   True
                }

                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"RSSI:{rssi} SNR:{snr} "
                    f"T:{temperature}°C H:{humidity}% "
                    f"→ {distance}m ({status.upper()})"
                )

        except serial.SerialException as e:
            print(f"[ERREUR] Port série : {e}")
            latest_data["connected"] = False
            time.sleep(3)


# ═══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "server":    "LORA TRACK API",
        "status":    "running",
        "model":     model_info["best_model"],
        "mae":       model_info["mae"],
        "r2":        model_info["r2"],
        "threshold": ALERT_THRESHOLD,
        "arduino":   latest_data["connected"],
        "timestamp": datetime.now().isoformat()
    })


@app.route("/latest", methods=["GET"])
def get_latest():
    return jsonify(latest_data)


@app.route("/data", methods=["POST"])
def receive_data():
    global latest_data

    body = request.get_json()

    if not body  or not any(body.keys()):
        return jsonify({"error": "Body JSON manquant"}), 400

    try:
        rssi        = float(body["rssi"])
        snr         = float(body["snr"])
        temperature = float(body["temperature"])
        humidity    = float(body["humidity"])
        obstacle    = int(body.get("obstacle", OBSTACLE))

        distance = predict_distance(
            rssi, snr, temperature, humidity, obstacle
        )

        status = compute_status(distance)

        latest_data = {
            "rssi": rssi,
            "snr": snr,
            "temperature": temperature,
            "humidity": humidity,
            "obstacle": obstacle,
            "distance": distance,
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "connected": True
        }

        return jsonify({
            "success": True,
            "distance": distance,
            "status": status
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json()

    if not body:
        return jsonify({"error": "Body JSON manquant"}), 400

    try:
        distance = predict_distance(
            float(body.get("rssi", 0)),
            float(body.get("snr", 0)),
            float(body.get("temperature", 0)),
            float(body.get("humidity", 0)),
            int(body.get("obstacle", 0))
        )

        return jsonify({
            "distance": distance,
            "status": compute_status(distance),
            "threshold": ALERT_THRESHOLD
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/threshold", methods=["GET"])
def get_threshold():
    return jsonify({"threshold": ALERT_THRESHOLD})


@app.route("/threshold", methods=["PUT"])
def set_threshold():
    global ALERT_THRESHOLD

    body = request.get_json()

    if not body or "threshold" not in body:
        return jsonify({"error": "Champ 'threshold' manquant"}), 400

    ALERT_THRESHOLD = float(body["threshold"])

    print(f"[SETTINGS] Seuil mis à jour : {ALERT_THRESHOLD} m")

    return jsonify({
        "threshold": ALERT_THRESHOLD,
        "success": True
    })


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("   LORA TRACK — Serveur Flask")
    print("=" * 50)
    print(f"   Port série  : {SERIAL_PORT}")
    print(f"   Seuil alerte: {ALERT_THRESHOLD} m")
    print("   URL locale  : http://localhost:5000")
    print("=" * 50 + "\n")

    threading.Thread(target=read_serial, daemon=True).start()

    app.run(host="0.0.0.0", port=5000, debug=False)