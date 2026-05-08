"""
app.py — Earthquake Detection Live Dashboard
Flask + SocketIO backend that:
  - Receives live CSI packets from Raspberry Pi relay
  - Runs AI model prediction in real-time
  - Streams data to browser dashboard via WebSocket
  - Sends SMS alert on seismic detection (via Twilio)

Run: python app.py
Then open: http://localhost:5000
"""

import os
import time
import socket
import threading
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

# ── Twilio SMS (optional) ─────────────────────────────────────────────────────
try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False

# ── Configuration ─────────────────────────────────────────────────────────────
UDP_PORT          = 5500
WINDOW_SIZE       = 1000   # packets for one prediction
PREDICT_EVERY     = 50     # re-predict every N new packets
SEISMIC_COOLDOWN  = 30     # seconds between SMS alerts

# Twilio credentials — set these or use the dashboard UI
TWILIO_SID        = os.getenv('TWILIO_SID',   '')
TWILIO_TOKEN      = os.getenv('TWILIO_TOKEN', '')
TWILIO_FROM       = os.getenv('TWILIO_FROM',  '')  # e.g. +1234567890

CATEGORIES = ['quiet', 'human', 'seismic']

# ── Load Model ────────────────────────────────────────────────────────────────
print("Loading model...")
clf    = joblib.load('model/csi_classifier.pkl')
scaler = joblib.load('model/scaler.pkl')
print("Model loaded.")

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'csi-earthquake-2024'
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='threading')

# ── Shared State ──────────────────────────────────────────────────────────────
state = {
    'sms_number'     : '',
    'twilio_sid'     : TWILIO_SID,
    'twilio_token'   : TWILIO_TOKEN,
    'twilio_from'    : TWILIO_FROM,
    'last_sms_time'  : 0,
    'last_prediction': 'quiet',
    'last_proba'     : [1.0, 0.0, 0.0],
    'packet_count'   : 0,
    'alert_history'  : [],
    'sms_enabled'    : True,
}

# ── Feature Extraction (same as train_model.py) ───────────────────────────────
def extract_features(sample):
    t_mean = np.mean(sample, axis=0)
    t_std  = np.std(sample,  axis=0)
    half   = sample.shape[1] // 2
    amplitude = np.sqrt(sample[:, :half].astype(np.float32)**2 +
                        sample[:, half:].astype(np.float32)**2)
    amp_mean = np.mean(amplitude, axis=0)
    amp_std  = np.std(amplitude,  axis=0)
    global_feats = np.array([
        np.mean(np.var(sample, axis=0)),
        np.std(np.var(sample, axis=0)),
        np.max(np.var(sample, axis=0)),
        np.percentile(np.var(sample, axis=0), 90),
        np.percentile(np.var(sample, axis=0), 10),
        np.mean(np.abs(sample)),
        np.std(sample),
        np.mean(amplitude),
        np.std(amplitude),
    ])
    return np.concatenate([t_mean, t_std, amp_mean, amp_std, global_feats])

# ── SMS Alert ─────────────────────────────────────────────────────────────────
def send_sms_alert(number):
    if not TWILIO_AVAILABLE:
        print("[SMS] Twilio not installed. Run: pip install twilio")
        return False
    if not all([state['twilio_sid'], state['twilio_token'], state['twilio_from']]):
        print("[SMS] Twilio credentials not configured.")
        return False
    try:
        client = TwilioClient(state['twilio_sid'], state['twilio_token'])
        msg = client.messages.create(
            body="🚨 EARTHQUAKE ALERT! Seismic activity detected by CSI sensor. Stay safe!",
            from_=state['twilio_from'],
            to=number
        )
        print(f"[SMS] Sent to {number} | SID: {msg.sid}")
        return True
    except Exception as e:
        print(f"[SMS] Error: {e}")
        return False

# ── UDP Listener Thread ───────────────────────────────────────────────────────
def udp_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.settimeout(1.0)
    sock.bind(('0.0.0.0', UDP_PORT))
    print(f"[UDP] Listening on port {UDP_PORT}...")

    buffer = []
    expected_len = None
    packets_since_predict = 0

    while True:
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        except Exception as e:
            print(f"[UDP] Error: {e}")
            continue

        if len(data) <= 18:
            continue

        payload = np.frombuffer(data[18:], dtype=np.int16).copy()

        # Lock payload length from first packet
        if expected_len is None:
            expected_len = len(payload)
            print(f"[UDP] Payload length locked: {expected_len} int16 values")

        # Normalize length
        if len(payload) >= expected_len:
            payload = payload[:expected_len]
        else:
            payload = np.pad(payload, (0, expected_len - len(payload)))

        buffer.append(payload)
        state['packet_count'] += 1
        packets_since_predict += 1

        # Keep rolling window
        if len(buffer) > WINDOW_SIZE:
            buffer.pop(0)

        # Emit raw CSI (amplitude per subcarrier) every packet
        half = expected_len // 2
        amplitude = np.sqrt(
            payload[:half].astype(np.float32)**2 +
            payload[half:].astype(np.float32)**2
        ).tolist()

        socketio.emit('csi_data', {
            'amplitude'   : amplitude[:64],       # first 64 values for chart
            'packet_count': state['packet_count'],
            'buffer_size' : len(buffer),
        })

        # Run prediction once we have enough data
        if len(buffer) >= WINDOW_SIZE and packets_since_predict >= PREDICT_EVERY:
            packets_since_predict = 0
            sample  = np.array(buffer[-WINDOW_SIZE:])
            feats   = extract_features(sample).reshape(1, -1)
            feats_s = scaler.transform(feats)
            pred    = int(clf.predict(feats_s)[0])
            proba   = clf.predict_proba(feats_s)[0].tolist()
            label   = CATEGORIES[pred]

            state['last_prediction'] = label
            state['last_proba']      = proba

            socketio.emit('prediction', {
                'label'      : label,
                'proba'      : proba,
                'categories' : CATEGORIES,
                'timestamp'  : time.strftime('%H:%M:%S'),
            })

            # Seismic alert
            if label == 'seismic':
                now = time.time()
                if now - state['last_sms_time'] > SEISMIC_COOLDOWN:
                    state['last_sms_time'] = now
                    alert = {
                        'time'   : time.strftime('%H:%M:%S'),
                        'message': '🚨 Seismic activity detected!',
                    }
                    state['alert_history'].insert(0, alert)
                    state['alert_history'] = state['alert_history'][:20]
                    socketio.emit('seismic_alert', alert)

                    if state['sms_enabled'] and state['sms_number']:
                        threading.Thread(
                            target=send_sms_alert,
                            args=(state['sms_number'],),
                            daemon=True
                        ).start()

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    return jsonify({
        'packet_count'   : state['packet_count'],
        'last_prediction': state['last_prediction'],
        'last_proba'     : state['last_proba'],
        'alert_history'  : state['alert_history'],
        'sms_number'     : state['sms_number'],
        'sms_enabled'    : state['sms_enabled'],
    })

@app.route('/api/sms-config', methods=['POST'])
def sms_config():
    data = request.json
    state['sms_number']   = data.get('number',      state['sms_number'])
    state['sms_enabled']  = data.get('enabled',     state['sms_enabled'])
    state['twilio_sid']   = data.get('twilio_sid',  state['twilio_sid'])
    state['twilio_token'] = data.get('twilio_token',state['twilio_token'])
    state['twilio_from']  = data.get('twilio_from', state['twilio_from'])
    return jsonify({'status': 'ok', 'number': state['sms_number']})

@app.route('/api/test-sms', methods=['POST'])
def test_sms():
    number = request.json.get('number', state['sms_number'])
    if not number:
        return jsonify({'status': 'error', 'message': 'No phone number set'})
    success = send_sms_alert(number)
    return jsonify({'status': 'ok' if success else 'error'})

@app.route('/api/clear-history', methods=['POST'])
def clear_history():
    state['alert_history'] = []
    return jsonify({'status': 'ok'})

# ── Start ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    t = threading.Thread(target=udp_listener, daemon=True)
    t.start()
    print("Dashboard: http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
