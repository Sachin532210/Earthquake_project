# EarthGuard — Live Earthquake Detection Dashboard

This project is a real-time earthquake detection system that uses **Channel State Information (CSI)** from Wi-Fi signals to sense seismic activity. It features a Flask + SocketIO backend with an AI classifier trained to distinguish between quiet environments, human activity, and seismic events.

## Features
- **Live CSI Monitoring**: Real-time visualization of amplitude per subcarrier.
- **AI Prediction**: Classifies activity into `Quiet`, `Human`, or `Seismic` using a pre-trained Scikit-Learn model.
- **Visual Dashboard**: Beautiful, dark-themed dashboard with live charts and alert history.
- **SMS Alerts**: Integration with Twilio to send emergency notifications when seismic activity is detected.
- **Data Collection & Diagnostics**: Scripts to record new data samples and visualize signal heatmaps.

## Project Structure
- `app.py`: Main Flask + SocketIO server and dashboard.
- `train_model.py`: Script to train the classification model.
- `collect_data.py`: Utility to record raw CSI samples for training.
- `relay_csi.py`: Relay script for Raspberry Pi (Nexmon CSI).
- `diagnose_data.py`: Visualization tools for CSI data analysis.
- `templates/`: HTML/JS frontend for the dashboard.
- `model/`: Pre-trained models and scalers.
- `data/`: Dataset categorized by activity type.

## Getting Started
1. **Setup Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # or .\venv\Scripts\activate on Windows
   pip install flask flask-socketio numpy joblib scikit-learn twilio
   ```
2. **Run the Dashboard**:
   ```bash
   python app.py
   ```
3. **Open in Browser**: Navigate to `http://localhost:5000`.

## How it Works
The system listens for UDP packets containing raw CSI data (typically broadcast from a Raspberry Pi running Nexmon). It extracts features from a rolling window of 1000 packets and feeds them into a classifier every 50 packets to provide continuous monitoring.
