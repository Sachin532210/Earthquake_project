-- Create the database
CREATE DATABASE IF NOT EXISTS earthquake_db;
USE earthquake_db;

-- Table for application configuration
CREATE TABLE IF NOT EXISTS app_config (
    id INT AUTO_INCREMENT PRIMARY KEY,
    sms_number VARCHAR(255) DEFAULT '',
    sms_enabled BOOLEAN DEFAULT TRUE,
    twilio_sid VARCHAR(255) DEFAULT '',
    twilio_token VARCHAR(255) DEFAULT '',
    twilio_from VARCHAR(255) DEFAULT ''
);

-- Table for alert history
CREATE TABLE IF NOT EXISTS alert_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    time DATETIME DEFAULT CURRENT_TIMESTAMP,
    message TEXT
);

-- Table for prediction logs
CREATE TABLE IF NOT EXISTS prediction_log (
    id INT AUTO_INCREMENT PRIMARY KEY,
    time DATETIME DEFAULT CURRENT_TIMESTAMP,
    label VARCHAR(50),
    proba_quiet FLOAT,
    proba_human FLOAT,
    proba_seismic FLOAT
);

-- Table for user accounts
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(255) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL
);

-- Insert default admin user
INSERT IGNORE INTO users (username, password) VALUES ('admin', 'admin');

-- Insert default config
INSERT IGNORE INTO app_config (id) VALUES (1);
