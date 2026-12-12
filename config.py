"""Shared configuration for ORBITALINK."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DATA_PATH = DATA_DIR / "telemetry_dataset.csv"
METRICS_PATH = REPORT_DIR / "metrics.json"

RANDOM_SEED = 42
N_MISSIONS = 12
ROWS_PER_MISSION = 1_400
SAMPLE_INTERVAL_SECONDS = 2
LATE_SLA_MS = 60_000  # Buffered-delivery demo SLA; set per mission profile, never universal.

NUMERIC_FEATURES = [
    "mission_elapsed_s",
    "altitude_km",
    "velocity_mps",
    "acceleration_g",
    "slant_range_km",
    "propagation_delay_ms_est",
    "elevation_angle_deg",
    "contact_available",
    "relay_available",
    "time_to_next_contact_s",
    "ground_station_load_pct",
    "network_backlog_mb",
    "channel_bandwidth_mbps",
    "tx_power_dbm",
    "snr_db",
    "link_margin_db",
    "rssi_dbm",
    "ber_estimate",
    "packet_loss_pct_est",
    "packet_size_kb",
    "queue_depth_packets",
    "onboard_buffer_pct",
    "recent_error_rate_pct",
    "antenna_pointing_error_deg",
    "weather_attenuation_db",
    "temperature_c",
]

CATEGORICAL_FEATURES = ["mission_phase", "relay_mode", "ground_station_id"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ANOMALY_FEATURES = [
    "snr_db", "link_margin_db", "packet_loss_pct_est", "ground_station_load_pct",
    "network_backlog_mb", "queue_depth_packets", "onboard_buffer_pct",
    "recent_error_rate_pct", "antenna_pointing_error_deg", "ber_estimate",
    "contact_available", "relay_available", "weather_attenuation_db",
]
