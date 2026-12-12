"""Generate a labelled, physics-informed synthetic space-telemetry dataset.

The dataset is simulated for research/education. It is not flight telemetry and
must not be used to certify or operate a real launch vehicle or spacecraft.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA_PATH, DATA_DIR, RANDOM_SEED, N_MISSIONS, ROWS_PER_MISSION, SAMPLE_INTERVAL_SECONDS, LATE_SLA_MS

PHASES = ["ascent", "max_q", "stage_separation", "orbital_insertion", "coast"]
FAULT_TYPES = ["rf_interference", "antenna_mispoint", "station_congestion", "relay_outage"]


def _phase_and_flight_state(t: np.ndarray):
    phase = np.select(
        [t < 150, t < 260, t < 390, t < 620],
        ["ascent", "max_q", "stage_separation", "orbital_insertion"],
        default="coast",
    )
    altitude = np.piecewise(
        t,
        [t < 150, (t >= 150) & (t < 260), (t >= 260) & (t < 390), t >= 390],
        [lambda x: 0.0045 * x**2 + 0.25 * x,
         lambda x: 135 + 0.11 * (x - 150),
         lambda x: 147 + 0.055 * (x - 260),
         lambda x: 154 + 0.018 * (x - 390)],
    )
    velocity = np.piecewise(
        t,
        [t < 150, (t >= 150) & (t < 260), (t >= 260) & (t < 390), t >= 390],
        [lambda x: 14.0 * x,
         lambda x: 2100 + 7.0 * (x - 150),
         lambda x: 2870 + 3.0 * (x - 260),
         lambda x: 3260 + 0.6 * (x - 390)],
    )
    return phase, altitude, velocity


def generate_dataset(
    n_missions: int = N_MISSIONS,
    rows_per_mission: int = ROWS_PER_MISSION,
    seed: int = RANDOM_SEED,
    output_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """Create mission-grouped telemetry batches and simulated delivery outcomes."""
    rng = np.random.default_rng(seed)
    records: list[pd.DataFrame] = []
    c_km_s = 299_792.458

    for mission_no in range(1, n_missions + 1):
        local_rng = np.random.default_rng(seed + mission_no * 101)
        t = np.arange(rows_per_mission, dtype=float) * SAMPLE_INTERVAL_SECONDS
        phase, altitude, velocity = _phase_and_flight_state(t)
        mission_id = f"MISSION_{mission_no:02d}"
        station = f"GS-{(mission_no - 1) % 4 + 1:02d}"
        station_offset = local_rng.uniform(0, 2 * np.pi)

        # Simplified geometry/contact schedule. A relay can extend coverage when
        # a direct ground-station line of sight is not available.
        elevation = np.maximum(0.0, 78.0 * np.sin(2 * np.pi * (t / 720.0) + station_offset))
        direct_contact = elevation >= 7.0
        relay_phase = np.sin(2 * np.pi * (t / 1_050.0) + station_offset + 0.8)
        relay_available = relay_phase > -0.12

        # Inject short-lived communication faults with known ground truth.
        fault_mask = np.zeros(rows_per_mission, dtype=bool)
        fault_type = np.full(rows_per_mission, "none", dtype=object)
        fault_effect = {name: np.zeros(rows_per_mission, dtype=float) for name in FAULT_TYPES}
        n_faults = int(local_rng.integers(3, 7))
        for _ in range(n_faults):
            start = int(local_rng.integers(30, max(31, rows_per_mission - 40)))
            duration = int(local_rng.integers(8, 35))
            stop = min(rows_per_mission, start + duration)
            kind = str(local_rng.choice(FAULT_TYPES))
            fault_mask[start:stop] = True
            fault_type[start:stop] = kind
            fault_effect[kind][start:stop] = 1.0

        rf_fault = fault_effect["rf_interference"]
        pointing_fault = fault_effect["antenna_mispoint"]
        congestion_fault = fault_effect["station_congestion"]
        relay_fault = fault_effect["relay_outage"]

        relay_available = relay_available & (relay_fault == 0)
        contact_available = direct_contact | relay_available

        # The next-contact time is assumed to be available from the mission's
        # contact schedule, not inferred from the future packet arrival time.
        time_to_next_contact = np.where(
            contact_available,
            0.0,
            local_rng.uniform(8.0, 115.0, rows_per_mission),
        )

        slant_range = np.clip(
            650 + 1.7 * t + 900 * np.maximum(0, np.sin(t / 185 + station_offset))
            + local_rng.normal(0, 85, rows_per_mission),
            450, 5_800,
        )
        relay_mode = np.where(relay_available, "relay_or_direct", "store_and_forward")
        # A relay path is longer, so use a simplified extra path distance.
        path_range = slant_range + np.where(relay_available & ~direct_contact, 35_786.0, 0.0)
        propagation_ms = path_range / c_km_s * 1_000.0

        station_load = np.clip(
            38 + 16 * np.sin(t / 170 + station_offset) + local_rng.normal(0, 7, rows_per_mission)
            + 35 * congestion_fault,
            4, 99,
        )
        packet_size = local_rng.uniform(8, 96, rows_per_mission)
        bandwidth = local_rng.uniform(4.0, 28.0, rows_per_mission)
        tx_power = local_rng.normal(31.0, 1.6, rows_per_mission)
        weather_attenuation = np.clip(local_rng.gamma(1.2, 0.55, rows_per_mission), 0, 4.5)
        pointing_error = np.clip(
            np.abs(local_rng.normal(0.075, 0.045, rows_per_mission)) + 0.52 * pointing_fault,
            0.005, 1.8,
        )
        range_loss_db = 20 * np.log10(np.maximum(path_range, 1) / 1_000.0)
        snr = (
            18.2 + 0.48 * (tx_power - 31.0) - range_loss_db
            - weather_attenuation - 7.4 * pointing_error - 7.5 * rf_fault
            + local_rng.normal(0, 1.35, rows_per_mission)
        )
        snr = np.clip(snr, -2.0, 28.0)
        link_margin = snr - 8.0 + local_rng.normal(0, 0.35, rows_per_mission)
        rssi = -116 + 0.72 * snr + 0.4 * (tx_power - 31) + local_rng.normal(0, 1.2, rows_per_mission)

        # Approximate packet error probability rises non-linearly as SNR falls.
        packet_error_probability = 0.002 + 0.24 / (1.0 + np.exp(np.clip((snr - 7.0) / 1.8, -30, 30)))
        packet_error_probability += np.clip(pointing_error - 0.1, 0, 1) * 0.04
        packet_error_probability = np.clip(packet_error_probability, 0.0005, 0.35)
        packet_loss_pct = packet_error_probability * 100.0
        ber_estimate = np.clip(packet_error_probability / np.maximum(packet_size * 8_000, 1), 1e-9, 1e-4)
        recent_error_rate = np.clip(
            packet_loss_pct + local_rng.normal(0, 0.45, rows_per_mission), 0, 50
        )

        queue_depth = np.clip(
            local_rng.poisson(3 + station_load / 18, rows_per_mission) + 12 * congestion_fault,
            0, 80,
        )
        backlog_mb = np.clip(
            queue_depth * packet_size / 1_024 + station_load / 100 * 2.2
            + local_rng.normal(0, 0.15, rows_per_mission), 0, 30,
        )
        onboard_buffer = np.clip(
            18 + 0.48 * queue_depth + 0.22 * (100 - station_load)
            + 22 * (~contact_available) + local_rng.normal(0, 5, rows_per_mission),
            1, 100,
        )

        effective_rate = bandwidth * np.clip(1.0 - 0.025 * packet_loss_pct - 0.025 * pointing_error, 0.12, 1.0)
        serialization_ms = packet_size * 8.0 / np.maximum(effective_rate, 0.1)
        queue_wait_ms = queue_depth * serialization_ms * 0.75
        actual_retries = local_rng.binomial(3, packet_error_probability)
        retry_delay_ms = actual_retries * serialization_ms * local_rng.uniform(1.15, 1.8, rows_per_mission)
        processing_ms = (
            12 + 0.48 * station_load + 1.45 * queue_depth
            + local_rng.gamma(2.0, 2.5, rows_per_mission)
        )
        # When no path is available, data is buffered until the next scheduled
        # contact. This can dominate total delivery latency.
        contact_wait_ms = np.where(
            contact_available,
            0.0,
            time_to_next_contact * 1_000.0 * local_rng.uniform(0.85, 1.15, rows_per_mission),
        )
        jitter_ms = local_rng.gamma(1.5, 2.2, rows_per_mission)
        end_to_end_latency = (
            propagation_ms + serialization_ms + queue_wait_ms + retry_delay_ms
            + processing_ms + contact_wait_ms + jitter_ms
        )
        late = (end_to_end_latency > LATE_SLA_MS).astype(int)

        acceleration_g = np.clip(
            1.2 + 0.012 * np.minimum(t, 150) + local_rng.normal(0, 0.22, rows_per_mission),
            0.2, 5.5,
        )
        temperature = -8 + 0.018 * altitude + local_rng.normal(0, 2.8, rows_per_mission)

        frame = pd.DataFrame({
            "mission_id": mission_id,
            "mission_elapsed_s": t,
            "mission_phase": phase,
            "ground_station_id": station,
            "relay_mode": relay_mode,
            "altitude_km": altitude,
            "velocity_mps": velocity,
            "acceleration_g": acceleration_g,
            "slant_range_km": slant_range,
            "propagation_delay_ms_est": propagation_ms,
            "elevation_angle_deg": elevation,
            "contact_available": contact_available.astype(int),
            "relay_available": relay_available.astype(int),
            "time_to_next_contact_s": time_to_next_contact,
            "ground_station_load_pct": station_load,
            "network_backlog_mb": backlog_mb,
            "channel_bandwidth_mbps": bandwidth,
            "tx_power_dbm": tx_power,
            "snr_db": snr,
            "link_margin_db": link_margin,
            "rssi_dbm": rssi,
            "ber_estimate": ber_estimate,
            "packet_loss_pct_est": packet_loss_pct,
            "packet_size_kb": packet_size,
            "queue_depth_packets": queue_depth,
            "onboard_buffer_pct": onboard_buffer,
            "recent_error_rate_pct": recent_error_rate,
            "antenna_pointing_error_deg": pointing_error,
            "weather_attenuation_db": weather_attenuation,
            "temperature_c": temperature,
            # Targets / evaluation labels — never included in MODEL_FEATURES.
            "end_to_end_latency_ms": end_to_end_latency,
            "late_delivery": late,
            "communication_fault": fault_mask.astype(int),
            "fault_type": fault_type,
            "actual_retransmissions": actual_retries,
        })
        records.append(frame)

    dataset = pd.concat(records, ignore_index=True)
    dataset["mission_id"] = pd.Categorical(
        dataset["mission_id"], categories=[f"MISSION_{i:02d}" for i in range(1, n_missions + 1)], ordered=True
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    print(f"Generated {len(dataset):,} telemetry records -> {output_path}")
    print(f"Late-delivery rate (> {LATE_SLA_MS:,} ms): {dataset['late_delivery'].mean():.1%}")
    print(f"Injected communication-fault rate: {dataset['communication_fault'].mean():.1%}")
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ORBITALINK synthetic telemetry data")
    parser.add_argument("--missions", type=int, default=N_MISSIONS)
    parser.add_argument("--rows-per-mission", type=int, default=ROWS_PER_MISSION)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    generate_dataset(args.missions, args.rows_per_mission, args.seed, args.output)
