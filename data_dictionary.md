# ORBITALINK dataset dictionary

**Dataset:** `data/telemetry_dataset.csv`  
**Origin:** generated locally by `generate_data.py`; entirely synthetic and physics-informed.  
**Grain:** one row represents one telemetry packet batch / observation point.  
**Sampling:** nominally every 2 seconds within a simulated mission.  
**Mission grouping:** separate `MISSION_XX` values; complete missions are assigned to one split.

## Input features

| Column | Type / unit | Meaning |
|---|---|---|
| `mission_id` | category | Simulated flight / mission identifier; used for splitting, not as a model feature. |
| `mission_elapsed_s` | seconds | Time since simulated mission start. |
| `mission_phase` | category | Ascent, max-Q, stage separation, orbital insertion or coast. |
| `ground_station_id` | category | Simulated receiving station identifier. |
| `relay_mode` | category | Relay/direct-capable mode or store-and-forward state. |
| `altitude_km` | km | Simulated vehicle altitude. |
| `velocity_mps` | m/s | Simulated vehicle speed. |
| `acceleration_g` | g | Simulated acceleration. |
| `slant_range_km` | km | Approximate spacecraft-to-ground path distance before relay extension. |
| `propagation_delay_ms_est` | ms | Estimated signal propagation component based on path distance and speed of light. |
| `elevation_angle_deg` | degrees | Simplified ground-station elevation geometry. |
| `contact_available` | 0/1 | Whether direct or relay communication is available. |
| `relay_available` | 0/1 | Whether a relay path is available. |
| `time_to_next_contact_s` | seconds | Schedule-derived estimate of time until the next contact when currently out of contact. |
| `ground_station_load_pct` | % | Simulated ground-station processing/network load. |
| `network_backlog_mb` | MB | Estimated queued data awaiting processing/forwarding. |
| `channel_bandwidth_mbps` | Mb/s | Simulated available channel bandwidth. |
| `tx_power_dbm` | dBm | Simulated transmitter power indicator. |
| `snr_db` | dB | Signal-to-noise ratio estimate. |
| `link_margin_db` | dB | Simplified link margin relative to a configured threshold. |
| `rssi_dbm` | dBm | Received signal-strength indicator. |
| `ber_estimate` | ratio | Approximate bit-error-rate estimate. |
| `packet_loss_pct_est` | % | Estimated packet-loss percentage inferred from link conditions. |
| `packet_size_kb` | KB | Telemetry packet-batch size. |
| `queue_depth_packets` | packets | Current estimated ground-side queue depth. |
| `onboard_buffer_pct` | % | Estimated occupancy of onboard telemetry buffer. |
| `recent_error_rate_pct` | % | Noisy recent packet-error-rate indicator. |
| `antenna_pointing_error_deg` | degrees | Simplified antenna pointing error. |
| `weather_attenuation_db` | dB | Simulated atmospheric attenuation proxy at the receiving path. |
| `temperature_c` | °C | Simulated vehicle/system temperature indicator. |

## Targets and evaluation-only fields

| Column | Meaning | Use |
|---|---|---|
| `end_to_end_latency_ms` | Simulated time from telemetry generation to usable ground delivery. | Regression target. |
| `late_delivery` | 1 when end-to-end latency exceeds the configurable 60,000 ms (60-second) demonstration SLA. | Classification target. |
| `communication_fault` | Ground-truth marker for deliberately injected communication disturbances. | Held out for anomaly-detector evaluation only. |
| `fault_type` | Injected fault category (RF interference, antenna mispointing, station congestion, relay outage). | Explanation/evaluation only; excluded from features. |
| `actual_retransmissions` | Simulated retransmission count. | Diagnostic/evaluation field only; excluded from features. |

## Important leakage controls

- The model never receives `end_to_end_latency_ms`, `late_delivery`, `communication_fault`, `fault_type`, or `actual_retransmissions` as input features.
- Train, validation and test splits contain different complete missions, not randomly mixed rows from the same mission.
- Isolation Forest is fitted on normal training observations. Fault labels are used only to evaluate its detections.
- `time_to_next_contact_s` is treated as a known schedule input. A real system must only provide it if the operational contact plan is genuinely available at prediction time.
