# ORBITALINK — research notes and technical grounding

## Operational interpretation

A spacecraft's telemetry reaches mission operators through a communications and ground-data system. Depending on mission design, this can include a direct-to-Earth antenna contact, a relay satellite, a ground-station receiver, temporary storage, a ground network and mission-operations software. A spacecraft may not have an unobstructed line of sight to a particular ground antenna throughout its orbit; relays can extend coverage. When there is no active path, data may be buffered and delivered later.

The project separates several sources of delay:

- **Propagation:** path length divided by the speed of light. This is largely physical and is not something a statistical model can remove.
- **Transmission/serialization:** time to transmit a packet at the available data rate.
- **Retransmission and error recovery:** extra work caused by corrupted or missing frames/packets.
- **Queueing:** time spent waiting behind other data at a receiver or network node.
- **Contact/buffer waiting:** time until a viable ground or relay contact is available.
- **Processing:** decoding, validation, routing and ingestion into ground systems.

For that reason, the target is end-to-end delivery latency, rather than propagation delay alone.

## Standards and public technical references

1. **NASA — Tracking and Data Relay Satellites (TDRS), July 19, 2025.** NASA describes TDRS as providing near-continuous communications between Earth and spacecraft in low Earth orbit, including the ISS and Hubble.  
   https://www.nasa.gov/missions/tdrs/tracking-and-data-relay-satellite-tdrs-generations-of-spacecraft/

2. **NASA — Near Space Network.** NASA describes a system comprising Earth-based ground stations and space relays, coordinating direct-to-Earth and relay communications.  
   https://www.nasa.gov/near-space-network/

3. **NASA Small Spacecraft Systems Virtual Institute — Ground Data Systems and Mission Operations.** Discusses ground-station terminals, mission operations centres, ground networks, temporary storage, direct-to-Earth contact constraints and relay services.  
   https://www.nasa.gov/smallsat-institute/sst-soa/ground-data-systems-and-mission-operations/

4. **CCSDS 131.0-B-5 — TM Synchronization and Channel Coding, September 2023.** The standard describes space-link synchronization and channel-coding functions, including error-control coding, frame delimiting/synchronization and bit transition handling.  
   https://ccsds.org/Pubs/131x0b5.pdf

5. **CCSDS 232.0-B-4 — TC Space Data Link Protocol, October 2021.** The standard defines transfer-frame protocol services and includes frame error control procedures.  
   https://ccsds.org/Pubs/232x0b4e1c1.pdf

6. **Hundman et al. — “Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding,” KDD 2018.** This work uses expert-labelled telemetry from NASA's SMAP and Mars Science Laboratory missions to study spacecraft anomaly detection. It motivates a separate telemetry-anomaly branch, not the packet-latency target itself.  
   https://www.kdd.org/kdd2018/accepted-papers/view/detecting-spacecraft-anomalies-using-lstms-and-nonparametric-dynamic-thresh

7. **NASA SMAP/MSL telemetry dataset mirror (Telemanom).** Public dataset description notes 82 telemetry channels and labeled anomaly intervals. The variables are time-series telemetry values; they are not end-to-end packet-arrival logs.  
   https://huggingface.co/datasets/lxr11111/telemanom

## Dataset strategy

There is no claim here that a ready-made public NASA dataset contains the exact combined fields needed for source timestamp, ground-receive timestamp, packet sequence, channel quality, station queue, and contact-plan state. The included synthetic dataset provides those fields in a controlled environment, with explicit labels and reproducible fault injection. A real-world follow-up should seek mission-approved, de-identified communications logs and use real packet timestamps to replace the synthetic latency labels.

## Engineering caveat

A delay prediction is not itself a link-control action. A flight-qualified implementation would need a formal hazard analysis, verified timing and clock synchronization, independent link-budget analysis, protocol-level testing, fault tolerance, cybersecurity assurance, human factors review, and certification appropriate to its mission. ORBITALINK is strictly a portfolio/research prototype.
