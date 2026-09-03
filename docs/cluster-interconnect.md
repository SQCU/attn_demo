# Workstation cluster interconnect record

Status: historical physical-topology and outage record only. It does not make
a workstation checkout a source, artifact, or dataset authority and does not
authorize writing or retaining dirty code there. Current accelerator execution
and independent artifact receipt are governed by
`docs/remote-experiment-evidence-durability.md`; dataset replicas are governed
by `docs/dataset-service-and-replica-authority.md`.

Recorded 2026-08-13 after the ws-2 outage post-mortem. This document is
the durable record of the physical cluster networking; the operational
layer (ssh configs, host files) has lost this knowledge once already.

## Links

| link | ws-1 | ws-2 | hardware | purpose |
| --- | --- | --- | --- | --- |
| 10G point-to-point | `enp12s0` 10.77.12.1/30 | `enp12s0` 10.77.12.2/30 | Aquantia AQC113 (`atlantic`) | DiLoCo interconnect; the `*_diloco_ws12.json` rendezvous address `10.77.12.1` refers to this wire |
| wired LAN (2.5G) | `enp11s0` — carrier up, profile `netplan-enp11s0` INACTIVE, no address | `enp10s0` 192.168.1.190/24 (`ws2-wired`, default metric 100) | Intel I226-V (`igc`) | router LAN / internet |
| wifi | `wlp10s0` 192.168.1.149/24 (carries ws-1 default) | `wlp10s0` 192.168.1.186/24 (fallback metric 700) | Qualcomm WCN785x WiFi 7 (`ath12k`) | should be fallback only |
| tailnet | ws-1 100.117.0.26 | ws-2 100.93.58.89 | tailscale | remote access; depends on whichever underlay is default |

The 10.77.12.0/30 wire is independent of the router, the wifi, and the
internet. It is the highest-availability path between the workstations
and the correct recovery path when either box drops off the tailnet:
jump through the healthy box (`ssh ws-1 ssh 10.77.12.2`, or the
`ws-2-wire`/`ws-1-wire` aliases).

## 2026-08-12 outage post-mortem (ws-2, 16 hours dark)

1. 2026-08-10 21:16 — ws-2 `igc` (I226-V wired LAN) faulted:
   `igc_rd32` hung register reads in `igc_watchdog_task`. Zombie state:
   carrier advertised, MMIO dead. Unnoticed because wifi held the
   default route. A second trace fired 2026-08-13 10:02 — the fault is
   recurrent, not a one-off.
2. 2026-08-12 19:18 — ws-2 `ath12k` WiFi-7 firmware wedged (WMI command
   timeouts, then `SCAN-FAILED ret=-11` every ~2 minutes until reboot).
3. 2026-08-12 19:21 — NetworkManager failed over to `ws2-wired`
   correctly at L3, but the target NIC was the two-day-old zombie:
   every external dial returned no-route/timeout for 16 hours.
4. The 10G wire stayed healthy throughout; it was not used because no
   operational record named it.
5. 2026-08-13 11:12 — power cycle reset both NICs; all symptoms
   cleared. Both underlying defects (recurrent `igc` fault, `ath12k`
   wedge class) remain latent.

## Known defects and mitigations

- `igc`/I226-V: recurrent `igc_rd32` hang while carrier stays up.
  Mitigation candidates: kernel update, `igc` module reload watchdog,
  disabling EEE/power management on the port. A failover target must be
  *verified* (gateway ARP or ping), not just link-detected.
- `ath12k`/WCN785x: firmware WMI hang with no driver self-recovery.
  Both boxes carry this card; ws-1's LAN currently rides it because the
  wired profile is inactive (see below). Mitigation: module reload
  watchdog on the wedge signature; prefer wired default.
- ws-1 `netplan-enp11s0` is present but inactive (netplan migration
  orphan) despite cable and carrier: activating it moves ws-1's
  LAN/internet off the wifi timebomb.
- GPU note from the same journal: ws-2 GPU0 threw Xid 13/43
  (illegal-instruction warp exception) on 2026-08-11 from an
  `iji-python-sour…` process — unrelated to the outage; recorded for
  completeness.
