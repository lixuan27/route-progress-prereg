# Route Progress Below the Floor: preregistration v1.0

Preregistration of a study that asks whether a programmatic route-progress readout of near-zero
pretraining checkpoints (Delphi ladder, GSM8K) forecasts what a fixed outcome-reward RL recipe
extracts from them, and whether floor tiers alone forecast larger tiers before and after RL.

- The preregistration: `prereg/PREREG_v1.0.filled.md`.
- `prereg/FREEZE_SHA256SUMS` lists the sha256 of every frozen file (46 files).
  sha256 of that listing: `dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4`.
- The freeze time is the server timestamp of the GitHub release `prereg-v1.0` of this repository,
  whose description carries the same sha256.

## Verify

```
shasum -a 256 prereg/FREEZE_SHA256SUMS            # must equal the value above and in the release
shasum -a 256 -c --ignore-missing prereg/FREEZE_SHA256SUMS
```

## Files listed in FREEZE_SHA256SUMS but posted later

- `s0/audit_v2/audit_v2_key.json`: certificate output for the blind audit items; posted after the labels are scored (PREREG 4.2)

GSM-Symbolic (CC BY-NC-ND 4.0) derived files are not included; only their hashes
(`s0/symbolic/SHA256SUMS`) and the script that regenerates them (`src/rp_symbolic.py`) are.
The RL recipe files are committed through their hash listing `s0/rl_recipe/SHA256SUMS`.
