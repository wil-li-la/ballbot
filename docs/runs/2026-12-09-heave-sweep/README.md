# Heave sweep, 2026-12-09 (empty plate, 6.3 V, drive layer lines, no levelling)

Question: is there a square-wave period at which the plate's upward speed sustains a bounce of that period?
A contact at plate speed u sustains pushes `2 (1 + e) u / (g (1 - e))` apart (any number of passive bounces
in between), so the plate must reach u within a round trip no longer than that.

`sweep.py` ran `demo.sh heave` square waves, 6 s each (first 1.5 s dropped). Plate height from the ring radius
(`RING_Z0_MM` 88.6, not ruler-checked); speed from the cycle-averaged waveform (folded on the command period,
local line over +-24 ms). Video of the dashboard: `~/Movies/ballbot/heave_sweep_20261209.mp4` (not in git).

| command | period s | real travel mm | peak up mm/s | UP command -> peak ms | sustains (e 0.84) s | short by ms |
|---|---|---|---|---|---|---|
| 6.9-9.0 cm | 0.421 | 10.9 | 104 | 112 | 0.243 | 178 |
| 6.9-9.0 cm | 0.361 | 9.2 | 117 | 104 | 0.275 | 86 |
| 6.9-9.0 cm | 0.299 | 8.2 | 116 | 104 | 0.271 | 28 |
| 6.9-9.0 cm | 0.238 | 5.4 | 95 | 100 | 0.224 | 15 |
| 7.4-8.6 cm | 0.360 | 6.3 | 56 | 104 | 0.132 | 228 |
| 7.4-8.6 cm | 0.300 | 5.5 | 80 | 104 | 0.187 | 113 |
| 7.4-8.6 cm | 0.240 | 4.0 | 75 | 104 | 0.177 | 63 |
| 7.4-8.6 cm | 0.201 | 4.0 | 67 | 96 | 0.156 | 45 |
| 7.8-8.6 cm | 0.239 | 2.8 | 46 | 76 | 0.107 | 131 |
| 7.8-8.6 cm | 0.196 | 2.4 | 45 | 76 | 0.106 | 90 |

No period sustains itself at e 0.84; the nearest are the full-stroke command at 0.30 s (116 mm/s, 9 % short)
and 0.24 s (95 mm/s, 6 % short). At e 0.88 both would sustain (0.370 / 0.305 s). The peak is held within
10 % for only 8-24 ms, and it comes ~104 ms after the UP command at every period.
