# Bounce run, 2026-12-08 19:07-19:09 (commit d7a7bd9)

First drops after the leg was re-fitted and the stickers were taken off the plate. Logs: `bounce.csv`,
`drive.csv`, `trace.csv`, `legs_io.csv` (gzip), `run.log`. Per-drop table: `drops.md`.

## Setup
- Drive layer "map", lines only (no stickers in the picture, so no sticker feedback).
- Lines from the raw sweep at 18:54 (servo deg, corner mm; `calibration-2026-12-08-raw-sweep.jpg`):
  s1 -0.555 mm/deg, 0 mm at 28.6 deg; s2 -0.804 at 43.5; s3 -0.830 at 36.2. Up/down gap 2.1 / 3.4 / 4.3 mm.
  Sticker 25 mm side at 8.26 cm: 35.6 / 35.4 / 36.3 px. Range -14 .. +7.5 mm.
  Sweep through these lines (stickers still on): corners 0.7 mm apart median, 2.3 mm p95.
- Push drive: wait 6.9 cm, stroke 21 mm, UP sent 0.22 s ahead; tilt_k 0.8, limit 10 deg, tilt gain 1 per leg.
- PWM 50 Hz.

## What happened
- Level from the resting ball worked once: tilt held 0.69 deg; lines' angle at 0 mm
  28.6 / 43.5 / 36.2 -> 32.9 / 40.8 / 36.0 deg (in memory only, not written to leg_map.json).
- Resting ball at 8.26 cm: position std 11-12 px over all resting rows (includes placing the ball and
  the version that threw it), tilt asked up to 7 deg (p95). Not as steady as balance mode was before the re-fit.
- 10 drops, contacts per drop 5 3 8 6 7 1 1 7 4 0. Best 8.
- Every drop decays: flight 0.45 -> 0.36 -> 0.27 -> 0.20 -> 0.14 s, next/this flight 0.82 median.
  That is a passive bounce (e 0.84 in the config): the push adds nothing. UP was sent 210 ms (median)
  before contact as planned, so the timing of the command is not the first suspect; what the plate did at
  contact is not measured yet (compare drive.csv / the ring height with the contact times).
- Tilt asked reached the 10 deg limit in 16 of 46 contacts, mostly late in a drop when the flights are short.
  The real size and direction of a tilt through the lines has not been measured since the re-fit.

## Earlier the same evening (not in these logs)
- Balancing at the 6.9 cm waiting height: 99 % of tilt commands were cut at the range floor (-14 mm). Fixed:
  resting ball balanced at 8.26 cm; a corner at the limit now moves the whole plate and keeps the tilt.
- Balancing through the kinematics path (old offsets + vision level): s2 over-corrected and threw the ball.
  Reverted.

## Open
1. Why the push adds no energy: plate height and speed at the contact times.
2. Tilt through the lines: size and direction in four directions, then tilt gain.
3. Resting-ball balance quality on the lines.
4. Stickers: off the plate now; the new tracker (side along the sticker's own direction) needs them back
   in view at every height if sticker feedback is wanted.
