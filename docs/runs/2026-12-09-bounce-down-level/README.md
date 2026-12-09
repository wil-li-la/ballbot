# Bounce with the level learned at the drop height, 2026-12-09 evening

Commit 061b1d6, 6.3 V, drive `push` (`push_lead_s` 0.11, `push_down_s` 0.04), `tilt_k` 0.8. One start: level at
8.26 cm, down with the ball, level at 6.9 cm (`down_u` = -0.0391, +0.0098, 2.3 deg), then 9 drops by hand.

Bounces per drop: **8 6 10 6 9 11 9 4 10** (median 9; 10 or more in 3 of 9). The run before, with the fixed
tilt `fly_bias_u`: 17 drops, median 4, best 7.

First 7 drops (51 contacts), against that run:

| | fixed tilt (before) | level learned at the drop height |
|---|---|---|
| ball's sideways speed after the first contact (no steering yet) | +48, -48 mm/s; 14 of 15 to -y | -4, +28 mm/s; no side |
| tilt the ball gets with no steering (fit over the contacts) | +0.9, -1.4 deg | -0.4, +0.35 deg |
| landings on the -y side | 43 of 48 | 32 of 51 |
| flight time / the flight before | 0.85 | 0.88 |

Not solved: the bounce still loses height. Plate speed at the contact (ring): 25-60 mm/s against 85-130 needed.
Sending DOWN after the contact instead of 20 ms before it (UP held ~140 ms, was ~94 ms) shows no clear gain here;
in flights under 0.22 s the plate is still ~5 mm up when the next UP goes out. The plate gives 0.34-0.40 of the
steering tilt asked (0.53-0.75 in the run before; few contacts each).

Left as it was: the contact-time prediction. Replayed on the recorded runs, the prediction in hand when UP is
sent is off by -0..+13 ms (quartiles), 79 % within 20 ms, against contact times taken from the two flights' own
parabolas; an estimate anchored on the last contact was no better (57 % against 56 % within 10 ms).

The level from a resting ball repeats to about +-0.8 deg: the balance PID's mean command at 6.9 cm moved from
(-0.027, +0.004) to (-0.046, -0.002) over 10 s with the ball lying still.
