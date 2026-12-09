# Bounce in another room, 2026-12-09 afternoon

The robot was moved (phone hotspot, Pi at 172.20.10.2). Same code as `2026-12-09-bounce-down-level` plus the
two changes below. One start, 9 drops by hand.

Bounces per drop: **13 11 1 7 11 10 8 3 10** (median 10; 10 or more in 5 of 9).

## Sense: a door taken for the ball

`door_frame.png` (left: the frame, right: pixels of the ball's colour in green). A brown door beyond the ring
has ~100 px of the ball's colour at (260, 26). The colour detector took the biggest blob of the whole frame, so
whenever the hand covered the real ball the door was "the ball", read as held 25 cm up: the plate tilted 15 deg
after it, and attempts started by themselves. On 8.7 s recorded before the fix: 56 of 260 reports were the door.

Fix (`camera.py` `_color_circle`): only a blob whose centre is inside the ring's inner edge (as tracked on that
frame, else the configured plate circle) can be the ball. A ball over the plate is further from the lens than
the ring, so it always shows inside it. Replayed on that recording: 0 reports on the door, the other 204 reports
unchanged; on two recordings from the first room 0 and 2 of 634 frames differ. On the rig after it: 0 of 2,826
reports near the door.

Balance and circle use the shape detector, which already drops circles that are not wholly on the configured
plate circle; on the same recording it never reported the door. (Moving that rule onto the tracked ring too
changed its reports both ways on the recordings, with nothing to verify it against: left as it was.)

## Push: DOWN before the contact

`push_down_s` -0.03 (was +0.04). By flight time before the contact:

| flight s | contacts | UP held ms | plate when UP is sent mm | plate speed at the contact mm/s (needed) | next flight / this |
|---|---|---|---|---|---|
| 0.16-0.22 | 9 | 96 | +4.1 | 12 (84) | 0.82 |
| 0.22-0.28 | 8 | 92 | +1.3 | 64 (114) | 0.93 |
| 0.28-0.40 | 4 | 90 | +1.2 | 75 (137) | 0.95 |

With +0.04 (the run before, other room): 0.91 / 0.85 / 0.88 and 25 / 56 / 45 mm/s. Few contacts each, and the
level was learned anew, so the two are not a clean comparison. Under 0.22 s the plate is not back down before
the next UP with either setting.
