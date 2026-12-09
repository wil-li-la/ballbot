# Task 3 plan: bounce a ping-pong ball 10 times in a row (while balancing)

> The current plan and spec are in [`bounce-spec.md`](bounce-spec.md) (2026-12-08 evening). This file is the
> log of what was measured and tried.

## State at the end of the 2026-12-09 session (read this first)

Reached: 10 or more bounces in 3 of 9 drops (8 6 10 6 9 11 9 4 10), `docs/runs/2026-12-09-bounce-down-level`.
Running on the Pi: `scripts/demo.sh bounce`, branch `bounce-plan` at 061b1d6 (copied by scp), 6.3 V.

Start-up now: put the ball on the plate -> level at 8.26 cm -> the plate goes down with the ball -> level at the
drop height (6.9 cm) -> "READY TO RELEASE" -> pick the ball up and drop it. The plate stays down.

What changed today, and what each did:

| Change | Result |
|---|---|
| Level learned from the ball at the drop height at every start (was a fixed tilt) | Bounces per drop: median 4 -> 9. The ball no longer leaves to one side from the first contact |
| UP sent 0.11 s before the contact (was 0.16): the plate's speed peaks ~104 ms after UP at every period (`docs/runs/2026-12-09-heave-sweep`) | The peak falls on the contact (median 0 ms). Flight time / the one before: 0.83 -> 0.85-0.88 |
| DOWN sent 40 ms after the contact (was 20 ms before) | No clear gain; the plate was still 3-5 mm up at the next UP. Back to before the contact (-30 ms) in the afternoon: flight time / the one before 0.93-0.95 at flights over 0.22 s (`docs/runs/2026-12-09-bounce-new-room`) |
| Colour detector: only a blob inside the ring can be the ball (another room: a brown door was taken for the ball) | 0 false reports of 2,826; 10 or more bounces in 5 of 9 drops (13 11 1 7 11 10 8 3 10) |
| Sticker feedback off; the leg-line fit from heights removed | They tilted the plate (phantom stickers) and drove the legs to 66-74 deg |

Open, in order:
1. The bounce still loses height (each flight 0.88 of the one before): the plate reaches 25-60 mm/s at the
   contact, 85-130 are needed. Empty plate, full stroke: 95-117 mm/s at best, so no period sustains itself at
   e 0.84. More voltage, or a contact surface with e ~0.88, would close it; software has ~10-30 % left
   (the plate is not back down before the next UP in flights under 0.22 s).
2. Steering: the tilt asked is 0.4 of what one flight needs, and the plate gives 0.34-0.75 of what is asked.
   Borrowed from the Octo-Bouncer but not done: one tilt per bounce, computed when UP is sent.
3. The level from a resting ball repeats to about +-0.8 deg.
4. Balance and circle have not been re-run since 2026-12-08.

## State at the end of the 2026-12-08 session

Scope of the session: sense and plan only; act (the plate's real response) is to be measured next.
Not achieved: 10 bounces (real attempts today: 4-5, with the old `ramp` drive). Running on the Pi:
`scripts/demo.sh bounce`, branch `bounce-plan`, drive `push`. Dashboard: `http://<pi>:8001/`.

| Part | State | Evidence |
|---|---|---|
| Sense | Bounce finds the ball by colour (user allowed colour for bounce only). 53-56 frames/s, exposure -> servo command 50/57 ms median/p90 (was 22-27 frames/s, 98/111 ms) | `[LAT]` lines on the rig; replay of 9 recorded attempts with `tools/sensebench.py` |
| Plan | Drive `push`: every frame predicts the next two contacts; one latched UP `push_lead_s` (0.17 s) ahead and one DOWN per contact, from the second contact on | Offline replay of three real attempts: 11 of 11 contacts pushed, UP 143-194 ms ahead, prediction error median 20 ms (ramp: 44). NOT yet tried with a ball |
| Act | Not touched. Measured in passing: from rest the plate first moves 115-135 ms after an UP command and reached 45-67 mm/s over 5-10 mm; a 0.25-0.29 s bounce needs 100-118 mm/s | ring radius against the command, three attempts |

Open, in order:
1. Act: measure the plate's response (step and sine, empty plate, `tools/heave.py`); the sine table
   in `bounce.py` predates the 180-degree servo fix. It decides which flight time the plate can sustain
   (needed speed = g T (1 - e) / (2 (1 + e))) and the real `push_lead_s` / `push_dead_s`.
2. Plan: first real attempts with `push`; read the push table on the dashboard (UP lead, when the
   plate really moved, its speed at the contact, verdict per contact).
3. Sense leftovers: 29 % of frames skipped while in FLIGHT (4 % while waiting), cause not found;
   height scale `D_mm` ~10 % low since the colour radius (free-fall fits read g = 8100-9100);
   17 ms exposure; the frame cuts the plate's top and bottom.
4. Balance and circle have not been re-run since the servo-range fix, the levelling changes and the
   camera-paced loop.

### Act test, first run (2026-12-08 afternoon, bench supply, empty plate)

`scripts/demo.sh heave` = the runtime with no ball control; `config/heave.json` (hot reload) moves the
level plate (hold / triangle / sine / square) and the dashboard shows commanded against real height
(ring radius, perspective scale `RING_Z0_MM`; not yet checked with a ruler).

- Slow sweep 6.5 -> 10.0 -> 6.5 cm (35 mm commanded, 24 s a round trip, no levelling tilt): the plate
  really covered about -8.8 .. +13.9 mm around 8.26 cm, i.e. ~23 mm.
- The same command gives two heights ~10 mm apart: rising, the plate is 3-5 mm under the command;
  descending, 6-7 mm over it; at each turn it stands still until the command has come back that far.
- Steps 7.4 <-> 9.2 cm (18 mm commanded) held 4 s: the plate goes +6.4 <-> -2.4 mm, 8.8 mm, the same
  to 0.1 mm every time and with no creep while held.
- All three legs do it alike (ring centre within ~3 px), so it is not one bad leg. Cause not known:
  to be told apart at the rig (servo not turning = supply / servo dead zone; servo turning and the plate
  not following = linkage).

### Act fix in software (2026-12-08, later the same afternoon; supply ruled out by the user: 10 A, never in CC)

- The lost motion is real (raw frames compared, not a tracker effect) and is not one gap: after a reversal
  the plate picks the motion up gradually over 4-20 deg of servo travel, so a small reversal loses less
  than a large one. Fitted as a sum of plays (`calibration.json` `lost_motion`, rms 1.0 mm) and inverted
  per leg in `controller._invert` (`lash_mode = "model"`; heave mode only so far, balance / circle /
  bounce still use the fixed take-up they were tuned with).
- Same wanted angles, all legs together, with / without the inverse: rising and falling branch apart by
  <= 1.5 mm / 4-9 mm; travel 35.6 / 28.8 mm (40-97 deg), 7.1 / 2.1 mm (58-66 deg). Steps 7.4 <-> 9.2 cm:
  19.6 / 13.8 mm real, first motion 60-70 ms after the command, ~100-130 mm/s over 70 ms.
- Servo clamps opened to 0-100 deg (the 6.67-66.67 was the upstream default, never measured here).
  `heave.json` `unit: "deg"` drives the legs past the heights the kinematics solve (40-97 deg done).
- Ring tracker: uses rays that partly leave the frame and restarts after losing the ring (it lost the ring
  for good below about -12 mm).
- `heave.json` `balance: true`: the same heave with a ball balanced; the tilt held at each height is the
  per-height level correction. NOT yet run with a ball. All mm here are ring-scale, not ruler-checked.

### Heave with a ball balanced (2026-12-08, after the act fix)

- First try (no levelling, triangle 7.2-9.4 cm): the ball's rest point wandered 34 mm and it fell near
  9.4 cm: the legs do not rise alike, the tilt that keeps the ball centred changes with height.
- Fix: `heave.json` `balance` + `level` learn the level map per height from the balanced ball
  (`main.level_learn`, saved to `config/level_map.json`), and the lost-motion model starts from a known
  state (`controller.wipe_lash`: all legs 24 deg down, then up).
- Result, staircase 8.26 -> 9.45 -> 7.05 cm in 0.15 cm steps, 6 s each: ball kept on the plate from 9.45
  down to 7.2 cm; lost at 7.05 cm, where the tilt needed (~8.5 deg) is more than the kinematics allow
  there (7.3 deg). Total tilt needed: 2.3 deg at 9.45 cm, 7.5 / 4.9 deg at 8.26 cm (first / second
  visit), 8.5 deg at 7.2 cm.
- Open: the tilt needed at one height differs by ~2.6 deg with the direction it was reached from, so the
  legs' lost motion differs per leg (the model is one fit for all three); the tilt grows towards the
  bottom, which eats the tilt range there. Next: per-leg plays, then the same test rising fast.
- The earlier heave runs with a ball and `level: false` let the old level-from-ball learner write a wrong
  `level_ref.json` (restored by hand to the 13:36 value); heave no longer runs that learner.

### Lost-motion model per leg (2026-12-08)

- `heave.json` `leg: 1|2|3` (unit deg) sweeps one leg alone; its effective angle is read from the ring
  centre's shift along that leg's axis. Raw loop width at 62 deg: 10.7 / 5.9 / 0.6 deg (s1 / s2 / s3), so the
  legs are far from alike. Each leg now has its own `lost_motion` in `calibration.json` (the common fit
  stays as the fallback).
- With the per-leg inverse: one leg alone, rising vs falling branch mostly within 1-2 px (raw 8.9 / 6.4 /
  0.5 px), single jumps of 3-5 px left on s1 (stick-slip); all legs together <= 1.7 mm.
- Ball staircase again: kept from 9.45 down to 7.35 cm, lost at 7.2 cm (needs ~9 deg). Tilt needed at
  8.26 cm: 6.9 deg@134 at the start, 5.2@106 coming from above, 6.5@136 coming from below: the same from
  the same side (0.5 deg), ~3 deg apart between sides. So the direction dependence is NOT gone; the
  level learner's lag (0.4 /s, 6 s a step) is mixed into that number.
- The tilt needed grows from ~3 deg at 9.3 cm to ~9 deg at 7.35 cm, always towards the s1 side: a static
  per-leg error (s1's real angle against the command), which should be a per-leg offset over height and
  not a tilt, since as a tilt it uses up the tilt range at the bottom.

## State at the earlier pause (2026-12-08 ~01:15, before the sense and plan rework)

Not achieved: 10 bounces. Best real attempts: 3-5 bounces. Balance and circle have NOT been re-run
since the servo-range fix and the levelling changes of this session; re-verify them before anything else.
Running on the Pi: `scripts/demo.sh bounce`, branch `bounce-plan`, drive `ramp` (square wave 7.4-9.3 cm
locked to predicted impacts, commanded `ramp_lag_s` = 0.1 s early, `ramp_period_s` 0.25). The last
change (flight-time prediction leaning on the wave's period) has not been tried with a ball.
The corrections further down are dated; where an older paragraph disagrees with a later one, the
later one holds (e.g. "the plate does not follow below 8.2 cm" was lost motion on reversal).

### Sense: what is measured, and how far to trust it

| Quantity | How | Trust |
|---|---|---|
| Ball x, y | shape detector, perspective-corrected with z | good while tracked (2.0 mm rms off a straight line in flight) |
| Ball height z | image radius, `D_mm` 93 | scale checked once from a flight time; +-5 mm noise near the plate, more when high |
| Frame rate in flight | - | only ~27 frames/s (36-40 ms): 5-7 frames per flight; the flight gates widen the search and the detector slows down |
| Latency exposure -> servo command | `[LAT]` line | 90-100 ms, measured |
| Release | 3 frames falling by 30 mm | new, was one bounce late before; frames of the hand still pollute the fall |
| Impact time | minimum of z, seen ~0.14 s after it happened | late by construction; real impacts were also rejected ("no-lift") or missed when the ball was lost |
| Landing speed at the first impact | fit of the fall | NOT usable (2.3 m/s read for 1.8); now bounded by the hold height |
| Plate height (real) | ring radius, 0.91 px/mm | good when the ring is seen; lost in 9 of 10 flights (ball and hand cover it), and not seen at all at 7.0 cm |
| Plate level | ring centre against the calibration's centre | repeatable to +-4 px (+-1.4 deg) at best; whether "ring centred" is truly level is unverified |
| Servo angles | none: MG995 has no feedback | only the commanded values are known |

**Update 2026-12-08 (sense rework, supersedes the rows above on detection, frame rate and latency).**
Replay of 9 recorded attempts (`tools/sensebench.py`) showed the shape detector's circle finder never
missed a free ball; the losses came from gates switched by the bounce state (free ball seen 93 % in
FLIGHT, 62 % in END, 41 % in WAIT) and the rate from detection taking 32-47 ms per 17.9 ms frame.
Bounce now finds the ball by colour (allowed by the user for bounce only; `camera.py` "color": core/rim
HSV blob, circle on the hull outline, no gates, no state), the loop is paced by the camera, and the
viewer gets 15 fps. Measured on the rig: 56 frames/s (was 22-27), exposure -> servo 48/52 ms median/p90
(was 98-111), detection 4-5 ms. The panel under `/live` shows ball x, y, height and per-frame latency,
with seen %, dropouts and suspect detections (`sense.py`). Still open: 17 ms exposure (blur), radius at
150 px frame height (height noise), the frame cutting the plate top and bottom, camera pipeline ~38 ms.

### Plan: assumed sound for now, not proven on the rig

Wave locked to predicted impacts, flight time predicted half way between the last flight and the wave's
period, steering tilt from the predicted landing point (mirror law, cap 7 deg), level map + live
levelling. All of it works in simulation when the plate does what the model says; see Act.

### Act: what the plate really does

- Servos are 180-degree units (fixed 2026-12-07; they had been driven as 270, so everything moved 2/3).
- Lost motion: ~5 mm per leg on every reversal; the rest attitude is not repeatable (+-1.4 deg even when
  always arriving from below, far worse otherwise). Mechanical; cause not identified.
- Speed: ~120 mm/s on a full 26 mm step; 60-99 mm/s inside the wave. A 0.25 s bounce needs ~107 mm/s at
  the impact, so there is no margin. Down is later and slower than up, and some moves stall half way
  (suspect: three MG995 on a 6 V 2 A supply; not confirmed).
- Delay: first motion 55-70 ms after a step, 80-100 ms phase lag inside the wave.
- Travel: 6.6 to ~9.65 cm (servo s1 reaches its end clamp); above 9.3 cm the plate cannot be levelled.
- Lean with height: ~1.5 deg below 8.26 cm, 3-5 deg above (`config/level_map.json`).
- Upward travel is short because of how the horns are mounted (s1 sits ~29 deg from its end at rest).

### Open questions for the user (asked, not answered)

1. Power supply: ANSWERED 2026-12-08: yes, one 6 V 2 A supply for all three MG995 (stall ~1.5-2.5 A
   each, so it sags whenever all three push). Planned: 6 V >= 5 A (10 A better) + 1000-4700 uF across V+.
2. With power on, push the plate up / down a few mm by hand: does it spring back or stay?
3. Real link lengths of the new mechanism (the kinematics use the old 4.5 / 6.2 cm).
4. Is the plate visibly level while it waits (live levelling commands ~6 deg at 7.4 cm)?
5. May bounce mode use colour for the orange ball (standing rule: no colour)?

### Next steps, in order

1. Re-verify balance and circle (tasks 1 and 2) with a ball.
2. Act first: answers 1-3 above; if the supply is 2 A, a 5 A one is the cheapest large gain.
3. Sense: get the flight loop back above 40 frames/s; keep the ring tracked during flights (or
   a second small ROI on a ring arc the ball never covers), so plate speed at each impact is measured
   on every attempt; shorter exposure (8.3 ms).
4. Then tune: `ramp_lag_s`, `ramp_period_s` (a slower plate needs a shorter period: v / 427 s).

Tools made this session: `tools/heave.py` (sweep, kick = step response, sine), `tools/heave_fit.py`,
`tools/levelmap.py`, the telemetry panel under `/live` (yellow = commanded plate, cyan = real plate from
the ring, green = ball height, white = impact seen, magenta = predicted), frame dumps in
`~/ballbot-frames` on the Pi.

## What was measured on the new plate (2026-12-07)

Tools: `tools/heave.py sine` + `tools/heave_fit.py` (ring radius against the frame's sensor time, command
against the time it was sent), empty plate.

- **The plate follows the height command only above ~8.2 cm.** Static ring radius (px): 95.6, 95.3, 95.3
  at 7.36, 7.66, 7.96 cm, then 94.3, 92.6, 91.3, 90.0 at 8.26, 8.56, 8.86, 9.16 cm (-4.7 px per commanded
  cm, both ring edges agree). Below 8.2 cm it barely moves in one run and moves 4-6 px in another
  (ring 98.8 at 7.66 cm, 100.5 at 6.8 cm in earlier runs). Cause not found (needs eyes on the rig: is
  the plate or a linkage resting on something?). This is why kicks from `h_base` 6.8 had a stroke that
  varied from -5 to -17 px.
- **Sine response at 8.8 cm** (5 mm commanded; the same ratios at 2.5 mm, so it is linear):

  | f (Hz) | real / commanded amplitude | lag (deg) | lag as delay (ms) | peak plate speed (mm/s) |
  |---|---|---|---|---|
  | 3 | 0.75 | 99 | 92 | 70 |
  | 4 | 0.60 | 123 | 85 | 75 |
  | 5 | 0.51 | 140 | 78 | 79 |
  | 6 | 0.39 | 155 | 72 | 74 |
  | 7 | 0.33 | 171 | 68 | 73 |

  mm here = ring px / 4.7 px per commanded cm, measured while the servos were driven as 270-degree
  units (they are 180: real travel was 2/3 of the commanded one). Fixed 2026-12-07 evening; the table
  has not been re-measured since.
  So the plate gives ~15 mm/s of peak speed per mm of commanded amplitude at any of these frequencies,
  and the usable amplitude at 8.8 cm is 6 mm (8.2-9.4 cm): **~75-90 mm/s at most.**
- **e ~ 0.8** (not measured with a ruler): a ping-pong ball on a rigid block gives ~0.9 (ITTF: 30 cm ->
  24-26 cm); the ~100 g plate on its linkage recoils; one logged drop rebounded 49 mm from 74 mm (0.81).
- **Energy budget.** The plate must add u = (g / 2f) (1 - e) / (1 + e) per bounce: 136, 109, 91, 78,
  68 mm/s at 4, 5, 6, 7, 8 Hz for e = 0.8. Against ~75-90 mm/s available this only closes at 7 Hz and
  above (apex g / 8f^2 = 25 mm at 7 Hz), with no margin. More margin needs a faster plate (servo supply
  >= 5 A, faster servos), a higher e (stiffer plate support), or a working lower half of the stroke.
- **Timing.** Sensor exposure -> servo command ~80 ms (camera + ISP 42, wait 7, detection 22-36, control
  3); detection is 22-25 ms while tracking and 28-36 ms when searching the whole frame. Bounce logic now
  uses the frame's sensor time for everything measured.
- **Counting.** The 17:48 run logged 7 bounces; ~2 were real, the rest was the ball riding the heaving
  plate and the hand picking it up. An impact now needs a real flight (seen higher than the plate's own
  travel since the last impact).
- **First drops on the sine (18:25, 7 Hz, 6 mm).** Two attempts, recorded frames replayed offline
  (`f1`, `f2`). (1) A 0.30 s flight between two impacts = apex 110 mm, read as 71 mm: the height scale
  `D_mm` is ~93, not 60, and e ~ 0.84 (rebound 71 from 100 in the same scale). (2) The circle finder
  returned the ball in every frame, impacts and blur included (arc support 0.92-1.0); the ball was lost by
  the tracker's gates, sized for a rolling ball: 15 of 33 flight frames valid. With flight gates (wide
  gate around the last measurement, no radius continuity, support >= 0.8, quick re-confirm) the same
  frames give 30 of 33. (3) After the bounces died the ball rolled off at ~100 mm/s^2: the plate is ~0.8
  deg off level at 8.8 cm; the level tilt is now learnt while the ball is balanced and added in flight.
  (4) Frames are 18 or 36 ms apart: detection (22 ms) is slower than the camera (18 ms), so about every
  second frame is skipped. (5) The frame is 150 px tall and the plate ring is taller: a ball near the
  top or bottom edge of the plate leaves the picture.
- Settings after that: sine 9.0 cm, 8 mm, 5 Hz (needs 85 mm/s at e 0.84; ~120 available).
- **Drive "ramp" (default since 19:00; the user's idea).** Anchor on impacts instead of running a sine
  from the hand: each impact predicts the next (T_next = e T + c, c corrected by each prediction's own
  error), and the plate rises at a steady speed through a 0.12 s window centred on the predicted
  impact, so the timing only has to be right to within the window and the push per bounce is constant.
  Simulation (plate lag 85 ms, camera 90 ms late, 40 fps, radius noise): 20+ bounces in 6 s when the
  plate follows the commanded 92 mm/s; when it only reaches 0.67 of it the bounces shrink until a
  flight is shorter than rise + return (9-16 bounces). Not yet tried on the rig.
- **First drops on the ramp (19:20): one bounce each, the ball left the plate.** The tilt was commanded
  but could not have worked: one value frozen ~0.1 s after each impact, nothing before the first
  impact, capped at 3 deg (= ~150 mm/s of sideways correction at 1.5 m/s landing speed), while the
  balls landed 35-47 mm off centre drifting 130-300 mm/s outward. Now: steered on every frame from the
  first fall, cap 7 deg; the same recording replayed gives 5-7 deg towards the centre from the second
  frame of the fall. Also: the landing fit of the first fall now starts at the release (frames of
  the held ball gave a first prediction of "landing now" and snapped the plate up for one frame;
  latching or rate-limiting the rise instead halved the plate speed at impact in simulation).
  (Correction, 22:00: ball x, y are corrected for perspective, `_plane()`,
  with `D_mm` and `optical_center_px`; on 16 recorded flights the correction lowers the residual from
  straight-line horizontal motion from 2.6 to 2.0 mm rms, D = 130 would give 1.8.)
- **Descent test (20:00): the "dead zone below 8.2 cm" is lost motion on every reversal.** Empty plate,
  0.1 cm steps every 1.5 s, 8.3 -> 6.6 -> 8.3 cm, ring radius: no motion for the first 0.4 cm going down
  (92.2 px until 7.9), then steady to 101.5 px at 6.6; going back up no motion for 0.3 cm, then slow,
  and at 8.3 cm the ring read 96.9, not 92.2: the plate ended about half the stroke lower than it
  started, with its centre 7 px off. So the plate follows downward commands below 8.2 cm; what it
  does not do is reverse without losing ~4 mm, or return to where it was. Each bounce rise starts with
  a reversal. Cause not yet known (binding joints with soft servos, or play); servos are 180 deg
  units driven as 270 (real angle = 2/3 of the commanded one).
- **Servo range fixed (20:30).** The MG995s are 180-degree servos; the controller drove them as 270, so
  every angle was 2/3 of the commanded one (tilt, heave, everything). Now `SERVO_RANGE_DEG = 180`;
  `calibration.json` neutral / offsets / clamps x2/3 (same pulse at rest: 820 / 976 / 894 us) and
  `pid.json` kp, ki, kd x2/3, plant_accel x1.5, so the balance loop is the same loop. Ramp top 9.6 cm
  (s1 reaches its end clamp at ~9.65).
  Sweep after the fix (empty plate): 8.3 -> 9.6 cm moves the ring 93.5 -> 81.6 px (9.1 px/cm; it was
  4.7 before). Coming back down to 8.3 it stops at 89.0; only after going below (7.8) and up again
  does it read 93.5: the lost motion on reversal (~4.5 px, about 5 mm) is still there and is
  mechanical. Balance and circle have not been re-run with a ball since the rescale.
- **Step response of the full stroke (21:00, empty plate, 7.0 <-> 9.6 cm, 180-degree mapping).** Up:
  first motion 55-70 ms after the command, ~120 mm/s at best, most of the stroke by 230 ms, settled
  by 340 ms. One of the rises stopped half way (ring 94.7 instead of 82) and stayed there; the
  following down command then moved nothing for 550 ms. Another descent stopped after 4 px and hung at
  86 for the 600 ms logged. Cause unknown: supply sag (three MG995 on 6 V 2 A) or the plate hanging.
  In bounce mode the ring only went 103 -> 96 px during the rises (a third of the stroke): the rise
  is commanded for 0.14 s and re-timed on every frame, so the command flips up and down faster than
  the plate can answer. The plate's speed (~120 mm/s), not its stroke, is the limit: a bounce of
  period T needs 427 T mm/s at e 0.84, i.e. T <= 0.28 s.
- **Rise redesigned (21:40): one committed step per impact.** The user saw the plate start moving only
  at the third bounce. Causes: an impact is only seen ~0.14 s after it happened (most of a short
  flight), the first prediction after it was ~30 ms late, and the 0.14 s ramp was re-timed every frame.
  Now: a step (the servos run at their own speed) sent so the plate is half way up at the predicted
  impact, held 50 ms past it, never re-timed; stroke = what the flight leaves time for,
  v (T - 2 delay - hold) / 2; the next rise is planned from the prediction without waiting to see the
  impact, starting from the first fall. Simulation with the measured plate (60 ms dead time, 120 mm/s):
  from a 200 mm drop the plate is at full speed from the second impact on and 3 of 4 runs pass 10
  bounces; from 120 mm the flights (< 0.26 s) leave no time for a stroke and it dies; at 90 mm/s it
  dies. There is no margin: drop from 20 cm or higher.
- **Wave instead of pulses (22:30).** With the committed step the user saw no push at all: flights were
  0.2-0.29 s, and a rise that must start after the last impact is seen (0.14 s late) and be back down
  before the next has 0-3 mm of stroke left. The plate now runs a triangle wave locked to the
  predicted impacts and commanded `ramp_lag_s` early (delay compensation): rising from T/4 before each
  predicted impact to T/4 after it, travel 0.9 v T / 2 (13 mm at T = 0.25 s). Simulation: plate at full
  speed from the second impact and 16-19 bounces in most runs when `ramp_lag_s` is right; 25 ms of
  error in it halves the plate speed at impact. It is the number to measure next (commanded height
  against ring radius in /tmp/trace.csv during real attempts).
- **Triangle wave on the rig (22:45), then square.** The user still saw the push start at the third
  bounce. Recorded ring radius against the command: the timing was right from the first impact on (plate
  rising at impacts 1 and 2, lag 80-100 ms, so `ramp_lag_s` 0.1 holds), but the first cycle of the
  wave moved nothing (lost motion at reversal) and after that a 12 mm command came out as ~6.6 mm, ~46
  mm/s at the impacts, where a 0.25 s bounce needs ~110. Now the wave is square with the full 16 mm:
  the servos run flat out both ways. Simulation: plate at its full speed at every impact from the
  second on, sustained in 12 of 12 runs for a real lag of 85-110 ms, and still sustained at 90 mm/s;
  fails if the real lag is 60 ms (lag set too long).
- **Square wave on the rig (23:20): why the push came at the third bounce.** Frame by frame, command
  against ring: (1) the release was declared one bounce late. In flight the loop runs at ~27 frames/s
  (36-40 ms), an 11 cm fall is 4 frames, and "4 growing frames" was satisfied at the first impact
  itself; the real first flight was taken for the fall. (2) At that moment the wave sent the plate to
  the bottom, so it was moving down (-33, -72 mm/s) at the real second impact, which lost height
  (flight 0.18-0.20 s instead of ~0.26). The real third impact then got +59 / +69 mm/s. (3) Up, the
  plate did 13 mm in 0.21 s (~60 mm/s) on a 16 mm command, starting ~30-50 ms after it; down it is
  later and slower. (4) Real impacts were rejected as "no-lift" (the test assumed the plate does its
  whole commanded travel), which threw the predictions.
  Fixes: release = 3 frames going down by 30 mm; the plate waits at the bottom so its first move is
  up; commanded travel 26 mm (7.0-9.6) so the servos do not slow near the ends; the no-lift test uses
  the plate's real travel. Simulation at 27 frames/s: the plate is at full speed at the second impact
  in 24 of 24 runs.
- **Plate not level at the start, centre mark off the ring (00:30).** Three causes, all measured with
  the ring: (1) the plate's rest attitude is not repeatable. Level-commanded and empty, its ring centre
  was anywhere within 15 px from one start to the next, because each leg keeps ~5 mm of lost motion on
  a reversal; the startup calibration takes the setpoint from that ring, so the centre mark moved with
  it. Arriving from 1.5 cm below narrows it to +-4 px (+-1.4 deg), not to zero. (2) The plate leans
  as it moves away from 8.26 cm, where the servo offsets were set: ~1.5 deg below, 3-5 deg above
  (`tools/levelmap.py` -> `config/level_map.json`, added to every command, zero at 8.26). (3) Waiting
  at 7.0 cm the ring was too big for the frame and its tracker gave up (and its radius gate was tied
  to a calibration radius that itself varied 8 %).
  Fix: while waiting with the plate empty, a loop tilts the plate until the ring's centre is on the
  calibration's centre (`level_servo` in main.py); two restarts: ring centre within 0.4 px of the
  setpoint. Open: the loop needed ~6 deg of commanded tilt at 7.4 cm; whether "ring centred" is truly
  level has only the one check that a balanced ball had the ring at the same place (8.8 cm, 18:28).
- **Rise not matching the landing (01:00, user's observation, confirmed).** Ten drops: 2-5 bounces.
  The rise has to be commanded ~0.25 s before its impact (camera 0.09 s, plate 0.1 s, half the rise),
  i.e. before the previous impact is even seen, so it rests entirely on the predicted flight times, and
  those were off: the first flight from the fitted landing speed (0.40 s predicted, 0.27 s real: the
  fit includes frames of the hand), the next ones from "e T + c" (+-40 ms against a +-65 ms window).
  Now: first flight bounded by the fall from the hold height with e 0.75 (no push); later flights
  predicted half way between the last one and the wave's own period (`ramp_period_s` 0.25). Simulation
  at 27 frames/s, 110 mm drops: plate at full speed at impacts 2-4 in 8 of 8 runs for a real lag of
  60 or 85 ms; a plate that only does 70 mm/s cannot hold a 0.25 s bounce (needs 107).
  The ring tracker loses the ring during most flights (no real-plate trace in 9 of 10 attempts).
- The Pi reports `throttled=0x80000` (soft temperature limit has been hit); 65 C during these runs.

## The task

- Ball: ping-pong ball (40 mm).
- One bounce = the ball leaves the plate. 10 in a row.
- Balancing continues during the bounces: the ball must stay on the plate, near the centre.
- Start: the ball is dropped onto the plate from a height (not launched from rest; see "Why" below).

## What was measured (2026-12-06, `tools/heave.py`, thin plate)

Logs on the Pi: `/tmp/heave.csv` (sweep), `/tmp/kick0.csv`, `/tmp/kick1.csv` (empty plate),
`/tmp/kick_ball1.csv` (ball on the plate).

- Heave works through the kinematics: `Goto_N_time_spherical(0, 0, h)` with h from 7.6 to 9.2 cm.
- Delay command -> plate moving: ~0.1 s. Full stroke 7.6 -> 9.2 cm takes ~0.15 s once moving; going
  down is faster (~0.08 s, gravity helps) and overshoots, then rings for ~0.1 s.
- Average servo speed in that stroke ~140 deg/s, peak plate speed ~0.1-0.2 m/s. The servos (20 kg
  class) are rated well above 350 deg/s; the 6 V 2 A supply may limit three servos moving at once
  (not verified: compare one servo alone with all three).
- Ring radius as a height sensor is coarse: ~0.5 px per mm above 8.26 cm, almost flat below 8.2 cm
  (cause unknown: limit in the mechanism or the ring fit), and ~1 px quantisation.
- Ball radius in the image is ~22 px at the plate with ~+-1 px noise, so a 1-2 mm hop cannot be seen;
  a 7 cm bounce should be.
- The plate is not level at h = 7.6 cm with the current offsets (the ball rolled away during kicks).
  Offsets were levelled at 8.26 cm only.
- With the ball resting on the plate, 5 full-stroke kicks did not make it leave the plate (seen by eye).

## Why start from a drop

A ball at rest leaves the plate only if the plate decelerates faster than g at the top of a push; it
then flies v_plate^2 / 2g: ~0.5 mm at 0.1 m/s. Keeping a bounce going is much easier: the ball
arrives with speed v and the plate only has to make up what the impact loses,

    v_out = e * v_in + (1 + e) * u      ->  steady state  u = v * (1 - e) / (1 + e)

u = plate's upward speed at impact, e = coefficient of restitution (ball on the plate).

| plate frequency f | bounce height g/(8 f^2) | impact speed | u needed (e = 0.85) | amplitude ~ |
|---|---|---|---|---|
| 4 Hz | 7.7 cm | 1.2 m/s | 0.10 m/s | 5-6 mm |
| 3 Hz | 13.6 cm | 1.6 m/s | 0.13 m/s | 7-8 mm |

So start at 4 Hz. e depends on the plate: a thin, flexible plate absorbs the impact (low e), which is
why the plate is being replaced. Re-measure e on the new plate; if e drops, u grows fast.

## Design

### Heave: open-loop sinusoid
- h(t) = h0 + A sin(2 pi f t), h0 = 8.26 cm (the levelled height), A and f from the table.
- Open loop on purpose: a periodic command makes the 0.1-0.18 s delay irrelevant to timing. A bouncing
  ball on a sinusoidally moving plate has a stable period-1 orbit when the impact falls while the plate
  is moving up and decelerating; the ball locks into it by itself if dropped from about the steady
  height (~8 cm at 4 Hz).
- Optional: phase adjust. Measure each impact time and shift the sine's phase so the impact stays at
  the chosen phase.
- Fallback (Octo-Bouncer style): event-timed kicks. Predict the next impact from the last one
  (flight time T = 2 v / g) and send the push 0.1 s + rise time before it.

### Balance while bouncing: one tilt per bounce
- Tilt acts only at the impact: delta v_horizontal ~ (1 + e) * v_z * theta. At 4 Hz, 1 deg gives
  ~40 mm/s, i.e. ~10 mm drift per flight. Tilts must be small (clamp ~+-2 deg) and the plate level must
  be good at every height of the stroke.
- Per bounce (analytic / mirror law, as in Octo-Bouncer's `AnalyticalTiltController`):
  1. From the flight track: horizontal velocity v_h and predicted landing point p.
  2. Wanted outgoing horizontal velocity v_des = k * (centre - p) / T, k < 1.
  3. theta = (v_des - v_h) / ((1 + e) v_z), direction from p towards the centre.
  4. Send it near the apex so the plate is there before the impact (delay 0.1-0.18 s); hold it through
     the impact.
- The command each loop is (theta, phi, h(t)): h(t) from the sine, theta/phi updated once per bounce.

### State machine (`BALLBOT_MODE=bounce`)
1. READY: plate level, sine running, stream shows "drop the ball from ~8 cm".
2. CAPTURE: first impact seen; 2-3 bounces to lock.
3. BOUNCE: per-bounce tilt; count bounces on the stream.
4. SETTLE: after N (10) bounces, ramp A to 0 over ~1 s; the ball comes to rest; hand over to the normal
   rolling-ball PID (balance mode).

### Vision changes
- Impact = local maximum of the ball's image radius (camera below: higher = smaller). Count bounces
  from these.
- Perspective: a raised ball's image moves towards the optical axis; use radius -> height to map the
  position back to the plate plane before the tilt law.
- Detector: allow the radius to change in flight (size limits and Kalman gate).
- Backup: a USB microphone for impact timing and counting if the camera is not reliable.

## First steps on the new plate (no new runtime code needed)
1. e: hold the plate still, drop the ball from 10 and 20 cm, film or record it; ratio of successive
   bounce heights = e^2.
2. Plate frequency response, empty plate: sine at 3, 4, 5 Hz with A = 3-6 mm; measure the real
   amplitude (add a `sine` mode to `tools/heave.py`). Check one servo vs three for the supply limit.
3. Camera height map: hold the ball 0, 2, 5, 10 cm above the plate; image radius vs height.
4. Re-level at the heights of the stroke (not only 8.26 cm).
Then pick f and A and build `BALLBOT_MODE=bounce`.

## Tool

`tools/heave.py` (open loop, plate level, logs ring and ball radius per frame to CSV):

    BALLBOT_HW=1 PYTHONPATH=src .venv/bin/python -m ballbot.tools.heave sweep
    BALLBOT_HW=1 PYTHONPATH=src .venv/bin/python -m ballbot.tools.heave kick --h0 7.6 --dh 1.6 --up 0.25 --n 5 --period 1.2 --out /tmp/kick.csv

## References
- Octo-Bouncer (camera under a clear plate, analytic tilt, heave kicks): https://github.com/T-Kuhn/HighPrecisionStepperJuggler
- Rizzi & Koditschek, mirror law juggling: https://kodlab.seas.upenn.edu/planning-and-control-of-robotic-juggling-tasks/
- Open-loop sinusoid vs mirror law (bouncing ball stability): https://services.montefiore.uliege.be/stochastic/pubs/2003/SG03/wedge.pdf
