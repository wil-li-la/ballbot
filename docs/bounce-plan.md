# Task 3 plan: bounce a ping-pong ball 10 times in a row (while balancing)

Status 2026-12-06: **paused until the plate is replaced.** The current acrylic plate is too thin: the
ball does not bounce off it. Nothing below has been built except the heave test tool.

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
