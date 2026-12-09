# Task 3: plan and spec (2026-12-08 evening)

This replaces the plan part of `bounce-plan.md`, which stays as the log of what was measured.
Goal: a ping-pong ball bounces 10 times in a row on the plate. The hardware is fixed.

## 1. What 10 bounces needs

| Need | Meaning | Depends on |
|---|---|---|
| Energy | the plate moves up fast enough at each contact to give back the height the bounce lost: speed = g T (1 - e) / (2 (1 + e)), T = flight time, e = restitution | the push (layer 3), the mechanism's top speed |
| Aim | the plate's tilt at contact sends the ball back to the plate's centre, and the real tilt is the tilt that was computed | the drive layer (layer 2) |
| Timing | the push is sent ~190 ms before the contact (the legs start to move 120-130 ms after a command) | prediction of the contact (sense) |

## 2. Measured facts the design rests on

Mechanism (empty plate, raw commands):
- The legs do not move alike: all legs together s1 0.37, s2 0.37, s3 0.81 mm per servo degree (model:
  0.8); one leg alone s1 0.29, s2 0.25, s3 0.62. So a "level" command tilts the plate.
- Lost motion: at one servo angle the corner is 4-7 mm higher coming down than going up.
- Coupling between legs is small (0.02-0.25) except s1 -> corner s3 (0.45).
- The rest pose at one command differs by up to 4 mm from run to run.
- Step response: first motion after 120-130 ms, at most ~100 mm/s.
- The plate's centre moves 8-16 px (6-12 mm) in the picture during a stroke. Part is tilt (legs unequal),
  part is the plate sliding sideways in its joints. The legs cannot move the plate sideways.

Sensing:
- Three 25 mm white stickers over the legs. A sticker's width in the picture gives its corner's height,
  absolute, ~0.35 mm noise, ~18 readings a second. Checked: the three stickers' mutual distances computed
  from the widths stay constant through a stroke, so the widths are right.
- With the plate at its lowest the s1 and s3 stickers leave the bottom of the frame; those readings are
  dropped, not guessed.
- The ring gives the plate's centre and mean height every frame.
- Ball: colour detection, 53-56 frames/s, exposure -> servo command ~50 ms.

Drive (act test only so far):
- A straight line per leg (angle at 0 mm, mm per degree), slow triangle: corners apart 3.4 -> 1.9 mm
  (median), the -4.7 mm bias of s2 gone.
- The line plus integral feedback from the stickers: corners apart 1.0 mm, height error +-1.1 mm.
- Fast square: the line alone halves the tilt (4.5 -> 2.2 mm); with feedback on it overshoots badly
  (asked 11 mm, moved 33 mm). Feedback is for slow motion only.

Bounce logic (in `bounce.py`, not re-tested since the last changes):
- Mirror-law tilt (0.8 of the computed value, at most 10 deg), tilt frozen 0.10 s before the contact,
  aimed at the plate's live centre; one latched push per contact.
- Last drops: 1-7 bounces, mostly 6; the pushes added no energy. Its angles go through the ideal
  kinematics, so the tilt really made is not the tilt asked.

## 3. Architecture: four layers, one way through

```
sense:  ball (x, y, z, v)   ring (centre, mean height)   stickers (3 corner heights)
plan:   balance PID | circle | bounce (contact prediction, mirror-law tilt, push)
          -> plate pose asked: height h, tilt (ux, uy)
drive:  pose -> 3 corner heights (geometry) -> 3 servo angles (each leg's line) [+ slow feedback]
act:    servos
```

The broken part today is the drive layer: three modes each send their own angles and only the act test
uses the measured lines. Spec for the one drive layer:

**D1. One entry.** `drive(h, ux, uy)` is the only path from a plate pose to servo angles, for every mode.
Corner height wanted for leg i = (h - h0) + R * (tilt component towards leg i), R = radius of the leg
joints. The servo angle is `deg_at_0[i] + height / mm_per_deg[i]` from `config/leg_map.json`.

**D2. Feedback, slow only.** Per leg an integral correction from its sticker (as in the act test). It runs
only when the commanded pose has changed by less than a threshold over the last 0.3 s; otherwise it is
frozen and its last value kept. A sticker that is not seen freezes that leg's correction.

**D3. Switch.** `drive: "model" | "map"` per mode config, default "model" until stage 2 passes, so balance
can be put back on the old path at once.

**D4. Limits.** Corner heights are clamped to the range the map was measured over; a clamp is logged.

**D5. Telemetry.** Per frame: corner heights wanted and seen, corrections, clamp flag. Dashboard: the
three leg charts already there, plus wanted vs seen tilt.

Calibration spec:

**C1.** `scripts/demo.sh heave` with a raw triangle over the whole stroke, then
`python -m ballbot.tools.legmap_fit` -> `config/leg_map.json` (lines, curves, zero widths). Run when the
mechanism or the stickers were touched, not at every start.

**C2. At every start** (a few seconds, no ball): go to the waiting height, feedback on until the three
corners are within 1 mm, keep the corrections. This takes out the run-to-run rest pose.

Plate centre (answer to "is the plate kept under the camera"): no. It is measured every frame and the ball's
target is the live centre. Levelness is a pass criterion; the centre's offset is only recorded, with an
alarm above 15 mm (something is loose).

## 4. Stages and pass criteria

| Stage | What | Pass |
|---|---|---|
| 0 | User: stickers ~1.5 cm towards the centre; check the s1 (output 13) and s2 (output 11) arms for looseness; PWM stays 50 Hz | - |
| 1 | Calibration over the whole stroke (C1), twice with a restart between | line residual < 1 mm rms; slopes of the two runs within 10 % |
| 2 | Drive layer D1-D5, empty plate | up / down: corners apart < 3 mm (95 %); tilt 5 deg in four directions: size within 1 deg, direction within 15 deg; balance with a ball no worse than today (limit cycle +-10 / +-7 mm) |
| 3 | The bounce push on the empty plate, through the drive layer | at the planned contact: corner speeds within 15 % of each other, tilt < 1 deg; record the top speed and the lead that gives it |
| 4 | Drops | per drop: bounces, timing error of each contact, landing distance from the centre, height of each bounce. Target: 10 bounces in at least 3 of 10 drops |

Stage 4 tuning rule, one kind of parameter at a time: height falling -> push (stroke, lead); landing
points spreading -> tilt gain; timing error large -> lead.

A stage that fails stops the plan there; the cause is found before going on.

## 5. Risks

1. **Energy.** ~100 mm/s may not hold the bounce height; e has not been measured. Stage 3 gives the speed,
   the first drops of stage 4 give e. If it is short, the bounce height is lowered; nothing else is free.
2. **Lost motion during the push.** The line leaves the 4-7 mm in. Every push goes up from the waiting
   height, so it should cost the same each time and be covered by lead and stroke. Stage 3 checks this.
3. **Stroke not covered by the map.** The lines are measured over -7.6 .. +5.2 mm; the bounce stroke is
   set to 26 mm. Stage 0 (stickers inward) and stage 1 extend the map; otherwise the stroke is cut to it.
4. **Stickers hidden** by the ball or a hand: D2 freezes; no extra handling.
5. **Sideways slide** of the plate cuts the usable radius by its size. Not fixable in software.

## 6. Decisions open with the user

1. Moving the stickers inward (else the stroke is limited to what the camera sees of them).
2. Stage 2 changes the path balance uses; D3 keeps the old one a switch away.
3. PWM 100 Hz: only after stage 3 has a baseline, as its own test (delay, jitter, servo temperature).
