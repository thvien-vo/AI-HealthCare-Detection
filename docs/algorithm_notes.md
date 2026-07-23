# Algorithm Notes

Detailed rationale for the three detection algorithms used in BlueCore
Health AI. This document is aimed at contributors and clinicians reviewing
the detection logic, not end users.

## 1. Fall Detector (YOLOv8n-pose)

### Medical rationale
A fall is characterized by a sudden, sustained change in upper-body
orientation: the shoulder line rotates away from horizontal (lateral
tilt), and/or the head drops toward or below shoulder height (head
collapse) as postural control is lost. Both are observable from 2D body
keypoints without depth sensing.

### Formula
- Lateral tilt: `angle = atan2(|Δy_shoulders|, |Δx_shoulders|)` in degrees.
- Head collapse: `head_ratio = (avg_shoulder_y − nose_y) / shoulder_width`.
- Unconscious escalation: `eye_confidence = (conf_left_eye + conf_right_eye) / 2`.

### Threshold justification
- `TILT_ANGLE_THRESHOLD = 25°` — normal seated posture sways a few
  degrees; 25° reliably separates intentional lean from a fall in
  informal testing.
- `HEAD_DROP_RATIO = 0.3` — below this, the nose has dropped to roughly
  a third of shoulder width above the shoulder line, consistent with
  the head slumping forward/down.
- `FALL_COUNTER_LIMIT = 30` / `UNCONSCIOUS_COUNTER_LIMIT = 45` frames —
  sustained-frame counters (rather than single-frame triggers) filter
  out momentary pose-estimation noise.

### False positive scenarios
- Reaching down to pick something up.
- Leaning far forward to operate a device or table.
- Stretching or adjusting position in the wheelchair.
- Poor lighting or partial occlusion degrading keypoint confidence,
  which can spuriously lower eye confidence.

### Suggested improvements
- Add a recovery-time check (return to stable pose before resetting
  counters) to avoid double-counting a single event.
- Combine with an IMU or accelerometer signal for cross-validation.
- Use a temporal pose-sequence model (e.g., ST-GCN) rather than
  per-frame thresholds.

## 2. Eye Monitor (MediaPipe FaceMesh + EAR)

### Medical rationale
Eye Aspect Ratio (EAR) is a well-established proxy for eyelid closure:
as the eyelid closes, the vertical eye-height landmarks converge while
horizontal eye width stays roughly constant, so EAR drops sharply.
Sustained low EAR indicates the eyes have been closed for an
abnormally long time, relevant to drowsiness or a medical event.

### Formula
`EAR = (H1 + H2) / (2 × W)`, where `H1`/`H2` are two vertical eyelid
distances and `W` is the horizontal eye width. The wider-projected
("dominant") eye is used per frame, since head yaw can foreshorten one
eye's landmarks and make its EAR unreliable.

### Threshold justification
- `FRAME_CLOSE_THRESHOLD = 0.22` — widely cited in EAR-based drowsiness
  literature as the point below which eyes are effectively closed.
- `TIME_LIMIT = 30` frames — filters out normal blinks (a blink lasts
  only a few frames) while catching sustained closure.

### False positive scenarios
- Voluntary prolonged blinking or squinting (e.g., in bright light).
- Glasses, reflections, or heavy eyelashes occluding landmarks.
- Extreme head angles reducing landmark accuracy on both eyes at once.

### Suggested improvements
- Track blink rate as a baseline and flag deviations rather than a
  fixed absolute threshold.
- Use both eyes' EAR jointly with a confidence-weighted average
  instead of a single dominant eye.
- Add IR/low-light camera support for nighttime monitoring.

## 3. Stroke Detector (MediaPipe FaceMesh, facial axis asymmetry)

### Medical rationale
Cranial nerve VII (facial nerve) palsy — a hallmark sign of acute
stroke and Bell's palsy — causes unilateral facial muscle weakness,
most visibly a drooping mouth corner on the affected side. Comparing
the mouth-corner axis angle to the (largely rigid) eye axis angle
isolates mouth droop from head tilt, since a whole-head tilt rotates
both axes together and cancels out in the difference.

### Formula
`eye_angle = atan2(Δy_eyes, Δx_eyes)`,
`mouth_angle = atan2(Δy_mouth, Δx_mouth)`,
`angle_diff = |mouth_angle − eye_angle|`.

### Threshold justification
- `ASYMMETRY_THRESHOLD = 7.0°` — small enough to catch clinically
  meaningful droop, large enough to tolerate normal facial expression
  asymmetry and landmark jitter.
- `STROKE_TIME_BUFFER = 45` frames — requires sustained asymmetry
  (not a single expressive frame, e.g. a wink or one-sided smile).

### False positive scenarios
- Talking, chewing, yawning, or animated one-sided expressions.
- Dramatic makeup or facial hair altering apparent landmark position.
- Rapid head tilts during the transient frames before both axes
  re-stabilize.

### Suggested improvements
- Incorporate multiple landmark pairs (e.g., eyebrow height, nasolabial
  fold) for a more robust droop score.
- Require the asymmetry to persist during a "neutral face" state
  (excluding active speech) to reduce false positives.
- Add depth-camera support to disambiguate genuine droop from head
  rotation more robustly.
