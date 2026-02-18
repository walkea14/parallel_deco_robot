import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass

@dataclass
class HandState:
    cx: float
    cy: float
    area: float
    bbox: tuple  # (x, y, w, h)
    label: str   # "Left" or "Right"
    gesture: str

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def norm01_to_signed(v01):
    # MediaPipe normalized coords are [0,1]. Convert to [-1,1] centered at 0.5
    return (v01 - 0.5) * 2.0

def compute_bbox_and_center(landmarks, w, h):
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    x_min = int(min(xs) * w)
    x_max = int(max(xs) * w)
    y_min = int(min(ys) * h)
    y_max = int(max(ys) * h)
    bw = max(1, x_max - x_min)
    bh = max(1, y_max - y_min)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    area = float(bw * bh)
    return (x_min, y_min, bw, bh), (cx, cy), area

def simple_gesture(landmarks):
    """
    Cheap heuristic:
    - Compare fingertip y to PIP joint y (in image coords, y increases downward).
    - If most fingertips are above their PIPs -> "Open"
    - Else -> "Fist-ish"
    This is not robust for all rotations, but good enough for a bonus label.
    """
    tips = [8, 12, 16, 20]     # index, middle, ring, pinky tips
    pips = [6, 10, 14, 18]     # corresponding PIP joints
    extended = 0
    for t, p in zip(tips, pips):
        if landmarks[t].y < landmarks[p].y:
            extended += 1
    return "Open" if extended >= 3 else "Fist-ish"

def draw_hand_box(frame, hs: HandState, color):
    x, y, bw, bh = hs.bbox
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
    cv2.circle(frame, (int(hs.cx), int(hs.cy)), 6, color, -1)
    text = f"{hs.label} | {hs.gesture} | area={int(hs.area)}"
    cv2.putText(frame, text, (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    print("CAP opened?", cap.isOpened())

    if not cap.isOpened():
        raise RuntimeError("Could not open default camera (index 0).")

    import mediapipe as mp
    import inspect

    print("mediapipe module path:", mp.__file__)
    print("mediapipe attrs sample:", [a for a in dir(mp) if "solutions" in a])

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    # Baselines: store per-hand baseline center (normalized) and area
    baseline = {
        "Left":  None,  # dict: {"cx01":..., "cy01":..., "area":...}
        "Right": None
    }

    # Thresholds (tune these)
    pos_deadband = 0.08   # normalized [-1,1] space-ish (roughly ~8% of frame half-width)
    area_deadband = 0.18  # 18% change in bbox area before dz responds

    print("Controls:")
    print("  c  -> capture baseline (both hands if present)")
    print("  r  -> reset baseline")
    print("  q  -> quit")

    while True:
        #ok, frame = cap.read()
        ok, frame = cap.read()
        print("read ok?", ok, "frame is None?", frame is None)
        if not ok or frame is None:
            print("Camera read failed. Exiting loop.")
            break

        #if not ok:
        #    break

        frame = cv2.flip(frame, 1)  # mirror like a selfie camera
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # Collect detected hands
        detected = {}

        if result.multi_hand_landmarks and result.multi_handedness:
            for hand_lms, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                label = handedness.classification[0].label  # "Left" or "Right"
                bbox, (cx, cy), area = compute_bbox_and_center(hand_lms.landmark, w, h)
                gesture = simple_gesture(hand_lms.landmark)
                detected[label] = HandState(cx=cx, cy=cy, area=area, bbox=bbox, label=label, gesture=gesture)

        # Draw + compute control
        control_output = {"dx": 0.0, "dy": 0.0, "dz": 0.0, "active": False}

        for label, hs in detected.items():
            color = (0, 255, 0) if label == "Right" else (0, 0, 255)  # BGR
            draw_hand_box(frame, hs, color)

        # Use RIGHT hand as the primary control hand (common pattern),
        # while LEFT can act as "anchor" later if you want.
        if baseline["Right"] and "Right" in detected:
            b = baseline["Right"]
            hs = detected["Right"]

            # current normalized center in [0,1]
            cx01 = hs.cx / w
            cy01 = hs.cy / h

            # convert to signed [-1,1] around center
            cur_x = norm01_to_signed(cx01)
            cur_y = norm01_to_signed(cy01)
            base_x = norm01_to_signed(b["cx01"])
            base_y = norm01_to_signed(b["cy01"])

            dx = cur_x - base_x
            dy = cur_y - base_y

            # area change as a proxy for depth
            dz = (hs.area - b["area"]) / max(1.0, b["area"])

            # deadbands (ignore tiny jitter)
            if abs(dx) < pos_deadband: dx = 0.0
            if abs(dy) < pos_deadband: dy = 0.0
            if abs(dz) < area_deadband: dz = 0.0

            # clamp to sane range
            dx = clamp(dx, -1.0, 1.0)
            dy = clamp(dy, -1.0, 1.0)
            dz = clamp(dz, -1.0, 1.0)

            active = (dx != 0.0) or (dy != 0.0) or (dz != 0.0)
            control_output.update({"dx": dx, "dy": dy, "dz": dz, "active": active})

        # HUD
        cv2.putText(frame, f"Baseline L: {'Y' if baseline['Left'] else 'N'}  R: {'Y' if baseline['Right'] else 'N'}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)

        cv2.putText(frame, f"Control active={control_output['active']}  dx={control_output['dx']:.2f} dy={control_output['dy']:.2f} dz={control_output['dz']:.2f}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)

        # Optional: show “port/starboard” silliness
        cv2.putText(frame, "Right=GREEN (starboard)  Left=RED (port)",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.putText(frame, "LIVE", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(frame, f"mean={frame.mean():.1f}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Hand Tracker (OpenCV + MediaPipe)", frame)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            baseline["Left"] = None
            baseline["Right"] = None
        elif key == ord('c'):
            # capture baseline for whichever hands are currently visible
            for label in ["Left", "Right"]:
                if label in detected:
                    hs = detected[label]
                    baseline[label] = {"cx01": hs.cx / w, "cy01": hs.cy / h, "area": hs.area}
            print("Baseline captured:", baseline)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
