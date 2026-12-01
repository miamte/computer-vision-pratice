"""Control a presentation with one hand and a webcam."""

import argparse
from math import dist
from pathlib import Path
import sys
import time


class GestureGate:
    """Require a held gesture and emit it only once per release."""

    def __init__(self):
        self.active = False
        self.previous = None
        self.started = 0.0
        self.latched = False

    def update(self, gesture, now):
        if gesture == "missing":
            self.active = False
        if gesture != self.previous:
            self.previous = gesture
            self.started = now

        if gesture in {"neutral", "point", "missing"}:
            self.latched = False
            return None

        hold = 0.65 if gesture == "activate" else 0.22
        if self.latched or now - self.started < hold:
            return None

        self.latched = True
        if gesture == "activate" and not self.active:
            self.active = True
            return "armed"
        if gesture == "stop" and self.active:
            self.active = False
            return "paused"
        if gesture in {"activate", "stop"}:
            return None
        return gesture if self.active else None



class TrackpadGate:
    """Confirm mode changes before sending pointer, scroll, or click input."""

    def __init__(self):
        self.mode = None
        self.candidate = None
        self.since = 0.0
        self.click_latched = False

    def update(self, gesture, now):
        if gesture == "missing":
            self.mode = self.candidate = None
            self.click_latched = False
            return None

        if gesture != self.candidate:
            self.candidate = gesture
            self.since = now

        elapsed = now - self.since
        if gesture == "pinch":
            if self.mode == "point" and not self.click_latched and elapsed >= 0.07:
                self.click_latched = True
                return "click"
            return None

        if gesture == "aim":
            return None

        if gesture == "neutral":
            if elapsed >= 0.20:
                self.mode = None
                self.click_latched = False
            return None

        if gesture == self.mode and not self.click_latched:
            return gesture

        delay = 0.23 if self.mode == "scroll" and gesture == "point" else 0.10
        if elapsed < delay:
            return None

        self.mode = gesture
        self.click_latched = False
        return gesture


class TrackpadScroll:
    """Smooth vertical movement and preserve fractional scroll pixels."""

    def __init__(self, pixels_per_height):
        self.pixels_per_height = pixels_per_height
        self.height = None
        self.pending = 0.0

    def update(self, height):
        if height is None or self.height is None:
            self.height = height
            self.pending = 0.0
            return 0

        smoothed_height = self.height + 0.50 * (height - self.height)
        self.pending += (self.height - smoothed_height) * self.pixels_per_height
        self.height = smoothed_height

        pixels = int(self.pending)
        self.pending -= pixels
        return pixels


def classify(landmarks, *, trackpad=False):
    points = [(p.x, p.y, p.z) for p in landmarks]
    palm_width = dist(points[5], points[17])
    if palm_width < 1e-6:
        return "neutral"

    fingers = [
        dist(points[0], points[tip]) > 1.13 * dist(points[0], points[tip - 2])
        for tip in (8, 12, 16, 20)
    ]
    if trackpad:
        index, middle, ring, pinky = fingers
        # A straight middle finger can look shorter when angled toward the camera.
        middle_length = sum(dist(points[j], points[j + 1]) for j in range(9, 12))
        middle_straight = middle_length > 0 and dist(points[9], points[12]) > 0.90 * middle_length
        if ring or pinky:
            return "neutral"
        if index and (middle or middle_straight):
            return "scroll"
        if middle or middle_straight:
            return "neutral"
        pinch_ratio = dist(points[4], points[8]) / palm_width
        if pinch_ratio < 0.26:
            return "pinch"
        if pinch_ratio < 0.42:
            return "aim"
        return "point" if index else "neutral"

    if not any(fingers):
        return "stop"

    pinch_distances = [dist(points[4], points[tip]) for tip in (8, 12, 16)]
    pinch = min(range(3), key=pinch_distances.__getitem__)
    if pinch_distances[pinch] < 0.30 * palm_width:
        return ("play", "next", "back")[pinch]

    if all(fingers):
        return "activate"
    if fingers == [True, False, False, False]:
        return "point"
    return "neutral"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("hand_landmarker.task"))
    parser.add_argument("--control", action="store_true", help="Send input to the frontmost application")
    parser.add_argument("--scroll", action="store_true", help="Trackpad gestures: one finger to point, two to scroll")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Hand Landmarker model missing: {args.model}")

    import cv2
    import mediapipe as mp

    pixel_scroll = args.control and args.scroll and sys.platform == "darwin"
    if pixel_scroll:
        import Quartz

    if args.control:
        import pyautogui

        pyautogui.PAUSE = 0
        screen_width, screen_height = pyautogui.size()

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    camera = cv2.VideoCapture(args.camera)
    gate = GestureGate()
    pointer = None
    timestamp = -1
    last_action = "-"
    keys = {"next": "right", "back": "left", "play": "space"}
    trackpad_gate = TrackpadGate()
    trackpad_scroll = TrackpadScroll(1800 if not args.control or pixel_scroll else 40)

    try:
        if not camera.isOpened():
            raise SystemExit("Camera unavailable. Check camera permissions and --camera.")
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("Could not read a webcam frame.")
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic()
                timestamp = max(timestamp + 1, int(now * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, timestamp)
                gesture = "missing"
                height, width = frame.shape[:2]
                if result.hand_world_landmarks:
                    gesture = classify(result.hand_world_landmarks[0], trackpad=args.scroll)
                    tip = result.hand_landmarks[0][8]
                    cv2.circle(frame, (int(tip.x * width), int(tip.y * height)), 7, (0, 220, 255), -1)

                trackpad_action = trackpad_gate.update(gesture, now) if args.scroll else None
                action = trackpad_action if trackpad_action == "click" else None
                if not args.scroll:
                    action = gate.update(gesture, now)
                if action:
                    last_action = action
                    print(f"{now:.2f} {action}", flush=True)
                    if args.control:
                        if action == "click":
                            pyautogui.click()
                        elif action in keys:
                            pyautogui.press(keys[action])

                if args.scroll:
                    scroll_height = None
                    if trackpad_action == "scroll":
                        middle_tip = result.hand_landmarks[0][12]
                        scroll_height = (tip.y + middle_tip.y) / 2
                    scroll = 0
                    if scroll_height is not None or trackpad_gate.mode != "scroll":
                        scroll = trackpad_scroll.update(scroll_height)
                    if scroll:
                        last_action = "scroll up" if scroll > 0 else "scroll down"
                        if pixel_scroll:
                            event = Quartz.CGEventCreateScrollWheelEvent(
                                None, Quartz.kCGScrollEventUnitPixel, 1, scroll
                            )
                            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
                        elif args.control:
                            pyautogui.scroll(scroll)

                pointing = trackpad_action == "point" if args.scroll else gesture == "point" and gate.active
                if pointing:
                    target = (tip.x, tip.y)
                    if pointer is None:
                        pointer = target
                    else:
                        pointer = tuple(old + 0.25 * (new - old) for old, new in zip(pointer, target))
                    if args.control:
                        x, y = (min(0.99, max(0.01, (v - 0.15) / 0.70)) for v in pointer)
                        pyautogui.moveTo(round(x * (screen_width - 1)), round(y * (screen_height - 1)))
                elif gesture not in {"aim", "pinch"}:
                    pointer = None

                mode = "TRACKPAD" if args.scroll else "SLIDES"
                if not args.control:
                    mode = f"PREVIEW {mode}"
                active = trackpad_action is not None if args.scroll else gate.active
                state = "ACTIVE" if active else "PAUSED"
                cv2.putText(frame, f"{mode} | {state} | {gesture} | Last: {last_action}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 250, 110), 2)
                cv2.imshow("Gesture Presenter (Esc to quit)", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
