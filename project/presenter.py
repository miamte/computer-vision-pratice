"""Control a presentation or a document with one hand and a webcam."""

import argparse
from math import acos, degrees, dist, exp, hypot, pi
from pathlib import Path
import sys
import threading
import time


# Document (trackpad) mode timing, in seconds. All filters below use real time,
# not frame counts, so the feel stays similar when the camera FPS changes.
CONFIRM_DELAY = 0.10      # a new pointer/scroll pose must hold this long
SCROLL_EXIT_DELAY = 0.15  # middle finger must look folded this long to leave scroll
NEUTRAL_EXIT_DELAY = 0.20 # other poses must hold this long to drop the mode
CLICK_HOLD = 0.05         # pinch must hold this long before a click
CLICK_REARM = 0.06        # fingers must stay apart this long before the next click

# Thumb-index distance divided by palm width.
PINCH_ENTER = 0.26        # closer than this starts a pinch (click)
PINCH_RELEASE = 0.34      # a pinch ends only after opening past this
AIM_RATIO = 0.42          # closer than this freezes the pointer (click ready)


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
    """Confirm mode changes before sending pointer, scroll, or click input.

    Returns "point" or "scroll" while that mode is active, "click" once per
    pinch, and None when no input should be sent this frame.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = None
        self.gesture = "missing"
        self.candidate = None
        self.since = 0.0
        self.click_ready = False
        self.apart_since = None
        self.pinch_since = None
        self.clicked_at = None

    def update(self, gesture, now):
        if gesture == "missing":
            self.reset()
            return None

        self.gesture = gesture
        if gesture != self.candidate:
            self.candidate = gesture
            self.since = now
        elapsed = now - self.since

        # Re-arm the click only after the fingers have stayed apart for a moment,
        # so a noisy reading near the threshold cannot produce a second click.
        # A pinch that flickers for a frame still counts as one continuous pinch.
        if gesture == "pinch":
            self.apart_since = None
            if self.pinch_since is None:
                self.pinch_since = now
        elif self.apart_since is None:
            self.apart_since = now
        if self.apart_since is not None and now - self.apart_since >= CLICK_REARM:
            self.pinch_since = None
            if self.mode in {"point", "scroll"}:
                self.click_ready = True

        if gesture in {"aim", "pinch"}:
            # Click preparation never changes the mode and never moves the pointer.
            if gesture == "pinch" and self.mode in {"point", "scroll"} and self.click_ready \
                    and now - self.pinch_since >= CLICK_HOLD:
                self.click_ready = False
                self.clicked_at = now
                return "click"
            return None

        if gesture == "neutral":
            if elapsed >= NEUTRAL_EXIT_DELAY:
                self.mode = None
                self.click_ready = False
            return None

        if gesture == self.mode:
            return gesture

        delay = SCROLL_EXIT_DELAY if self.mode == "scroll" else CONFIRM_DELAY
        if elapsed < delay:
            return None

        self.mode = gesture
        self.click_ready = True
        return gesture

    @property
    def status(self):
        if self.gesture == "missing":
            return "NO HAND"
        if self.mode in {"point", "scroll"} and self.gesture in {"aim", "pinch"}:
            return "CLICK READY" if self.click_ready else "CLICKED"
        if self.mode == "point":
            return "POINTER"
        if self.mode == "scroll":
            return "SCROLL"
        return "WAIT"


class OneEuroFilter:
    """Time-based low-pass filter: steady when the hand is still, quick when it moves."""

    def __init__(self, min_cutoff=1.0, beta=6.0, d_cutoff=3.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.time = None
        self.value = None
        self.raw = None
        self.velocity = None
        self.speed = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        # Exact form of the usual 1/(1 + tau/dt): keeps the result the same at any FPS.
        return 1.0 - exp(-dt * 2 * pi * cutoff)

    def __call__(self, now, value):
        if self.time is None or now <= self.time:
            if self.time is None:
                self.time, self.value, self.raw = now, tuple(value), tuple(value)
                self.velocity = tuple(0.0 for _ in value)
            return self.value

        dt = now - self.time
        self.time = now
        raw_velocity = [(new - old) / dt for new, old in zip(value, self.raw)]
        self.raw = tuple(value)
        a_d = self._alpha(self.d_cutoff, dt)
        self.velocity = tuple(old + a_d * (new - old) for old, new in zip(self.velocity, raw_velocity))
        self.speed = hypot(*self.velocity)
        a = self._alpha(self.min_cutoff + self.beta * self.speed, dt)
        self.value = tuple(old + a * (new - old) for old, new in zip(self.value, value))
        return self.value


def smoothstep(edge0, edge1, x):
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3 - 2 * t)


class PointerMapper:
    """Turn the index fingertip into a screen position.

    relative: moves like a trackpad. Every time pointing starts (first frame,
    after scrolling, after a click, after the hand comes back) the current
    fingertip becomes the new reference, so the pointer never jumps.
    absolute: the fingertip position maps to a screen position, as before.
    When pointing starts, the pointer glides to it over a short time.
    """

    SLOW_GAIN, FAST_GAIN = 0.9, 2.6    # screen widths per camera width
    SLOW_SPEED, FAST_SPEED = 0.08, 0.6  # camera widths per second
    EASE_TIME = 0.20

    def __init__(self, screen_size, mode="relative", speed=1.0):
        self.width, self.height = screen_size
        self.mode = mode
        self.speed = speed
        self.aspect = 9 / 16  # camera height / width, set by the caller
        self.filter = OneEuroFilter()
        self.position = (self.width / 2, self.height / 2)
        self.anchor = None
        self.ease_from = None
        self.ease_start = 0.0
        self.sent = None

    def release(self):
        """Stop following the finger; the next update starts a new stroke."""
        self.anchor = None
        self.filter.reset()

    def _clamp(self, x, y):
        # Stay one pixel away from the corners (PyAutoGUI fail-safe points).
        return (min(self.width - 2.0, max(1.0, x)), min(self.height - 2.0, max(1.0, y)))

    def update(self, now, tip, current=None):
        """Return an integer (x, y) to move to, or None when nothing should move."""
        if tip is None:
            self.release()
            return None

        smoothed = self.filter(now, tip)
        if self.anchor is None:
            self.anchor = smoothed
            if current is not None:
                self.position = self._clamp(*current)
            self.sent = tuple(round(v) for v in self.position)
            self.ease_from, self.ease_start = self.position, now
            if self.mode == "relative":
                return None

        if self.mode == "relative":
            dx = smoothed[0] - self.anchor[0]
            dy = (smoothed[1] - self.anchor[1]) * self.aspect
            self.anchor = smoothed
            speed = self.filter.speed
            gain = self.SLOW_GAIN + (self.FAST_GAIN - self.SLOW_GAIN) * smoothstep(
                self.SLOW_SPEED, self.FAST_SPEED, speed)
            scale = gain * self.speed * self.width
            self.position = self._clamp(self.position[0] + dx * scale, self.position[1] + dy * scale)
        else:
            half_span = 0.35 / self.speed
            x, y = (min(0.99, max(0.01, (v - 0.5) / (2 * half_span) + 0.5)) for v in smoothed)
            target = (x * (self.width - 1), y * (self.height - 1))
            k = smoothstep(0.0, 1.0, (now - self.ease_start) / self.EASE_TIME)
            start = self.ease_from
            self.position = self._clamp(*(a + k * (b - a) for a, b in zip(start, target)))

        rounded = tuple(round(v) for v in self.position)
        if rounded == self.sent:
            return None
        self.sent = rounded
        return rounded


class TrackpadScroll:
    """Turn vertical hand movement into scroll pixels.

    The amount is proportional to hand displacement (not to frames), so the
    same movement scrolls about the same distance at any FPS. Small tremor
    inside DEADZONE is ignored, and scrolling stops when the hand stops.
    """

    SMOOTHING = 0.04   # seconds, low-pass time constant for the hand height
    DEADZONE = 0.012   # fraction of camera height to move before scrolling starts
    STOP_SPEED = 0.05  # camera heights per second, below this the hand is "still"
    STOP_HOLD = 0.15   # stay still this long to stop and need the deadzone again
    GAP = 0.25         # if updates stop this long (pose flicker), restart from here
    # Faster hand movement scrolls further: x1 at or below SLOW, up to x3.5 at FAST.
    ACCEL_SLOW, ACCEL_FAST, ACCEL_MAX = 0.15, 0.8, 3.5  # camera heights per second

    def __init__(self, pixels_per_height):
        self.pixels_per_height = pixels_per_height
        self.reset()

    def reset(self):
        self.height = None
        self.time = None
        self.anchor = None
        self.velocity = 0.0
        self.moving = False
        self.still_since = None

    def update(self, height, now=None):
        """Return the scroll amount for this frame; positive scrolls up."""
        if now is None:
            now = time.monotonic()
        if height is None:
            self.reset()
            return 0.0
        if self.height is None or now - self.time > self.GAP:
            self.reset()
            self.height = self.anchor = height
            self.time = now
            return 0.0

        dt = max(1e-3, now - self.time)
        self.time = now
        previous = self.height
        self.height += (1 - exp(-dt / self.SMOOTHING)) * (height - self.height)
        moved = self.height - previous
        self.velocity += (1 - exp(-dt / 0.10)) * (moved / dt - self.velocity)

        if not self.moving:
            offset = self.height - self.anchor
            if abs(offset) <= self.DEADZONE:
                return 0.0
            self.moving = True
            self.still_since = None
            moved = offset - (self.DEADZONE if offset > 0 else -self.DEADZONE)
        elif abs(self.velocity) < self.STOP_SPEED:
            if self.still_since is None:
                self.still_since = now
            elif now - self.still_since >= self.STOP_HOLD:
                self.moving = False
                self.anchor = self.height
        else:
            self.still_since = None

        boost = 1 + (self.ACCEL_MAX - 1) * smoothstep(self.ACCEL_SLOW, self.ACCEL_FAST, abs(self.velocity))
        return -moved * self.pixels_per_height * boost


class ScrollEmitter:
    """Send scroll pixels at a steady 120 Hz so each camera frame is spread out."""

    RATE = 120
    SMOOTHING = 0.045

    def __init__(self, send):
        self.send = send
        self.pending = 0.0
        self.remainder = 0.0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, pixels):
        with self.lock:
            self.pending += pixels

    def clear(self):
        with self.lock:
            self.pending = self.remainder = 0.0

    def close(self):
        self.running = False
        self.thread.join(timeout=0.5)

    def _run(self):
        last = time.monotonic()
        while self.running:
            time.sleep(1 / self.RATE)
            now = time.monotonic()
            dt, last = now - last, now
            with self.lock:
                step = self.pending if abs(self.pending) < 1 else self.pending * (1 - exp(-dt / self.SMOOTHING))
                self.pending -= step
                self.remainder += step
                pixels = int(round(self.remainder, 6))
                self.remainder -= pixels
            if pixels:
                self.send(pixels)


class TrackpadController:
    """Combine the gate, pointer, and scroll logic for one camera frame."""

    def __init__(self, pointer, scroller):
        self.gate = TrackpadGate()
        self.pointer = pointer
        self.scroller = scroller

    def update(self, now, gesture, tip=None, scroll_height=None, current=None):
        """Return (action, move_to, scroll_pixels). action is "click" or None."""
        action = self.gate.update(gesture, now)
        move_to = self.pointer.update(now, tip if action == "point" else None, current)

        scroll = 0.0
        if action == "scroll":
            scroll = self.scroller.update(scroll_height, now)
        elif self.gate.mode != "scroll" or self.gate.gesture in {"aim", "pinch"}:
            self.scroller.reset()  # no scrolling while the thumb reaches for a click
        # While the scroll mode is held through a short pose flicker, keep the
        # scroll reference; TrackpadScroll.GAP restarts it after a long pause.
        return ("click" if action == "click" else None), move_to, scroll

    @property
    def status(self):
        return self.gate.status


def _bend(a, b, c):
    u = [q - p for p, q in zip(a, b)]
    w = [q - p for p, q in zip(b, c)]
    nu, nw = hypot(*u), hypot(*w)
    if nu < 1e-9 or nw < 1e-9:
        return 0.0
    cos = sum(p * q for p, q in zip(u, w)) / (nu * nw)
    return degrees(acos(min(1.0, max(-1.0, cos))))


def finger_state(points, tip):
    """Return "extended", "folded", or "unsure" for the finger ending at tip.

    Uses the wrist-to-tip distance (the original rule) together with the total
    bend of the three finger joints, measured in 3D world coordinates. In the
    MediaPipe test photos straight fingers bend about 40-50 degrees in total and
    folded fingers about 180-260 degrees.
    """
    mcp = tip - 3
    reach = dist(points[0], points[tip]) / max(1e-6, dist(points[0], points[tip - 2]))
    bend = (_bend(points[0], points[mcp], points[mcp + 1])
            + _bend(points[mcp], points[mcp + 1], points[mcp + 2])
            + _bend(points[mcp + 1], points[mcp + 2], points[tip]))
    if reach > 1.13 or bend < 70:
        return "extended"
    if reach < 1.05 and bend > 120:
        return "folded"
    return "unsure"


def pinch_ratio(points):
    palm_width = dist(points[5], points[17])
    return dist(points[4], points[8]) / palm_width if palm_width > 1e-6 else 99.0


def classify(landmarks, *, trackpad=False, scrolling=False, pinched=False):
    """Classify a hand pose.

    In trackpad mode, scrolling=True keeps "scroll" while the middle finger is
    only uncertain (briefly hidden), and pinched=True requires the fingers to
    open past PINCH_RELEASE before the pinch ends.
    """
    points = [(p.x, p.y, p.z) for p in landmarks]
    palm_width = dist(points[5], points[17])
    if palm_width < 1e-6:
        return "neutral"

    if trackpad:
        index, middle, ring, pinky = (finger_state(points, tip) for tip in (8, 12, 16, 20))
        # A straight middle finger can look shorter when angled toward the camera.
        middle_length = sum(dist(points[j], points[j + 1]) for j in range(9, 12))
        if middle_length > 0 and dist(points[9], points[12]) > 0.90 * middle_length:
            middle = "extended"
        if ring == "extended" or pinky == "extended":
            return "neutral"
        # Thumb to index wins over the finger count, so a click works both with the
        # index finger alone and with the two-finger (pointer held) pose.
        ratio = pinch_ratio(points)
        if ratio < (PINCH_RELEASE if pinched else PINCH_ENTER):
            return "pinch"
        if ratio < AIM_RATIO:
            return "aim"
        if index == "extended" and middle == "extended":
            return "scroll"
        if scrolling and "folded" not in (index, middle):
            return "scroll"  # one finger briefly unclear: stay in scroll, never jump to pointer
        if middle == "extended":
            return "neutral"
        return "point" if index == "extended" else "neutral"

    fingers = [
        dist(points[0], points[tip]) > 1.13 * dist(points[0], points[tip - 2])
        for tip in (8, 12, 16, 20)
    ]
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


STATUS_COLORS = {  # BGR
    "NO HAND": (60, 60, 220),
    "WAIT": (130, 130, 130),
    "POINTER": (80, 200, 80),
    "SCROLL": (230, 150, 40),
    "HOLD": (230, 150, 40),
    "CLICK READY": (0, 210, 240),
    "CLICKED": (0, 140, 255),
    "ACTIVE": (80, 200, 80),
    "PAUSED": (130, 130, 130),
}


def draw_overlay(cv2, frame, status, lines, landmarks=None, pinch=None, minimap=None, detail=""):
    height, width = frame.shape[:2]
    color = STATUS_COLORS.get(status, (130, 130, 130))
    panel = frame[46:56 + 22 * len(lines)]
    panel[:] = (panel * 0.45).astype(panel.dtype)  # darken behind the text lines
    cv2.rectangle(frame, (0, 0), (width, 46), color, -1)
    cv2.putText(frame, f"{status} {detail}".strip(), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 70 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if landmarks is not None:
        def px(i):
            return int(landmarks[i].x * width), int(landmarks[i].y * height)
        if pinch is not None and pinch < AIM_RATIO:
            cv2.line(frame, px(4), px(8), STATUS_COLORS["CLICK READY"], 3)
        cv2.circle(frame, px(4), 6, (255, 255, 255), -1)
        cv2.circle(frame, px(12), 7, (230, 150, 40), -1)
        cv2.circle(frame, px(8), 9, (0, 220, 255), -1)

    if pinch is not None:  # thumb-index distance bar with the two thresholds
        x0, y0, w = width - 220, 62, 200
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + 12), (60, 60, 60), -1)
        fill = int(w * min(1.0, pinch / 0.8))
        cv2.rectangle(frame, (x0, y0), (x0 + fill, y0 + 12), color, -1)
        for mark in (PINCH_ENTER, AIM_RATIO):
            mx = x0 + int(w * mark / 0.8)
            cv2.line(frame, (mx, y0 - 3), (mx, y0 + 15), (255, 255, 255), 1)
        cv2.putText(frame, "pinch", (x0, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    if minimap is not None:  # preview-only virtual screen with the pointer
        (x, y), (sw, sh) = minimap
        mw, mh = 192, int(192 * sh / sw)
        x0, y0 = width - mw - 12, height - mh - 12
        cv2.rectangle(frame, (x0, y0), (x0 + mw, y0 + mh), (40, 40, 40), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + mw, y0 + mh), (200, 200, 200), 1)
        cv2.circle(frame, (x0 + int(x / sw * mw), y0 + int(y / sh * mh)), 4, color, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("hand_landmarker.task"))
    parser.add_argument("--control", action="store_true", help="Send input to the frontmost application")
    parser.add_argument("--scroll", action="store_true", help="Trackpad gestures: one finger to point, two to scroll")
    parser.add_argument("--pointer-speed", type=float, default=1.0,
                        help="Pointer sensitivity multiplier for --scroll (default 1.0)")
    parser.add_argument("--scroll-speed", type=float, default=1.0,
                        help="Scroll distance multiplier for --scroll (default 1.0)")
    parser.add_argument("--pointer", choices=("relative", "absolute"), default="relative",
                        help="relative: move like a trackpad (default); absolute: fingertip position maps to the screen")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Hand Landmarker model missing: {args.model}")
    if not (0.1 <= args.pointer_speed <= 10 and 0.1 <= args.scroll_speed <= 10):
        parser.error("--pointer-speed and --scroll-speed must be between 0.1 and 10")

    import cv2
    import mediapipe as mp

    pixel_scroll = args.control and args.scroll and sys.platform == "darwin"
    if pixel_scroll:
        import Quartz

    screen_size = (1920, 1080)  # virtual screen for the preview
    if args.control:
        import pyautogui

        pyautogui.PAUSE = 0
        screen_width, screen_height = pyautogui.size()
        screen_size = (screen_width, screen_height)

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

    scroll_base = 2400 if not args.control or pixel_scroll else 50
    controller = TrackpadController(
        PointerMapper(screen_size, args.pointer, args.pointer_speed),
        TrackpadScroll(scroll_base * args.scroll_speed),
    )
    emitter = None
    if pixel_scroll:
        def post_scroll(pixels):
            event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, pixels)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        emitter = ScrollEmitter(post_scroll)
    scroll_remainder = 0.0
    scroll_total = 0.0
    scroll_direction, scroll_shown_at = "", 0.0
    fps = None
    previous_time = None
    no_hand_since = None
    hint_printed = False

    try:
        if not camera.isOpened():
            raise SystemExit("Camera unavailable. Check camera permissions and --camera.")
        print(f"Camera {args.camera} opened. Model: {args.model.resolve()}", flush=True)
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("Could not read a webcam frame.")
                frame = cv2.flip(frame, 1)
                dark = frame.mean() < 8  # all-black frames: no camera permission or wrong camera
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic()
                if previous_time is not None and now > previous_time:
                    rate = 1.0 / (now - previous_time)
                    fps = rate if fps is None else fps + 0.1 * (rate - fps)
                previous_time = now
                timestamp = max(timestamp + 1, int(now * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, timestamp)
                gesture = "missing"
                height, width = frame.shape[:2]
                hand = result.hand_landmarks[0] if result.hand_world_landmarks else None
                if hand is not None or no_hand_since is None:
                    no_hand_since = None if hand is not None else now
                pinch = None
                if hand is not None:
                    world = result.hand_world_landmarks[0]
                    trackpad_gate = controller.gate
                    gesture = classify(world, trackpad=args.scroll,
                                       scrolling=trackpad_gate.mode == "scroll",
                                       pinched=trackpad_gate.candidate == "pinch")
                    tip = hand[8]
                    if args.scroll:
                        pinch = pinch_ratio([(p.x, p.y, p.z) for p in world])

                if args.scroll:
                    controller.pointer.aspect = height / width
                    tip_xy = scroll_height = current = None
                    if hand is not None:
                        tip_xy = (tip.x, tip.y)
                        scroll_height = (tip.y + hand[12].y) / 2
                    if args.control and controller.pointer.anchor is None and gesture == "point":
                        current = pyautogui.position()
                    action, move_to, scroll = controller.update(now, gesture, tip_xy, scroll_height, current)
                    if controller.gate.mode != "scroll" and emitter:
                        emitter.clear()  # posture released or hand lost: stop right away

                    if action:
                        last_action = action
                        print(f"{now:.2f} {action}", flush=True)
                        if args.control:
                            pyautogui.click()
                    if move_to and args.control:
                        pyautogui.moveTo(*move_to)
                    if scroll:
                        scroll_total += scroll
                        last_action = f"scroll {'up' if scroll_total > 0 else 'down'} {abs(scroll_total):.0f}"
                        if emitter:
                            emitter.add(scroll)
                        elif args.control:
                            scroll_remainder += scroll
                            clicks = int(scroll_remainder)
                            scroll_remainder -= clicks
                            if clicks:
                                pyautogui.scroll(clicks)
                    if controller.gate.mode != "scroll":
                        scroll_total = scroll_remainder = 0.0

                    status = controller.status
                    if scroll:
                        scroll_direction, scroll_shown_at = ("UP" if scroll > 0 else "DOWN"), now
                    detail = ""
                    if status == "SCROLL":
                        if now - scroll_shown_at < 0.2:
                            detail = scroll_direction
                        else:
                            status = "HOLD"
                    mode = "DOCUMENT" if args.control else "PREVIEW DOCUMENT"
                    lines = [
                        f"{mode} | pose: {gesture} | last: {last_action}",
                        f"pointer x{controller.pointer.speed:.2f} ({args.pointer}) [ ]  |  "
                        f"scroll x{controller.scroller.pixels_per_height / scroll_base:.2f} - =",
                        f"FPS {fps:.0f}" if fps else "FPS -",
                    ]
                    minimap = None if args.control else (controller.pointer.position, screen_size)
                    draw_overlay(cv2, frame, status, lines, hand, pinch, minimap, detail)
                else:
                    action = gate.update(gesture, now)
                    if action:
                        last_action = action
                        print(f"{now:.2f} {action}", flush=True)
                        if args.control and action in keys:
                            pyautogui.press(keys[action])

                    if gesture == "point" and gate.active:
                        target = (tip.x, tip.y)
                        if pointer is None:
                            pointer = target
                        else:
                            pointer = tuple(old + 0.25 * (new - old) for old, new in zip(pointer, target))
                        if args.control:
                            x, y = (min(0.99, max(0.01, (v - 0.15) / 0.70)) for v in pointer)
                            pyautogui.moveTo(round(x * (screen_width - 1)), round(y * (screen_height - 1)))
                    else:
                        pointer = None

                    mode = "SLIDES" if args.control else "PREVIEW SLIDES"
                    status = "NO HAND" if gesture == "missing" else ("ACTIVE" if gate.active else "PAUSED")
                    lines = [f"{mode} | {gesture} | Last: {last_action}", f"FPS {fps:.0f}" if fps else "FPS -"]
                    draw_overlay(cv2, frame, status, lines, hand)

                hint = None
                if dark:
                    hint = "Camera image is black: check camera permission or try --camera 1"
                elif no_hand_since is not None and now - no_hand_since > 3:
                    hint = "No hand found: show your whole hand 30-80 cm from the camera in good light"
                if hint:
                    cv2.putText(frame, hint, (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                    cv2.putText(frame, hint, (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 255), 1)
                    if not hint_printed:
                        print(hint, flush=True)
                        hint_printed = True
                cv2.imshow("Gesture Presenter (Esc to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if args.scroll and key in (ord("["), ord("]")):
                    factor = 1.15 if key == ord("]") else 1 / 1.15
                    controller.pointer.speed = min(10.0, max(0.1, controller.pointer.speed * factor))
                if args.scroll and key in (ord("-"), ord("=")):
                    factor = 1.15 if key == ord("=") else 1 / 1.15
                    scroller = controller.scroller
                    scroller.pixels_per_height = min(10 * scroll_base, max(
                        0.1 * scroll_base, scroller.pixels_per_height * factor))
    finally:
        if emitter:
            emitter.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
