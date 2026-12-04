"""Simulated checks for the document (trackpad) mode. No camera or OS input needed.

Run: python -m unittest test_presenter -v
"""

import random
import time
import unittest

from presenter import (
    PointerMapper, ScrollEmitter, TrackpadController, TrackpadGate, TrackpadScroll,
)

SCREEN = (1440, 900)


def make_controller(scroll_scale=1800, mode="relative"):
    pointer = PointerMapper(SCREEN, mode)
    pointer.aspect = 720 / 1280
    return TrackpadController(pointer, TrackpadScroll(scroll_scale))


def run(controller, frames, fps=30, start=100.0):
    """frames: list of (gesture, tip, height). Returns clicks, moves, scroll total, scroll per frame."""
    clicks, moves, scrolls = 0, [], []
    for i, (gesture, tip, height) in enumerate(frames):
        now = start + i / fps
        action, move_to, scroll = controller.update(now, gesture, tip, height)
        clicks += action == "click"
        if move_to:
            moves.append((i, move_to))
        scrolls.append(scroll)
    return clicks, moves, sum(scrolls), scrolls


def hold(gesture, seconds, fps=30, tip=(0.5, 0.5), height=0.5):
    return [(gesture, tip, height)] * round(seconds * fps)


def sweep(gesture, seconds, start, end, fps=30, tip_start=(0.5, 0.5), tip_end=None):
    n = round(seconds * fps)
    tip_end = tip_end or tip_start
    out = []
    for i in range(1, n + 1):
        t = i / n
        k = t * t * (3 - 2 * t)
        tip = tuple(a + k * (b - a) for a, b in zip(tip_start, tip_end))
        out.append((gesture, tip, start + k * (end - start)))
    return out


class ClickTests(unittest.TestCase):
    def test_holding_pinch_clicks_once(self):
        c = make_controller()
        frames = hold("point", 0.5) + hold("aim", 0.1) + hold("pinch", 1.5)
        clicks, _, _, _ = run(c, frames)
        self.assertEqual(clicks, 1)

    def test_release_and_pinch_again_clicks_again(self):
        c = make_controller()
        frames = (hold("point", 0.5) + hold("pinch", 0.3) + hold("aim", 0.15)
                  + hold("pinch", 0.3) + hold("point", 0.2) + hold("pinch", 0.3))
        clicks, _, _, _ = run(c, frames)
        self.assertEqual(clicks, 3)

    def test_flickering_pinch_reading_does_not_double_click(self):
        c = make_controller()
        frames = hold("point", 0.5) + [("pinch" if i % 2 else "aim", (0.5, 0.5), 0.5) for i in range(30)]
        clicks, _, _, _ = run(c, frames, fps=30)
        self.assertEqual(clicks, 1)

    def test_pointer_frozen_while_preparing_click(self):
        c = make_controller()
        frames = sweep("point", 0.5, 0.5, 0.5, tip_start=(0.4, 0.5), tip_end=(0.5, 0.5))
        moving_tip = sweep("aim", 0.2, 0.5, 0.5, tip_start=(0.5, 0.5), tip_end=(0.53, 0.55))
        pinch = sweep("pinch", 0.3, 0.5, 0.5, tip_start=(0.53, 0.55), tip_end=(0.55, 0.58))
        start = len(frames)
        _, moves, _, _ = run(c, frames + moving_tip + pinch)
        self.assertFalse([m for m in moves if m[0] >= start])

    def test_no_click_without_pointer_mode(self):
        c = make_controller()
        clicks, _, _, _ = run(c, hold("pinch", 1.0))
        self.assertEqual(clicks, 0)
        c = make_controller()
        clicks, _, _, _ = run(c, hold("scroll", 0.5) + hold("pinch", 1.0))
        self.assertEqual(clicks, 0)


class PointerTests(unittest.TestCase):
    def test_first_pointer_frame_does_not_jump(self):
        c = make_controller()
        c.pointer.position = (100, 100)
        _, moves, _, _ = run(c, hold("point", 0.5, tip=(0.9, 0.9)))
        self.assertFalse(moves)

    def test_still_hand_with_jitter_barely_moves(self):
        rng = random.Random(1)
        c = make_controller()
        frames = [("point", (0.5 + rng.gauss(0, 0.0015), 0.5 + rng.gauss(0, 0.0015)), 0.5) for _ in range(90)]
        run(c, hold("point", 0.2))
        start = c.pointer.position
        run(c, frames, start=200.0)
        drift = max(abs(a - b) for a, b in zip(c.pointer.position, start))
        self.assertLess(drift, 6)  # pixels, with about 2 camera pixels of noise

    def test_slow_motion_is_finer_than_fast_motion(self):
        distances = []
        for seconds in (2.0, 0.25):
            c = make_controller()
            run(c, hold("point", 0.2, tip=(0.4, 0.5)))
            start = c.pointer.position[0]
            run(c, sweep("point", seconds, 0.5, 0.5, tip_start=(0.4, 0.5), tip_end=(0.5, 0.5))
                + hold("point", 0.3, tip=(0.5, 0.5)), start=200.0)
            distances.append(c.pointer.position[0] - start)
        slow, fast = distances
        self.assertGreater(slow, 0)
        self.assertGreater(fast, 1.5 * slow)

    def test_pointer_distance_similar_across_fps(self):
        results = []
        for fps in (15, 30, 60):
            c = make_controller()
            frames = (hold("point", 0.3, fps, tip=(0.4, 0.5))
                      + sweep("point", 0.6, 0.5, 0.5, fps, (0.4, 0.5), (0.55, 0.45))
                      + hold("point", 0.5, fps, tip=(0.55, 0.45)))
            run(c, frames, fps)
            results.append(c.pointer.position[0])
        spread = (max(results) - min(results)) / (sum(results) / 3 - SCREEN[0] / 2)
        self.assertLess(spread, 0.15)

    def test_switch_from_scroll_to_pointer_has_no_jump(self):
        c = make_controller()
        run(c, hold("point", 0.3, tip=(0.5, 0.3)))
        before = c.pointer.position
        frames = sweep("scroll", 0.8, 0.3, 0.7, tip_start=(0.5, 0.3), tip_end=(0.5, 0.7))
        frames += hold("point", 0.5, tip=(0.5, 0.7), height=0.7)
        _, moves, _, _ = run(c, frames, start=200.0)
        for _, (x, y) in moves:
            self.assertLess(abs(y - before[1]), 3)

    def test_short_middle_finger_dropout_keeps_pointer_still(self):
        c = make_controller()
        frames = sweep("scroll", 0.5, 0.5, 0.4, tip_start=(0.5, 0.5), tip_end=(0.5, 0.4))
        dropout = [("point", (0.5 + 0.01 * i, 0.4), 0.4) for i in range(4)]  # ~0.13 s
        frames += dropout + sweep("scroll", 0.5, 0.4, 0.3, tip_start=(0.54, 0.4), tip_end=(0.54, 0.3))
        _, moves, total, _ = run(c, frames)
        self.assertFalse(moves)
        self.assertEqual(c.gate.mode, "scroll")
        self.assertGreater(total, 0)

    def test_hand_lost_and_back_elsewhere_does_not_jump(self):
        c = make_controller()
        run(c, hold("point", 0.3, tip=(0.3, 0.3)))
        before = c.pointer.position
        frames = hold("missing", 0.6, tip=None, height=None) + hold("point", 0.5, tip=(0.8, 0.8), height=0.8)
        _, moves, _, _ = run(c, frames, start=200.0)
        self.assertFalse(moves)
        self.assertEqual(c.pointer.position, before)


class ScrollTests(unittest.TestCase):
    def test_keeps_scrolling_while_hand_held_above(self):
        c = make_controller()
        frames = hold("scroll", 0.3) + sweep("scroll", 0.3, 0.5, 0.35) + hold("scroll", 2.0, height=0.35)
        _, _, _, scrolls = run(c, frames)
        late = scrolls[-30:]  # the last second, hand held still above the center
        self.assertTrue(all(s > 0 for s in late))
        per_second = (0.15 - TrackpadScroll.DEADZONE) * TrackpadScroll.RATE * 1800
        self.assertAlmostEqual(sum(late), per_second, delta=0.05 * per_second)

    def test_further_is_faster(self):
        speeds = []
        for height in (0.42, 0.3):
            c = make_controller()
            _, _, _, scrolls = run(c, hold("scroll", 0.3) + sweep("scroll", 0.2, 0.5, height)
                                   + hold("scroll", 1.0, height=height))
            speeds.append(sum(scrolls[-15:]))
        self.assertGreater(speeds[1], 2 * speeds[0])

    def test_speed_similar_across_fps(self):
        totals = []
        for fps in (15, 30, 60):
            c = make_controller()
            frames = (hold("scroll", 0.3, fps) + sweep("scroll", 0.3, 0.5, 0.35, fps)
                      + hold("scroll", 1.5, fps, height=0.35))
            _, _, total, _ = run(c, frames, fps)
            totals.append(total)
        self.assertLess((max(totals) - min(totals)) / max(totals), 0.08)

    def test_direction(self):
        c = make_controller()
        _, _, up, _ = run(c, hold("scroll", 0.3) + sweep("scroll", 0.4, 0.5, 0.3) + hold("scroll", 0.3, height=0.3))
        c = make_controller()
        _, _, down, _ = run(c, hold("scroll", 0.3) + sweep("scroll", 0.4, 0.5, 0.7) + hold("scroll", 0.3, height=0.7))
        self.assertGreater(up, 0)   # hand up -> scroll up (positive)
        self.assertLess(down, 0)

    def test_tremor_near_center_does_not_scroll(self):
        rng = random.Random(2)
        c = make_controller()
        frames = [("scroll", (0.5, 0.5), 0.5 + rng.uniform(-0.02, 0.02)) for _ in range(150)]
        _, _, _, scrolls = run(c, frames)
        self.assertEqual(sum(abs(s) for s in scrolls), 0)

    def test_back_to_center_stops(self):
        c = make_controller()
        frames = hold("scroll", 0.3) + sweep("scroll", 0.3, 0.5, 0.35) + hold("scroll", 0.5, height=0.35)
        frames += sweep("scroll", 0.3, 0.35, 0.5) + hold("scroll", 1.0, height=0.5)
        _, _, _, scrolls = run(c, frames)
        self.assertEqual(sum(abs(s) for s in scrolls[-20:]), 0)

    def test_stops_when_pose_released(self):
        c = make_controller()
        frames = hold("scroll", 0.3) + sweep("scroll", 0.3, 0.5, 0.35) + hold("scroll", 0.3, height=0.35)
        frames += [("neutral", (0.5, 0.5), 0.35) for _ in range(30)]
        _, _, _, scrolls = run(c, frames)
        self.assertEqual(sum(abs(s) for s in scrolls[-24:]), 0)

    def test_hand_lost_mid_scroll_then_back(self):
        c = make_controller()
        frames = hold("scroll", 0.3) + sweep("scroll", 0.3, 0.5, 0.4)
        frames += hold("missing", 0.5, tip=None, height=None)
        start = len(frames)
        frames += hold("scroll", 0.6, height=0.8)  # comes back much lower: that is the new center
        _, _, _, scrolls = run(c, frames)
        self.assertEqual(sum(abs(s) for s in scrolls[start:]), 0)

    def test_old_call_signature_still_works(self):
        scroll = TrackpadScroll(1800)
        self.assertEqual(scroll.update(0.5), 0)
        self.assertEqual(scroll.update(None), 0)


class EmitterTests(unittest.TestCase):
    def test_spreads_pixels_without_losing_any(self):
        sent = []
        emitter = ScrollEmitter(sent.append)
        try:
            emitter.add(300.4)
            emitter.add(-0.4)
            time.sleep(0.5)
        finally:
            emitter.close()
        self.assertEqual(sum(sent), 300)
        self.assertGreater(len(sent), 5)
        self.assertLess(max(sent), 300)

    def test_clear_stops_output(self):
        sent = []
        emitter = ScrollEmitter(sent.append)
        try:
            emitter.add(5000)
            time.sleep(0.03)
            emitter.clear()
            count = sum(sent)
            time.sleep(0.2)
        finally:
            emitter.close()
        self.assertLess(sum(sent) - count, 200)  # at most one in-flight step
        self.assertLess(sum(sent), 5000)


class GateTests(unittest.TestCase):
    def test_status_labels(self):
        g = TrackpadGate()
        self.assertEqual(g.status, "NO HAND")
        g.update("point", 0.0)
        self.assertEqual(g.status, "WAIT")
        g.update("point", 0.2)
        self.assertEqual(g.status, "POINTER")
        g.update("aim", 0.25)
        self.assertEqual(g.status, "CLICK READY")
        g.update("pinch", 0.3)
        g.update("pinch", 0.4)
        self.assertEqual(g.status, "CLICKED")
        g.update("scroll", 0.5)
        g.update("scroll", 0.7)
        self.assertEqual(g.status, "SCROLL")
        g.update("missing", 0.8)
        self.assertEqual(g.status, "NO HAND")

    def test_mode_switch_delays(self):
        g = TrackpadGate()
        g.update("scroll", 0.0)
        self.assertEqual(g.update("scroll", 0.11), "scroll")
        self.assertIsNone(g.update("point", 0.2))
        self.assertIsNone(g.update("point", 0.34))
        self.assertEqual(g.update("point", 0.36), "point")


if __name__ == "__main__":
    unittest.main()
