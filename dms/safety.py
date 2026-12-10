"""Look-away rules, optional YOLO objects, and camera-frame annotations."""
import math
import statistics
from collections import deque
import cv2
import numpy as np


# LOCAL FIX: eyes-only look away. MediaPipe's face model also gives the iris centres
# (points 468 and 473). Each eye: (corner, corner, iris centre).
GAZE_EYES = ((33, 133, 468), (362, 263, 473))
EYE_BALL = 0.4   # eyeball radius / eye width (about 12 mm / 30 mm): turns iris shift into degrees


def eye_gaze(face):
    """Rough eye angles (side, down) in degrees, from the iris position inside the eye.

    The eye corners sit near the eyeball's centre, so this is where the eyes point relative
    to the camera (head turn included), not relative to the head.
    side > 0 = irises toward the image right, down > 0 = irises lowered. NaN if unknown.
    """
    pts = face.points
    blink = (face.blendshapes.get("eyeBlinkLeft", 0.0) + face.blendshapes.get("eyeBlinkRight", 0.0)) / 2
    if len(pts) < 478 or blink > 0.5:       # no iris points, or eyes (half) closed: iris is a guess
        return math.nan, math.nan
    sides, downs = [], []
    for a, b, iris in GAZE_EYES:
        p, q = (pts[a], pts[b]) if pts[a][0] <= pts[b][0] else (pts[b], pts[a])
        axis = q - p
        width = float(np.linalg.norm(axis))
        if width < 1e-6:
            return math.nan, math.nan
        u = axis / width                      # along the eye (left -> right in the image)
        n = np.array([-u[1], u[0]])           # across the eye (down in the image)
        d = pts[iris] - (p + q) / 2           # iris centre vs. eye centre (head roll removed)
        sides.append(float(d @ u) / width)
        downs.append(float(d @ n) / width)
    to_deg = lambda r: math.degrees(math.asin(max(-1.0, min(1.0, r / EYE_BALL))))
    return to_deg(sum(sides) / 2), to_deg(sum(downs) / 2)


class LookAwayMonitor:
    """Classify head direction from the yaw/pitch already calculated by FaceTracker.
    LOCAL FIX: + eye direction from the irises: eyes away with the head forward alerts,
    and a turned head with the eyes still on the road does not."""

    def __init__(self, cfg, alert_after_s, warmup_s=10.0):
        self.cfg = cfg
        self.alert_after_s = alert_after_s
        self._away_since = None
        self._last_away = None       # time of the last "away" frame (for the grace)
        self._last_dir = "Forward"   # last away direction, kept during the grace
        self.warmup_s = warmup_s
        self._t0 = None
        self._warm_gaze = []         # (side, down) while looking forward in the warm-up
        self.neutral_gaze = None     # the driver's own forward eye position
        self._recent = deque(maxlen=3)   # last 3 gaze readings (median removes iris jitter, 1-frame lag)
        self.gaze = (math.nan, math.nan)  # last smoothed gaze vs. neutral, shown on screen

    def _eyes(self, face, now, head_ok):
        """Smoothed eye angles (side, down) vs. the driver's forward gaze, or None
        (still in the warm-up, or eyes closed: then the iris position is a guess)."""
        side, down = eye_gaze(face)
        ok = math.isfinite(side) and math.isfinite(down)
        if self._t0 is None:
            self._t0 = now
        if self.neutral_gaze is None:
            if ok and head_ok:           # learn the forward gaze with the head in its normal range
                self._warm_gaze.append((side, down))
            if now - self._t0 >= self.warmup_s:
                if len(self._warm_gaze) >= 10:
                    sides, downs = zip(*self._warm_gaze)
                    self.neutral_gaze = (statistics.median(sides), statistics.median(downs))
                else:
                    self.neutral_gaze = (0.0, 0.0)
                self._warm_gaze = []
            return None
        if not ok:
            self._recent.clear()
            return None
        # LOCAL FIX: the eyelid covers part of the iris when looking up or down, which pulls the
        # tracked iris centre back to the middle (eyes rolled far up read only about -9 deg).
        # Scale the up/down reading so it matches the real eye movement.
        self._recent.append((side - self.neutral_gaze[0],
                             (down - self.neutral_gaze[1]) * self.cfg.gaze_vertical_gain))
        side = statistics.median(s for s, _ in self._recent)
        down = statistics.median(d for _, d in self._recent)
        self.gaze = (side, down)
        return side, down

    def _direction(self, face, now):
        c = self.cfg
        yaw, pitch = face.yaw, face.pitch
        head_ok = abs(yaw) <= c.yaw_limit_deg and -c.pitch_up_deg <= pitch <= c.pitch_down_deg
        eyes = self._eyes(face, now, head_ok)
        if not head_ok:
            # LOCAL FIX: the iris position inside the eye shows where the eyes point relative to
            # the CAMERA, head turn already included (eyes on the road with the head tilted up
            # read about the same as sitting normally). So while the eyes can be read, they decide
            # where the driver looks; a turned head with the eyes still on the road is not away.
            if (eyes is not None and abs(yaw) <= c.gaze_max_head_deg
                    and abs(pitch) <= c.gaze_max_head_deg):
                side, down = eyes
                if abs(side) <= c.yaw_limit_deg and -c.pitch_up_deg <= down <= c.pitch_down_deg:
                    return "Forward"
            if abs(yaw) > c.yaw_limit_deg:
                return "Looking right" if yaw > 0 else "Looking left"
            return "Looking down" if pitch > c.pitch_down_deg else "Looking up"
        if eyes is None:
            return "Forward"             # warm-up, or eyes closed (the drowsiness rule's job)
        side, down = eyes
        if abs(side) > c.gaze_side_deg:
            # camera image is not mirrored: irises toward image left = toward the driver's right
            return "Eyes right" if side < 0 else "Eyes left"
        if down > c.gaze_down_deg:
            return "Eyes down"
        if down < -c.gaze_up_deg:
            return "Eyes up"
        return "Forward"

    def update(self, face, now):
        # LOCAL FIX: a lost face counts as looking away (a hard head turn loses the face),
        # so it beeps after alert_after_s instead of silently resetting the timer.
        self.gaze = (math.nan, math.nan)
        if face is None:
            direction = "No face"
        elif not math.isfinite(face.yaw) or not math.isfinite(face.pitch):
            direction = "Forward"    # face found but pose unknown (rare): do not count as away
        else:
            direction = self._direction(face, now)   # LOCAL FIX: head + eyes
        if face is None:
            self._recent.clear()     # old eye readings must not carry over a lost face
        if direction == "Forward":
            # LOCAL FIX: a short return to Forward (head flickering near a limit) keeps the count.
            # LOCAL FIX: the grace keeps only the COUNT; the alarm itself stops at once
            # (it used to beep on for 0.5 s after the driver looked back).
            if self._away_since is not None and now - self._last_away < self.cfg.look_away_grace_s:
                return self._last_dir, now - self._away_since, False
            self._away_since = None
            return direction, 0.0, False
        if self._away_since is None:
            self._away_since = now
        self._last_away, self._last_dir = now, direction
        elapsed = max(0.0, now - self._away_since)
        return direction, elapsed, elapsed >= self.alert_after_s


class ObjectDetector:
    """Optional COCO-pretrained YOLO: object presence and face proximity only."""

    FOOD = {"apple", "banana", "orange", "sandwich", "hot dog", "pizza", "donut", "cake"}
    DRINK = {"cup", "bottle", "wine glass"}   # LOCAL FIX: drinking (COCO classes)

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.pose_model = None
        self.last_boxes = []
        self.last_hand_near = False
        self.last_infer = 0.0
        try:
            from ultralytics import YOLO
            model_path = cfg.model_path
            # A missing repo-local weight can be fetched by Ultralytics using its filename.
            self.model = YOLO(model_path if __import__("pathlib").Path(model_path).exists()
                              else __import__("pathlib").Path(model_path).name)
            print(f"[dms] object detector ready: {model_path}", flush=True)
        except Exception as exc:
            self.model = None
            print(f"[dms] phone/food detection disabled: {exc}. Install ultralytics and provide YOLO weights.", flush=True)
        if self.model is not None:
            try:
                pose_path = cfg.pose_model_path
                self.pose_model = YOLO(pose_path if __import__("pathlib").Path(pose_path).exists()
                                       else __import__("pathlib").Path(pose_path).name)
                print(f"[dms] wrist pose detector ready: {pose_path}", flush=True)
            except Exception as exc:
                self.pose_model = None
                print(f"[dms] eating behavior heuristic disabled; pose weights unavailable: {exc}", flush=True)

    @staticmethod
    def _near_face(box, face_box, scale):
        if face_box is None:
            return False
        x1, y1, x2, y2 = face_box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half_w, half_h = (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
        bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return cx - half_w <= bx <= cx + half_w and cy - half_h <= by <= cy + half_h

    def update(self, frame, face_box, now):
        if self.model is None:
            self.last_boxes = []
            self.last_hand_near = False
            return False, False, False, False
        # Reduce CPU cost. Keep the last boxes between inferences.
        # Both YOLO models block the camera loop (~70 ms each on CPU at full size), so run
        # them less often (infer_every_s, was 0.25) and on a smaller image (imgsz).
        if now - self.last_infer >= self.cfg.infer_every_s:
            self.last_infer = now
            boxes = []
            try:
                wrists = self._wrists(frame, face_box)
                result = self.model.predict(frame, conf=self.cfg.min_score, imgsz=self.cfg.imgsz,
                                            verbose=False)[0]
                names = result.names
                for item in result.boxes:
                    cls_id = int(item.cls[0])
                    name = str(names[cls_id]).lower()
                    if name != "cell phone" and name not in self.FOOD and name not in self.DRINK:
                        continue
                    xyxy = tuple(int(v) for v in item.xyxy[0].tolist())
                    confidence = float(item.conf[0])
                    near = self._near_face(xyxy, face_box, self.cfg.near_face_scale)
                    # LOCAL FIX: agreed rule is "near face OR hand". A phone held in the hand for
                    # texting is below the face, so the face-only check never counted it.
                    if name == "cell phone" and not near:
                        near = self._near_hand(xyxy, wrists, self.cfg.near_face_scale)
                    boxes.append((xyxy, name, confidence, near))
                self.last_boxes = boxes
                self.last_hand_near = self._wrist_at_mouth(wrists, face_box)
            except Exception as exc:
                print(f"[dms] object inference failed: {exc}", flush=True)
                self.last_boxes = []
                self.last_hand_near = False
        phone = any(n == "cell phone" and near for _, n, _, near in self.last_boxes)
        food = any(n in self.FOOD and near for _, n, _, near in self.last_boxes)
        drink = any(n in self.DRINK and near for _, n, _, near in self.last_boxes)
        return phone, food, drink, self.last_hand_near

    def _wrists(self, frame, face_box):
        """LOCAL FIX: the driver's wrist points from the pose model, used both for "hand at the
        mouth" (eating/drinking) and "phone in the hand". Works even when the face is hidden."""
        if self.pose_model is None:
            return []
        result = self.pose_model.predict(frame, conf=self.cfg.min_score, imgsz=self.cfg.imgsz,
                                         verbose=False)[0]
        if result.keypoints is None or result.boxes is None:
            return []
        people = list(zip(result.boxes.xyxy, result.keypoints.xy))
        if face_box is not None:      # keep the person whose body contains the face, if any
            cx, cy = (face_box[0] + face_box[2]) / 2, (face_box[1] + face_box[3]) / 2
            mine = [(b, k) for b, k in people
                    if float(b[0]) <= cx <= float(b[2]) and float(b[1]) <= cy <= float(b[3])]
            people = mine or people
        wrists = []
        for _box, keypoints in people:
            # COCO pose points 9 and 10 are left and right wrists; (0, 0) = not seen.
            for wrist in keypoints[[9, 10]]:
                wx, wy = (float(v) for v in wrist.tolist())
                if wx > 0 and wy > 0:
                    wrists.append((wx, wy))
        return wrists

    @staticmethod
    def _near_hand(box, wrists, scale):
        """A wrist inside the object box grown by `scale` (the hand holds the object)."""
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half_w, half_h = (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
        return any(cx - half_w <= wx <= cx + half_w and cy - half_h <= wy <= cy + half_h
                   for wx, wy in wrists)

    @staticmethod
    def _wrist_at_mouth(wrists, face_box):
        """Same rule as before: a wrist in the lower half of the face box (mouth area)."""
        if face_box is None:
            return False
        x1, y1, x2, y2 = face_box
        mouth_y = y1 + 0.55 * (y2 - y1)
        return any(x1 - 20 <= wx <= x2 + 20 and mouth_y <= wy <= y2 + 10 for wx, wy in wrists)

    def draw(self, frame):
        for (x1, y1, x2, y2), name, confidence, near in self.last_boxes:
            color = ((0, 165, 255) if name == "cell phone"
                     else (255, 120, 60) if name in self.DRINK else (255, 180, 0))
            # LOCAL FIX: thick box = counted (near face or hand); thin box = seen but ignored
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if near else 1)
            cv2.putText(frame, f"{name} {confidence:.2f}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def face_box(face, width, height):
    if face is None or len(face.points) == 0:
        return None
    x1, y1 = np.floor(face.points.min(axis=0)).astype(int)
    x2, y2 = np.ceil(face.points.max(axis=0)).astype(int)
    return max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)


def draw_overlay(frame, face, state, details, objects, feature_status="", bar=True):
    """Draw the face box, object boxes, and readable state text in place.

    LOCAL FIX: bar=False leaves out the text bar (the app shows it as sharp page text)."""
    h, w = frame.shape[:2]
    box = face_box(face, w, h)
    if face is not None and box:
        # LOCAL FIX: no green face-mesh dots (user preference; they cost ~1 ms per frame)
        cv2.rectangle(frame, box[:2], box[2:], (0, 220, 0), 2)
    objects.draw(frame)
    if not bar:
        return frame
    color = (0, 220, 0) if state in ("NORMAL", "CALIBRATING") else (0, 0, 255)
    cv2.rectangle(frame, (0, 0), (w, 88), (18, 18, 18), -1)
    cv2.putText(frame, state, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    cv2.putText(frame, details, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    if feature_status:
        cv2.putText(frame, feature_status, (12, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (180, 210, 220), 1, cv2.LINE_AA)
    return frame
