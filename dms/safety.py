"""Look-away rules, optional YOLO objects, and camera-frame annotations."""
import math
import cv2
import numpy as np


class LookAwayMonitor:
    """Classify head direction from the yaw/pitch already calculated by FaceTracker."""

    def __init__(self, cfg, alert_after_s):
        self.cfg = cfg
        self.alert_after_s = alert_after_s
        self._away_since = None

    def update(self, face, now):
        if face is None or not math.isfinite(face.yaw) or not math.isfinite(face.pitch):
            self._away_since = None
            return "No face", 0.0, False
        if abs(face.yaw) > self.cfg.yaw_limit_deg:
            direction = "Looking right" if face.yaw > 0 else "Looking left"
        elif face.pitch > self.cfg.pitch_down_deg:
            direction = "Looking down"
        elif face.pitch < -self.cfg.pitch_up_deg:
            direction = "Looking up"
        else:
            direction = "Forward"
        if direction == "Forward":
            self._away_since = None
            return direction, 0.0, False
        if self._away_since is None:
            self._away_since = now
        elapsed = max(0.0, now - self._away_since)
        return direction, elapsed, elapsed >= self.alert_after_s


class ObjectDetector:
    """Optional COCO-pretrained YOLO: object presence and face proximity only."""

    FOOD = {"apple", "banana", "orange", "sandwich", "hot dog", "pizza", "donut", "cake"}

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
            return False, False, False
        # Reduce CPU cost. Keep the last boxes briefly between inferences.
        if now - self.last_infer >= 0.25:
            self.last_infer = now
            boxes = []
            try:
                result = self.model.predict(frame, conf=self.cfg.min_score, verbose=False)[0]
                names = result.names
                for item in result.boxes:
                    cls_id = int(item.cls[0])
                    name = str(names[cls_id]).lower()
                    if name != "cell phone" and name not in self.FOOD:
                        continue
                    xyxy = tuple(int(v) for v in item.xyxy[0].tolist())
                    confidence = float(item.conf[0])
                    boxes.append((xyxy, name, confidence,
                                  self._near_face(xyxy, face_box, self.cfg.near_face_scale)))
                self.last_boxes = boxes
                self.last_hand_near = self._hand_near_face(frame, face_box)
            except Exception as exc:
                print(f"[dms] object inference failed: {exc}", flush=True)
                self.last_boxes = []
                self.last_hand_near = False
        phone = any(n == "cell phone" and near for _, n, _, near in self.last_boxes)
        food = any(n in self.FOOD and near for _, n, _, near in self.last_boxes)
        return phone, food, self.last_hand_near

    def _hand_near_face(self, frame, face_box):
        if self.pose_model is None or face_box is None:
            return False
        result = self.pose_model.predict(frame, conf=self.cfg.min_score, verbose=False)[0]
        if result.keypoints is None or result.boxes is None:
            return False
        x1, y1, x2, y2 = face_box
        cx, cy = (x1+x2)/2, (y1+y2)/2
        for person, keypoints in zip(result.boxes.xyxy, result.keypoints.xy):
            px1, py1, px2, py2 = (float(v) for v in person.tolist())
            if not (px1 <= cx <= px2 and py1 <= cy <= py2):
                continue
            # COCO pose points 9 and 10 are left and right wrists.
            for wrist in keypoints[[9, 10]]:
                wx, wy = (float(v) for v in wrist.tolist())
                mouth_y = y1 + 0.55 * (y2-y1)
                if wx > 0 and wy > 0 and x1-20 <= wx <= x2+20 and mouth_y <= wy <= y2+10:
                    return True
        return False

    def draw(self, frame):
        for (x1, y1, x2, y2), name, confidence, _near in self.last_boxes:
            color = (0, 165, 255) if name == "cell phone" else (255, 180, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{name} {confidence:.2f}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def face_box(face, width, height):
    if face is None or len(face.points) == 0:
        return None
    x1, y1 = np.floor(face.points.min(axis=0)).astype(int)
    x2, y2 = np.ceil(face.points.max(axis=0)).astype(int)
    return max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)


def draw_overlay(frame, face, state, details, objects, feature_status=""):
    """Draw face mesh dots, boxes, and readable state text in place."""
    h, w = frame.shape[:2]
    box = face_box(face, w, h)
    if face is not None and box:
        for x, y in face.points[::2].astype(int):
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(frame, (x, y), 1, (0, 220, 0), -1, cv2.LINE_AA)
        cv2.rectangle(frame, box[:2], box[2:], (0, 220, 0), 2)
    objects.draw(frame)
    color = (0, 220, 0) if state in ("NORMAL", "CALIBRATING") else (0, 0, 255)
    cv2.rectangle(frame, (0, 0), (w, 88), (18, 18, 18), -1)
    cv2.putText(frame, state, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    cv2.putText(frame, details, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    if feature_status:
        cv2.putText(frame, feature_status, (12, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (180, 210, 220), 1, cv2.LINE_AA)
    return frame
