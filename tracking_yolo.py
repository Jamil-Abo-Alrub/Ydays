"""
Person tracker for drone-follow.

Detects people with YOLOv8n, assigns stable IDs via ByteTrack, locks on to the
first detected person, and reports the normalized offset of that person from
the frame center (the value a drone PID controller would consume).

Controls:
    q  quit
    r  release lock (next detected person becomes the new target)
"""

import sys
import time
import cv2
from ultralytics import YOLO

CAMERA_INDEX = 1
MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.4
PERSON_CLASS_ID = 0  # COCO "person"
LOST_TIMEOUT_S = 1.5  # release lock if target ID hasn't been seen for this long


def main() -> int:
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_INDEX}", flush=True)
        return 1

    locked_id: int | None = None
    last_seen_t: float = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed; exiting.", flush=True)
            break

        h, w = frame.shape[:2]
        cx_frame, cy_frame = w // 2, h // 2

        # persist=True keeps tracker state across frames; bytetrack assigns IDs.
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            conf=CONF_THRESHOLD,
            verbose=False,
        )

        boxes = results[0].boxes
        # Build {id: (x1,y1,x2,y2)} for this frame's detections that have an ID.
        detections: dict[int, tuple[int, int, int, int]] = {}
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.int().cpu().tolist()
            for tid, (x1, y1, x2, y2) in zip(ids, xyxy):
                detections[tid] = (x1, y1, x2, y2)

        now = time.monotonic()

        # Acquire a lock if we don't have one and someone is in frame.
        if locked_id is None and detections:
            locked_id = next(iter(detections))  # first ID we see
            last_seen_t = now
            print(f"LOCK acquired on id={locked_id}", flush=True)

        # If our locked target is in this frame, update; otherwise check timeout.
        target_box: tuple[int, int, int, int] | None = None
        if locked_id is not None:
            if locked_id in detections:
                target_box = detections[locked_id]
                last_seen_t = now
            elif now - last_seen_t > LOST_TIMEOUT_S:
                print(f"LOCK lost on id={locked_id}", flush=True)
                locked_id = None

        # Draw all detections faintly, target box prominently.
        for tid, (x1, y1, x2, y2) in detections.items():
            color = (0, 255, 0) if tid == locked_id else (120, 120, 120)
            thickness = 2 if tid == locked_id else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(frame, f"id {tid}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Frame-center crosshair.
        cv2.drawMarker(frame, (cx_frame, cy_frame), (255, 255, 255),
                       cv2.MARKER_CROSS, 20, 1)

        # Compute normalized error from frame center for the locked target.
        # err_x, err_y in [-1, 1]: this is what feeds the drone yaw/pitch PID.
        if target_box is not None:
            x1, y1, x2, y2 = target_box
            tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2
            err_x = (tcx - cx_frame) / (w / 2)
            err_y = (tcy - cy_frame) / (h / 2)

            cv2.circle(frame, (tcx, tcy), 6, (0, 0, 255), -1)
            cv2.line(frame, (cx_frame, cy_frame), (tcx, tcy), (0, 0, 255), 1)
            cv2.putText(
                frame,
                f"err=({err_x:+.2f},{err_y:+.2f})",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
            )
            print(
                f"id={locked_id} px=({tcx},{tcy}) err=({err_x:+.2f},{err_y:+.2f})",
                flush=True,
            )
            # TODO: send (err_x, err_y) to drone controller here.

        status = f"locked id={locked_id}" if locked_id is not None else "searching..."
        cv2.putText(frame, status, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("YOLOv8n + ByteTrack person follow", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r") and locked_id is not None:
            print(f"LOCK manually released (was id={locked_id})", flush=True)
            locked_id = None

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
