import cv2, sys
print("opening...", flush=True)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("isOpened:", cap.isOpened(), flush=True)
ok, frame = cap.read()
print("read ok:", ok, "frame:", None if frame is None else frame.shape, flush=True)
cap.release()
