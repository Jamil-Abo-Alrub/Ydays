import sys
print("[1] script start", flush=True)
import cv2
print("[2] cv2 imported", flush=True)
import mediapipe as mp
print("[3] mediapipe imported", flush=True)

# Initialize MediaPipe Pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
print("[4] solutions loaded", flush=True)

# Set up video capture
# 0 will be replaced with something else like a URL for the drone camera
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
print("[5] VideoCapture created, isOpened:", cap.isOpened(), flush=True)

if not cap.isOpened():
    print("Error: Could not open video source.", flush=True)
    sys.exit()

# Variable to store information about the first detected and tracked person
first_person_tracked_info = None

# Define the Pose object:
# static_image_mode=False means it treats input as a video (continuous frames).
# model_complexity=1 (can be 0, 1, or 2 for accuracy/speed trade-off)
# smooth_landmarks=True for more stable landmark positions across frames.
print("[6] creating Pose object...", flush=True)
with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False, # Set to True if you need segmentation mask
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as pose:
    print("[7] Pose created, entering loop", flush=True)

    while True:
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame or end of video.", flush=True)
            # If it's a video file, break. If it's a stream, maybe continue or retry.
            break

        # Convert the BGR frame to RGB before processing
        # MediaPipe expects RGB images
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # To improve performance, optionally mark the image as not writeable to
        # pass by reference.
        image_rgb.flags.writeable = False
        results = pose.process(image_rgb)
        image_rgb.flags.writeable = True # Allow writing to image again if needed later

        # Convert the image color back so cv2.imshow displays it correctly
        # This is done here because we'll draw on 'frame'
        # frame = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR) # Not needed if drawing on original 'frame'

        current_person_detected_in_frame = False
        if results.pose_landmarks:
            current_person_detected_in_frame = True
            
            # Extract landmark data for the detected person
            height, width, _ = frame.shape
            landmarks = results.pose_landmarks.landmark

            # Get pixel coordinates for bounding box
            # Ensure landmarks are valid before trying to access x, y
            x_coords = [landmark.x for landmark in landmarks if hasattr(landmark, 'x')]
            y_coords = [landmark.y for landmark in landmarks if hasattr(landmark, 'y')]

            if not x_coords or not y_coords:
                print("Detected landmarks, but no valid x/y coordinates found.")
                # If we were tracking someone, mark them as lost
                if first_person_tracked_info is not None:
                    print(f"Tracked person lost (invalid landmark data). Last known at X={first_person_tracked_info['center_x']}, Y={first_person_tracked_info['center_y']}")
                    first_person_tracked_info = None # Reset to find a new "first" person
                    print("Ready to detect a new 'first' person.")
                continue # Skip further processing for this frame


            x_pixels = [int(x * width) for x in x_coords]
            y_pixels = [int(y * height) for y in y_coords]
            
            # Defensive check for empty lists after conversion (e.g. if all landmarks were off-screen)
            if not x_pixels or not y_pixels:
                print("No valid pixel coordinates after conversion.")
                if first_person_tracked_info is not None:
                    print(f"Tracked person lost (no valid pixel coords). Last known at X={first_person_tracked_info['center_x']}, Y={first_person_tracked_info['center_y']}")
                    first_person_tracked_info = None
                    print("Ready to detect a new 'first' person.")
                continue


            x_min, x_max = min(x_pixels), max(x_pixels)
            y_min, y_max = min(y_pixels), max(y_pixels)

            center_x = int((x_min + x_max) / 2)
            center_y = int((y_min + y_max) / 2)

            if first_person_tracked_info is None:
                # This is the first time we've detected a person, or we are re-detecting after a loss.
                first_person_tracked_info = {
                    "center_x": center_x, "center_y": center_y,
                    "x_min": x_min, "y_min": y_min,
                    "x_max": x_max, "y_max": y_max,
                    "landmarks": results.pose_landmarks # Store landmarks if needed for re-drawing
                }
                print(f"FIRST PERSON DETECTED. Center Coordinates: X={center_x}, Y={center_y}")
            else:
                # We are already tracking someone; update their info.
                # This assumes MediaPipe continues to provide the most prominent person,
                # which we treat as our "first detected" person.
                first_person_tracked_info["center_x"] = center_x
                first_person_tracked_info["center_y"] = center_y
                first_person_tracked_info["x_min"] = x_min
                first_person_tracked_info["y_min"] = y_min
                first_person_tracked_info["x_max"] = x_max
                first_person_tracked_info["y_max"] = y_max
                first_person_tracked_info["landmarks"] = results.pose_landmarks
                print(f"TRACKED PERSON UPDATED. Center Coordinates: X={center_x}, Y={center_y}")

            # Draw landmarks and bounding box for the currently tracked person
            mp_drawing.draw_landmarks(
                frame, # Draw on the original BGR frame
                first_person_tracked_info["landmarks"],
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), # Landmark color
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)  # Connection color
            )
            cv2.rectangle(frame, 
                          (first_person_tracked_info["x_min"], first_person_tracked_info["y_min"]),
                          (first_person_tracked_info["x_max"], first_person_tracked_info["y_max"]), 
                          (0,255,0), 2) # Bounding box color (green)
            cv2.circle(frame, 
                       (first_person_tracked_info["center_x"], first_person_tracked_info["center_y"]), 
                       5, (255,0,0), -1) # Center dot color (blue)
        
        # This block handles when no person is detected in the current frame AT ALL
        if not current_person_detected_in_frame:
            if first_person_tracked_info is not None:
                # We were tracking someone, but they are now lost from the scene
                print(f"TRACKED PERSON LOST. Last known at X={first_person_tracked_info['center_x']}, Y={first_person_tracked_info['center_y']}")
                first_person_tracked_info = None # Reset to find a new "first" person
                print("Ready to detect a new 'first' person.")
            else:
                # No one was being tracked, and no one is detected now
                print("No person detected in frame.")

        cv2.imshow('MediaPipe Pose Tracking - First Detected Person', frame)

        # Press 'q' to exit the loop
        if cv2.waitKey(5) & 0xFF == ord('q'):
            print("Exiting program...")
            break

cap.release()
cv2.destroyAllWindows()
print("Resources released.")
