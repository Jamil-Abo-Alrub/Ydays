import cv2
import mediapipe as mp

# Initialize MediaPipe Pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Set up video capture
# 0 will be replaced with something else like a URL for the drone camera
cap = cv2.VideoCapture(0)

# Define the Pose object:
# static_image_mode=False means it treats input as a video (continuous frames).
# model_complexity=1 or 2 for accuracy trade-off, smooth_landmarks=True for stable results.
with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as pose:

    while True:
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            break

        # Convert the BGR frame to RGB before processing
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the image and detect pose
        results = pose.process(image_rgb)

        # The results.pose_landmarks contain the detected landmarks
        # Each landmark has x, y, z, and visibility attributes.
        if results.pose_landmarks:
            # Draw the pose landmarks on the frame
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
            )

            # Extract landmark data
            height, width, _ = frame.shape
            landmarks = results.pose_landmarks.landmark

            # Example: Compute bounding box from landmarks
            # Extract all x and y coords normalized
            x_coords = [landmark.x for landmark in landmarks]
            y_coords = [landmark.y for landmark in landmarks]

            # Convert normalized coords to pixel values
            x_pixels = [int(x * width) for x in x_coords]
            y_pixels = [int(y * height) for y in y_coords]

            # Bounding box coordinates
            x_min, x_max = min(x_pixels), max(x_pixels)
            y_min, y_max = min(y_pixels), max(y_pixels)

            # Draw bounding box
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0,255,0), 2)

            # Optionally, print center coordinates
            center_x = int((x_min + x_max)/2)
            center_y = int((y_min + y_max)/2)
            cv2.circle(frame, (center_x, center_y), 5, (255,0,0), -1)
            
            # Print or log positions - 
            # In a real scenario, you'd use these coordinates as inputs for navigation logic.
            print(f"Person center: X={center_x}, Y={center_y}")
        else:
            # No person detected in this frame
            print("No person detected")

        cv2.imshow('MediaPipe Pose Tracking', frame)

        # Press 'q' to exit the loop
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
