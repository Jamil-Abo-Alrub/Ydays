import cv2
import mediapipe as mp
import time # To calculate FPS and for gesture debouncing

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# --- Configuration Constants ---
# Gesture recognition thresholds (adjust as needed)
# This is now a ratio of the hand's approximate size, making it more robust to distance
VERTICAL_THRESHOLD_RATIO = 0.6  # e.g., index finger needs to be 60% of hand height above/below wrist
HORIZONTAL_THRESHOLD_RATIO = 0.5 # e.g., index finger needs to be 50% of hand width left/right of wrist

# Drone command integration (placeholder)
# In a real scenario, you'd have a function to send commands to the drone
# For example: from drone_controller import send_command

# Gesture debouncing parameters
GESTURE_BUFFER_TIME = 0.5  # Seconds to wait before recognizing a new gesture
last_gesture_time = 0
current_gesture = "NO_GESTURE"
previous_gesture = "NO_GESTURE"

def calculate_hand_dimensions(hand_landmarks, frame_width, frame_height):
    """Calculates approximate width and height of the hand."""
    if not hand_landmarks:
        return 0, 0

    x_coords = [lm.x * frame_width for lm in hand_landmarks.landmark]
    y_coords = [lm.y * frame_height for lm in hand_landmarks.landmark]

    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)

    hand_width = max_x - min_x
    hand_height = max_y - min_y
    return hand_width, hand_height

def classify_gesture(hand_landmarks, frame_width, frame_height):
    """
    Classifies a gesture based on index finger direction relative to the wrist.
    Uses dynamic thresholds based on hand size.
    """
    if not hand_landmarks:
        return "NO_GESTURE"

    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    # For more robust left/right, consider MCP (Metacarpophalangeal) joint of index or middle finger
    index_finger_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]

    wrist_x, wrist_y = wrist.x * frame_width, wrist.y * frame_height
    index_tip_x, index_tip_y = index_finger_tip.x * frame_width, index_finger_tip.y * frame_height
    index_mcp_x, index_mcp_y = index_finger_mcp.x * frame_width, index_finger_mcp.y * frame_height

    # Calculate hand dimensions for dynamic thresholds
    hand_width, hand_height = calculate_hand_dimensions(hand_landmarks, frame_width, frame_height)

    if hand_height == 0 or hand_width == 0: # Avoid division by zero if hand is not properly detected
        return "NO_GESTURE"

    # Dynamic thresholds
    vertical_threshold = hand_height * VERTICAL_THRESHOLD_RATIO
    horizontal_threshold = hand_width * HORIZONTAL_THRESHOLD_RATIO

    # --- Gesture Logic ---
    # UP: Index finger tip is significantly above the wrist AND index finger mcp
    # We check against mcp as well to ensure the finger is actually pointing up, not just the hand tilted.
    if index_tip_y < wrist_y - vertical_threshold and index_tip_y < index_mcp_y - (vertical_threshold * 0.5):
        return "UP"
    # DOWN: Index finger tip is significantly below the wrist AND index finger mcp
    elif index_tip_y > wrist_y + vertical_threshold and index_tip_y > index_mcp_y + (vertical_threshold * 0.5) :
        return "DOWN"
    # RIGHT: Index finger tip is significantly to the right of the wrist (and mcp for robustness)
    elif index_tip_x > wrist_x + horizontal_threshold and index_tip_x > index_mcp_x + (horizontal_threshold * 0.5):
        return "RIGHT"
    # LEFT: Index finger tip is significantly to the left of the wrist (and mcp for robustness)
    elif index_tip_x < wrist_x - horizontal_threshold and index_tip_x < index_mcp_x - (horizontal_threshold * 0.5):
        return "LEFT"

    return "NO_GESTURE"

def main():
    global last_gesture_time, current_gesture, previous_gesture

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Error: Could not open video capture device.")
        return

    # FPS calculation
    prev_frame_time = 0
    new_frame_time = 0

    try:
        with mp_hands.Hands(
            static_image_mode=False, # Process video stream
            max_num_hands=1,         # Focus on one hand for clear commands
            model_complexity=1,      # 0 for fastest, 1 for balanced, 2 for most accurate (but slower)
            min_detection_confidence=0.6, # Increased for better reliability
            min_tracking_confidence=0.6) as hands:

            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    print("Ignoring empty camera frame.")
                    continue

                # Flip the frame horizontally for a later selfie-view display
                # This makes gestures intuitive (your right is screen right)
                frame = cv2.flip(frame, 1)
                frame_height, frame_width, _ = frame.shape

                # To improve performance, optionally mark the image as not writeable to
                # pass by reference.
                frame.flags.writeable = False
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                try:
                    # Process the image and find hands
                    results = hands.process(image_rgb)
                except Exception as e:
                    print(f"Error processing frame: {e}")
                    continue

                # Draw the hand annotations on the image.
                frame.flags.writeable = True # Allow writing to frame again

                detected_gesture_this_frame = "NO_GESTURE"

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4), # Landmark color
                            mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)  # Connection color
                        )

                        # Classify gesture
                        detected_gesture_this_frame = classify_gesture(hand_landmarks, frame_width, frame_height)
                        break # Process only the first detected hand

                # --- Gesture Debouncing & Drone Command ---
                current_time = time.time()
                if detected_gesture_this_frame != "NO_GESTURE" and detected_gesture_this_frame != previous_gesture:
                    current_gesture = detected_gesture_this_frame
                    last_gesture_time = current_time
                    previous_gesture = current_gesture
                    print(f"Drone Command Sent: {current_gesture}")
                    # send_command_to_drone(current_gesture) # Uncomment when drone control function is ready

                elif detected_gesture_this_frame == "NO_GESTURE" and current_gesture != "NO_GESTURE" and (current_time - last_gesture_time > GESTURE_BUFFER_TIME):
                    # If no gesture is detected for a while, reset current_gesture
                    # This can be useful to send a "hover" or "stop" command
                    print("Drone Command Sent: HOVER/STOP (due to NO_GESTURE timeout)")
                    # send_command_to_drone("HOVER") # Or "STOP"
                    current_gesture = "NO_GESTURE"
                    previous_gesture = "NO_GESTURE" # Reset previous as well

                # --- Displaying Information ---
                # FPS Calculation
                new_frame_time = time.time()
                fps = 1 / (new_frame_time - prev_frame_time) if (new_frame_time - prev_frame_time) > 0 else 0
                prev_frame_time = new_frame_time
                fps_x_pos = max(frame_width - 150, 10)
                cv2.putText(frame, f"FPS: {int(fps)}", (fps_x_pos, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Display current active gesture
                display_text = f"Gesture: {current_gesture}" if current_gesture != "NO_GESTURE" else "Gesture: NONE"
                cv2.putText(frame, display_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

                cv2.imshow('Drone Gesture Control', frame)

                if cv2.waitKey(5) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print("\nExiting gracefully...")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()