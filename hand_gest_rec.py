import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Initialize Video Capture
cap = cv2.VideoCapture(0)

# A helper function to classify a simple gesture based on index finger direction.
def classify_gesture(hand_landmarks, frame_width, frame_height):
    # Hand landmarks reference:
    # Index finger tip = landmark[8]
    # Wrist = landmark[0]

    # Extract landmark coordinates in pixels
    wrist = hand_landmarks.landmark[0]
    index_finger_tip = hand_landmarks.landmark[8]

    wrist_x, wrist_y = wrist.x * frame_width, wrist.y * frame_height
    index_x, index_y = index_finger_tip.x * frame_width, index_finger_tip.y * frame_height

    # Define simple directional gestures based on relative positioning:
    # Up: Index finger tip is significantly above wrist
    if index_y < wrist_y - 40:  # threshold chosen arbitrarily
        return "UP"
    # Down: Index finger tip is significantly below wrist
    elif index_y > wrist_y + 40:
        return "DOWN"
    # Right: Index finger tip is significantly to the right of wrist
    elif index_x > wrist_x + 40:
        return "RIGHT"
    # Left: Index finger tip is significantly to the left of wrist
    elif index_x < wrist_x - 40:
        return "LEFT"

    return "NO_GESTURE"

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:

    while True:
        success, frame = cap.read()
        if not success:
            print("Empty frame. Exiting.")
            break

        # Flip if needed (depends on camera orientation)
        frame = cv2.flip(frame, 1)
        frame_height, frame_width, _ = frame.shape

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the image for hand landmarks
        results = hands.process(image_rgb)

        # Draw landmarks and classify gesture
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                # Draw the hand landmarks on the image
                mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                # Classify the gesture
                gesture = classify_gesture(handLms, frame_width, frame_height)
                cv2.putText(frame, f"Gesture: {gesture}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
                
                # Print the gesture (or log it, send it to drone logic, etc.)
                print("Detected Gesture:", gesture)
        else:
            cv2.putText(frame, "Gesture: NONE", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow('MediaPipe Hands Gesture Recognition', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
