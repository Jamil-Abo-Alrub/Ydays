import cv2
import cv2.aruco as aruco
import numpy as np

# Load the predefined dictionary and parameters
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
aruco_params = aruco.DetectorParameters()

# Camera calibration parameters (replace with your camera's calibration data if available)
# For testing, you can use a placeholder matrix (identity matrix) and zero distortion coefficients
camera_matrix = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]], dtype=np.float32)  # Placeholder values
dist_coeffs = np.zeros((5, 1), dtype=np.float32)  # No distortion

# Marker size in meters (for pose estimation, adjust according to your actual marker size)
marker_size = 0.1  # 5 cm

# Start video capture (0 is usually the default webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect ArUco markers
    corners, ids, rejected = aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)

    if ids is not None:
        # Draw detected markers
        frame = aruco.drawDetectedMarkers(frame, corners, ids)

        # Estimate pose of each marker
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, marker_size, camera_matrix, dist_coeffs)

        # Draw axis for each detected marker
        for rvec, tvec in zip(rvecs, tvecs):
            cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, 0.1)

            # Print the position (tvec) and orientation (rvec) of the marker
            print("Marker ID:", ids)
            print("Position (tvec):", tvec)
            print("Orientation (rvec):", rvec)

    # Display the frame
    cv2.imshow("ArUco Marker Detection", frame)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()