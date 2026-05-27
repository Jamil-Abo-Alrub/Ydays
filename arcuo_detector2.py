import cv2
import cv2.aruco as aruco
import numpy as np

# Load the predefined dictionary and parameters
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
aruco_params = aruco.DetectorParameters() # For older versions, this is fine.
                                        # For newer, you'd initialize ArucoDetector
detector = aruco.ArucoDetector(aruco_dict, aruco_params) # Modern approach

# Camera calibration parameters
camera_matrix = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]], dtype=np.float32)
dist_coeffs = np.zeros((5, 1), dtype=np.float32)

# Marker size in meters
marker_size = 0.1 # This was 0.1 in your code, which is 10 cm, not 5 cm.
                  # If you meant 5cm, use 0.05

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect ArUco markers using the detector object
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is not None:
        frame = aruco.drawDetectedMarkers(frame, corners, ids)
        
        # Estimate pose of each marker
        # The function estimatePoseSingleMarkers is designed to return rvecs and tvecs
        # for each marker individually if you pass corners one by one.
        # Or, it processes all corners and returns lists of rvecs and tvecs.
        
        # Ensure you have opencv-contrib-python for estimatePoseSingleMarkers and drawFrameAxes
        # For multiple markers, rvecs and tvecs will be lists of vectors.
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, marker_size, camera_matrix, dist_coeffs)

        # Draw axis for each detected marker
        for i in range(len(ids)):
            rvec = rvecs[i]
            tvec = tvecs[i]
            marker_id = ids[i][0] # ids is usually a column vector, so take the first element

            # Draw the axis
            # The last parameter is the length of the axis visualization
            cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, marker_size * 0.5)

            print(f"Marker ID: {marker_id}")
            print(f"Position (tvec): {tvec.ravel()}") # .ravel() for cleaner print
            print(f"Orientation (rvec): {rvec.ravel()}") # .ravel() for cleaner print

    cv2.imshow("ArUco Marker Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()