import cv2
import cv2.aruco as aruco

# Define dictionary (you can use DICT_4X4_50, DICT_5X5_50, etc.)
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

# Generate a marker with ID=0 and size 200x200 pixels
marker_id = 0
marker_size = 200  # Pixels
marker_image = aruco.generateImageMarker(aruco_dict, marker_id, marker_size)

# Save the marker
cv2.imwrite("aruco_marker.png", marker_image)

# Display the marker
cv2.imshow("ArUco Marker", marker_image)
cv2.waitKey(0)
cv2.destroyAllWindows()