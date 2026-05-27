import cv2
import numpy as np

# Replace with the actual URL of your ESP32 camera stream
# Sometimes the stream is not at the root URL, but a specific path like /stream or :81/stream
# Examples: 'http://10.123.182.144:81/stream' or 'http://10.123.182.144/stream'
url = 'http://10.123.182.144:81/stream'

# Create a VideoCapture object
cap = cv2.VideoCapture(url)

# Check if the stream was opened successfully
if not cap.isOpened():
    print(f"Error: Could not open video stream at {url}")
    exit()

print("Video stream opened successfully!")

while True:
    # Read a frame from the stream
    ret, frame = cap.read()

    # Check if the frame was read successfully
    if not ret:
        print("Error: Can't receive frame (stream end?). Exiting ...")
        break

    # Display the resulting frame
    cv2.imshow('ESP32 Camera Stream', frame)

    # Press 'q' on the keyboard to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# When everything done, release the capture and destroy windows
cap.release()
cv2.destroyAllWindows()

print("Stream closed.")