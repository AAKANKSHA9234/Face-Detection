import cv2
import numpy as np

# Load YOLO model
yolo_net = cv2.dnn.readNet(r'D:\mini projec\PythonProject\yolov3.weights', r'D:\mini projec\PythonProject\yolov3.cfg')

# Load COCO class labels
with open(r'D:\mini projec\PythonProject\coco.names', 'r') as f:
    classes = [line.strip() for line in f.readlines()]

# Open the webcam (0 is the default camera)
cap = cv2.VideoCapture(0)

# Check if the webcam is opened
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    height, width, _ = frame.shape

    # Resize the frame for YOLO (convert to blob)
    resized_frame = cv2.resize(frame, (416, 416))

    # Prepare the frame for YOLO (convert to blob)
    blob = cv2.dnn.blobFromImage(resized_frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    yolo_net.setInput(blob)

    # Get YOLO output layer names
    layer_names = yolo_net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in yolo_net.getUnconnectedOutLayers()]

    # Run the forward pass and get the output layers
    outs = yolo_net.forward(output_layers)

    # Lists for detected objects
    class_ids = []
    confidences = []
    boxes = []

    # Iterate through the outputs
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.5:  # Set a confidence threshold
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply non-maxima suppression to reduce overlapping boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)


    if len(indices) > 0:
        indices = indices.flatten()
        for i in indices:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])


            print(f"Detected {label} at {x},{y},{w},{h}")


            if label == 'cell phone':
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            elif label == 'person':  # Check for "person"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    else:
        print("No objects detected.")


    cv2.imshow("Mobile Phone and Person Detection", frame)

    # Exit if the user presses 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
import cv2

# Try to access the webcam
cap = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not access the webcam.")
else:
    print("Webcam is successfully opened.")

cap.release()  # Don't forget to release the camera when done.
