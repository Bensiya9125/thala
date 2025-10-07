import cv2
import mediapipe as mp
import math

# Initialize mediapipe hand detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize OpenCV for capturing video
cap = cv2.VideoCapture(0)

# Check if the webcam is opened successfully
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

# Function to calculate the distance between two points
def calculate_distance(point1, point2, frame_shape):
    x1, y1 = int(point1.x * frame_shape[1]), int(point1.y * frame_shape[0])
    x2, y2 = int(point2.x * frame_shape[1]), int(point2.y * frame_shape[0])
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

# Start the mediapipe hand model
with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            print("Failed to grab frame.")
            break
        
        # Convert the frame color from BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame and detect hands
        result = hands.process(rgb_frame)
        
        # Draw hand landmarks if hands are detected
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Thumb and index fingertips for gesture detection
                thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
                pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
                wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
                
                thumb_coords = (int(thumb_tip.x * frame.shape[1]), int(thumb_tip.y * frame.shape[0]))
                index_coords = (int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0]))
                middle_coords = (int(middle_tip.x * frame.shape[1]), int(middle_tip.y * frame.shape[0]))
                ring_coords = (int(ring_tip.x * frame.shape[1]), int(ring_tip.y * frame.shape[0]))
                pinky_coords = (int(pinky_tip.x * frame.shape[1]), int(pinky_tip.y * frame.shape[0]))
                wrist_coords = (int(wrist.x * frame.shape[1]), int(wrist.y * frame.shape[0]))
                
                # Gesture Examples
                gestures = []

                # 1. OK Gesture: Thumb and index close together
                if abs(thumb_coords[0] - index_coords[0]) < 30 and abs(thumb_coords[1] - index_coords[1]) < 30:
                    gestures.append("OK Gesture")
                
                # 2. Open Hand Gesture: Thumb and pinky far apart
                if calculate_distance(thumb_tip, pinky_tip, frame.shape) > 200:
                    gestures.append("Open Hand Gesture")

                # 3. Pointing: Index finger extended, others not
                if calculate_distance(index_tip, wrist, frame.shape) > 150 and calculate_distance(middle_tip, wrist, frame.shape) < 100:
                    gestures.append("Pointing Gesture")
                
                # 4. Fist: All fingers close to the palm
                if calculate_distance(thumb_tip, wrist, frame.shape) < 80 and calculate_distance(index_tip, wrist, frame.shape) < 80 and calculate_distance(middle_tip, wrist, frame.shape) < 80:
                    gestures.append("Fist Gesture")

                # 5. Thumbs Up: Thumb extended, other fingers bent
                if calculate_distance(thumb_tip, wrist, frame.shape) > 120 and calculate_distance(index_tip, wrist, frame.shape) < 80:
                    gestures.append("Thumbs Up Gesture")
                
                # 6. Victory Sign: Index and middle fingers extended
                if calculate_distance(index_tip, wrist, frame.shape) > 150 and calculate_distance(middle_tip, wrist, frame.shape) > 150 and calculate_distance(ring_tip, wrist, frame.shape) < 100:
                    gestures.append("Victory Gesture (V)")
                
                # 7. Pinch Gesture: Thumb and index close, others open
                if abs(thumb_coords[0] - index_coords[0]) < 30 and calculate_distance(middle_tip, wrist, frame.shape) > 150:
                    gestures.append("Pinch Gesture")

                # 8. Rock Gesture: Index and pinky extended, others bent
                if calculate_distance(index_tip, wrist, frame.shape) > 150 and calculate_distance(pinky_tip, wrist, frame.shape) > 150 and calculate_distance(middle_tip, wrist, frame.shape) < 100:
                    gestures.append("Rock Gesture")

                # 9. Stop Gesture: Hand open, all fingers extended
                if calculate_distance(index_tip, wrist, frame.shape) > 150 and calculate_distance(middle_tip, wrist, frame.shape) > 150 and calculate_distance(ring_tip, wrist, frame.shape) > 150 and calculate_distance(pinky_tip, wrist, frame.shape) > 150:
                    gestures.append("Stop Gesture")

                # 10. Crossed Fingers Gesture: Index and middle fingers crossed
                if abs(index_coords[0] - middle_coords[0]) < 20 and abs(index_coords[1] - middle_coords[1]) < 20:
                    gestures.append("Crossed Fingers Gesture")

                # 11. Peace Sign: Index and middle fingers extended, others bent
                if calculate_distance(index_tip, wrist, frame.shape) > 150 and calculate_distance(middle_tip, wrist, frame.shape) > 150 and calculate_distance(ring_tip, wrist, frame.shape) < 100:
                    gestures.append("Peace Gesture")

                # 12. Claw Gesture: All fingers curled towards the palm
                if calculate_distance(thumb_tip, wrist, frame.shape) < 80 and calculate_distance(index_tip, wrist, frame.shape) < 80 and calculate_distance(middle_tip, wrist, frame.shape) < 80:
                    gestures.append("Claw Gesture")
                
                # 13. High Five Gesture: All fingers extended and spread
                if calculate_distance(thumb_tip, pinky_tip, frame.shape) > 250:
                    gestures.append("High Five Gesture")

                # 14. Thumbs Down Gesture: Thumb down, others closed
                if calculate_distance(thumb_tip, wrist, frame.shape) > 150 and calculate_distance(index_tip, wrist, frame.shape) < 100:
                    gestures.append("Thumbs Down Gesture")

                # 15. Three Fingers Gesture: Thumb, index, and middle fingers extended
                if calculate_distance(thumb_tip, wrist, frame.shape) > 150 and calculate_distance(index_tip, wrist, frame.shape) > 150 and calculate_distance(middle_tip, wrist, frame.shape) > 150:
                    gestures.append("Three Fingers Gesture")

                # Display detected gestures
                for i, gesture in enumerate(gestures):
                    cv2.putText(frame, f'Gesture: {gesture}', (50, 50 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display the frame
        cv2.imshow('Live Sign Language Converter', frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release the webcam and close OpenCV windows
cap.release()
cv2.destroyAllWindows()
