import csv
import copy
import argparse
import itertools
from collections import Counter
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

from utils import CvFpsCalc
from model import KeyPointClassifier
from model import PointHistoryClassifier

# initialize mediapipe hand model
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
prev_frame = 0
curr_frame = 0

def is_pinch(hand_landmarks, img_w, img_h):
  # coords for thumb tip (id 4) and index finger tip (id 8)
  thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
  index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
  # project coords to pixel space
  thumb_x, thumb_y = int(thumb_tip.x * img_w), int(thumb_tip.y * img_h)
  index_x, index_y = int(index_tip.x * img_w), int(index_tip.y * img_h)
  # dist between thumb and index fingertip
  dist = ((thumb_x - index_x)**2 + (thumb_y - index_y)**2) ** 0.5
  # return True if (dist < 60px) and the distance as tuple --> unpack
  return (dist < 60, dist) 

# initialize video capture
cap = cv2.VideoCapture(0)

while cap.isOpened():
  ret, frame = cap.read()
  if not ret:
    break
  frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  results = hands.process(frame_rgb)
  gesture = None
  pinching_dist = None
  
  if results.multi_hand_landmarks:
    for handLms in results.multi_hand_landmarks:
      img_h, img_w, _ = frame.shape
      # Example: detect pinch
      pinching, pinching_dist = is_pinch(handLms, img_w, img_h)
      if pinching:
        gesture = "pinch"
      else:
        # Check other gestures (open palm, specific fingers, etc.)
        # For brevity, not fully implemented here
        pass

        # Draw hand landmarks on the frame for visualization
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
  else:
    gesture = None  # no hand detected
  if pinching_dist:
    cv2.putText(frame, f"Pinch distance: {pinching_dist:.2f}", (10, 60),
              cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
  # Display detected gesture on the frame
  if gesture:
    cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
      
  cv2.imshow("Webcam Feed", frame)
  if cv2.waitKey(1) & 0xFF == ord('q'):
    break

cap.release()
cv2.destroyAllWindows()
