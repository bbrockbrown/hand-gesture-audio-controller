import csv
import copy
import argparse
import itertools
import time
import os
from collections import deque
from collections import Counter as CollectionsCounter

import cv2
import numpy as np
import mediapipe as mp

from utils import CvFpsCalc
from model import KeyPointClassifier
from model import PointHistoryClassifier
from audio_controller import AudioController

# Global variable used to determine the minimum number of seconds between gestures
# to actually affect audio. Used b/c classifier will sometimes classify gesture incorrectly
# when switching between two gestures, e.g. when switching from 'OK' to 'Peace sign' gesture, 
# the classifier may detect the 'Open' gesture and effect audio when user did not intend to. 
MIN_GESTURE_TIME_DIFF = 0.3

def get_args():
  parser = argparse.ArgumentParser()

  parser.add_argument("--device", type=int, default=0)
  parser.add_argument("--width", help='cap width', type=int, default=960)
  parser.add_argument("--height", help='cap height', type=int, default=540)
  parser.add_argument("--audio", help='audio file name from test_audios directory', 
                      type=str, default="club_classics_xcx.wav")

  parser.add_argument('--use_static_image_mode', action='store_true')
  parser.add_argument("--min_detection_confidence",
                      help='min_detection_confidence',
                      type=float,
                      default=0.7)
  parser.add_argument("--min_tracking_confidence",
                      help='min_tracking_confidence',
                      type=int,
                      default=0.5)

  args = parser.parse_args()

  return args

def main():
  # get args via parsing
  args = get_args()
  cap_device = args.device
  cap_width = args.width
  cap_height = args.height
  audio_file = args.audio
  use_static_image_mode = args.use_static_image_mode
  min_detection_confidence = args.min_detection_confidence
  min_tracking_confidence = args.min_tracking_confidence
  use_brect = True
  
  # Validate audio file exists
  audio_path = f"test_audios/{audio_file}"
  if not os.path.exists(audio_path):
    print(f"Error: Audio file '{audio_path}' not found!")
    print("Available files in test_audios directory:")
    try:
      for file in os.listdir("test_audios"):
        if file.endswith(('.wav', '.mp3', '.flac')):
          print(f"  - {file}")
    except FileNotFoundError:
      print("  test_audios directory not found!")
    return
  
  # Camera setup
  cap = cv2.VideoCapture(cap_device)
  cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_width)
  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_height)
  
  # Wait for camera to be ready
  ret, _ = cap.read()
  if not ret:
    print("Failed to initialize camera")
    return
  
  # Initialize PyAudio controller
  print(f"Initializing audio controller with: {audio_path}")
  audio_controller = AudioController(audio_path)
  audio_controller.play()
  
  # Audio control variables
  is_playing = True
  current_effect = "None"
  last_gesture = None
  
  # Gesture timing variables
  effect_gesture_start_time = None
  effect_gesture_delay = 0.25  # 0.25 seconds delay for effect gestures, shaka = instant to save
  shaka_gesture_start_time = None
  
  # Gesture hold timers
  close_gesture_start_time = None
  close_hold_duration = 2.0  # 2 seconds to clear all effects
  print(f"Close hold duration set to: {close_hold_duration} seconds")
  open_gesture_start_time = None
  open_hold_duration = 1.0  # 1 second to pause audio
  
  # initialize and load model
  mp_hands = mp.solutions.hands
  hands = mp_hands.Hands(
    static_image_mode=use_static_image_mode,
    max_num_hands=2,
    min_detection_confidence=min_detection_confidence,
    min_tracking_confidence=min_tracking_confidence,
  )
  keypoint_classifier = KeyPointClassifier()
  point_history_classifier = PointHistoryClassifier()
  
  # read labels from our model (customizable)
  with open('model/keypoint_classifier/keypoint_classifier_label.csv',
            encoding='utf-8-sig') as f:
      keypoint_classifier_labels = csv.reader(f)
      keypoint_classifier_labels = [
          row[0] for row in keypoint_classifier_labels
      ]
  with open(
          'model/point_history_classifier/point_history_classifier_label.csv',
          encoding='utf-8-sig') as f:
      point_history_classifier_labels = csv.reader(f)
      point_history_classifier_labels = [
          row[0] for row in point_history_classifier_labels
      ]
  
  # FPS calculation
  cvFpsCalc = CvFpsCalc(buffer_len=10)

  # coordinate history
  history_length = 16
  point_history = deque(maxlen=history_length)

  # finger gesture history
  finger_gesture_history = deque(maxlen=history_length)
  
  mode = 0
  
  print("Starting hand gesture recognition...")
  print("Available gestures:")
  print("- Open: Hold for 1 second to pause audio")
  print("- OK: Resume audio") 
  print("- Close: Hold for 2 seconds to reset all effects")
  print("- Peace sign: High pass filter")
  print("- Pointer: Echo effect")
  print("- Rock On: Distortion")
  print("- Shaka: Save current effect")
  print("Press ESC to exit")
  
  while True:
    fps = cvFpsCalc.get()

    # Process Key (ESC: end) 
    key = cv2.waitKey(10)
    if key == 27:  # ESC
      break
    number, mode = select_mode(key, mode)

    # Camera capture 
    ret, image = cap.read()
    if not ret:
      break
    image = cv2.flip(image, 1)  # Mirror display
    debug_image = copy.deepcopy(image)

    # Detection implementation 
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image.flags.writeable = False
    results = hands.process(image)
    image.flags.writeable = True

    if results.multi_hand_landmarks is not None:
      # Create variables to keep track of hands
      right_hand_landmarks = None
      left_hand_landmarks = None 
      right_hand_handedness = None
      left_hand_handedness = None
      
      # First identify which detected hand is right and which is left
      for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                            results.multi_handedness):
        # Get handedness label (Left or Right)
        hand_label = handedness.classification[0].label
        
        # Store right and left hand landmarks separately
        if hand_label == 'Right':
          right_hand_landmarks = hand_landmarks
          right_hand_handedness = handedness
        elif hand_label == 'Left':
          left_hand_landmarks = hand_landmarks
          left_hand_handedness = handedness
      
      # for effect intensity control
      effect_intensity = 0
      
      # Process left hand for pinch control if available
      left_hand_detected = False
      if left_hand_landmarks is not None:
        left_hand_detected = True
        # Get thumb and index finger positions from left hand
        thumb_tip = left_hand_landmarks.landmark[4]  # Thumb tip landmark
        index_tip = left_hand_landmarks.landmark[8]  # Index finger tip landmark
        
        # Convert normalized coordinates to pixel coordinates
        image_height, image_width = debug_image.shape[:2]
        thumb_x = int(thumb_tip.x * image_width)
        thumb_y = int(thumb_tip.y * image_height)
        index_x = int(index_tip.x * image_width)
        index_y = int(index_tip.y * image_height)
        
        # Calculate distance in 3D space (normalized coordinates)
        pinch_distance_3d = ((thumb_tip.x - index_tip.x)**2 + 
                            (thumb_tip.y - index_tip.y)**2 + 
                            (thumb_tip.z - index_tip.z)**2)**0.5
        
        # Scale to useful range (0-1) - closer = 0, far apart = 1
        # Direct mapping: distance = intensity
        effect_intensity = max(0, min(1, pinch_distance_3d * 3 - 0.05))
        
        # Debug: Show the raw distance and calculated intensity
        cv2.putText(debug_image, f"Pinch Distance: {pinch_distance_3d:.3f}", (10, 260),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        
        # Draw line between thumb and index finger with color based on intensity
        line_color = (0, int(255 * effect_intensity), int(255 * (1 - effect_intensity)))  # Green (close) to red (far)
        cv2.line(debug_image, (thumb_x, thumb_y), (index_x, index_y), line_color, 2)
        
        # Draw circles at thumb and index finger tips
        cv2.circle(debug_image, (thumb_x, thumb_y), 8, (255, 0, 0), -1)  # Blue for thumb
        cv2.circle(debug_image, (index_x, index_y), 8, (0, 0, 255), -1)  # Red for index

        cv2.putText(debug_image, f"Intensity: {effect_intensity:.2f}", (10, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Show left hand status
        if not left_hand_detected:
          cv2.putText(debug_image, "No Left Hand - Using Default Intensity", (400, 170),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
      
      # Process right hand for gesture recognition
      if right_hand_landmarks is not None:
        # Process the right hand for gesture recognition
        hand_landmarks = right_hand_landmarks
        handedness = right_hand_handedness
        
        # get bounding box calculation
        brect = calc_bounding_rect(debug_image, hand_landmarks)
        # 2D array of raw pixel coordinates representing each landmark on each hand; [x, y] for each landmark per hand
        landmark_list = calc_landmark_list(debug_image, hand_landmarks)
        # convert raw 2D pixel array to relative coordinates / normalized coordinates --> values between [-1, 1]
        # this helps with NN dealing with predicting hand gestures when hand is doing the same gesture on different areas
        # of the screen / different lighting environments
        pre_processed_landmark_list = pre_process_landmark(landmark_list)
        pre_processed_point_history_list = pre_process_point_history(debug_image, point_history)
        # Write to the dataset file
        logging_csv(number, mode, pre_processed_landmark_list,
                    pre_processed_point_history_list)

        # Hand sign classification
        hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
        current_gesture = keypoint_classifier_labels[hand_sign_id]
        
        # Handle gesture timing and activation
        if current_gesture != last_gesture:
          print(f"Gesture changed from {last_gesture} to {current_gesture}")
          
          # Auto-save current effect when switching to a different effect gesture
          effect_gestures = ["Peace sign", "Pointer", "Rock On"]
          if (last_gesture is not None and 
              audio_controller.current_controlled_effect != "None" and
              current_gesture in effect_gestures and
              current_gesture != last_gesture):
            print(f"Auto-saving {audio_controller.current_controlled_effect} when switching from {last_gesture} to {current_gesture}")
            audio_controller.save_current_effect()
          
          # Reset gesture timers
          effect_gesture_start_time = None
          shaka_gesture_start_time = None
          
          # Start timing for effect gestures (except Shaka)
          if current_gesture in effect_gestures:
            effect_gesture_start_time = time.time()
            print(f"Starting {effect_gesture_delay}s timer for {current_gesture}")
          elif current_gesture == "Shaka":
            shaka_gesture_start_time = time.time()
            print("Shaka detected - instant activation")
          
          last_gesture = current_gesture
        
        # Process gesture activation based on timing
        if current_gesture is not None:
          current_time = time.time()
          
          # Handle Shaka (instant)
          if current_gesture == "Shaka" and is_playing and shaka_gesture_start_time is not None:
            print("Saving current effect...")
            audio_controller.save_current_effect()
            current_effect = "Save"
            shaka_gesture_start_time = None  # Reset timer
          
          # Handle effect gestures (with delay)
          elif current_gesture in ["Peace sign", "Pointer", "Rock On"] and is_playing and effect_gesture_start_time is not None:
            hold_time = current_time - effect_gesture_start_time
            if hold_time >= effect_gesture_delay:
              if current_gesture == "Peace sign":
                print("Activating high pass filter...")
                audio_controller.add_effect("HighPass")
                audio_controller.activate_effect_for_control("HighPass")
                current_effect = "HighPass"
              elif current_gesture == "Pointer":
                print("Activating echo effect...")
                audio_controller.add_effect("Echo")
                audio_controller.activate_effect_for_control("Echo")
                current_effect = "Echo"
              elif current_gesture == "Rock On":
                print("Activating distortion...")
                audio_controller.add_effect("Pitch")
                audio_controller.activate_effect_for_control("Pitch")
                current_effect = "Pitch"
              effect_gesture_start_time = None  # Reset timer
          
          # Handle non-effect gestures (instant)
          elif current_gesture == "Open" and is_playing:
            # Start hold timer for Open gesture
            if open_gesture_start_time is None:
              open_gesture_start_time = time.time()
              print("Open gesture detected - hold for 1 second to pause audio...")
            else:
              # Check if held long enough
              hold_time = time.time() - open_gesture_start_time
              if hold_time >= open_hold_duration:
                print("Pausing audio...")
                audio_controller.pause()
                is_playing = False
                open_gesture_start_time = None
              else:
                # Show countdown
                remaining = open_hold_duration - hold_time
                print(f"Hold Open gesture for {remaining:.1f} more seconds...")
          
          elif current_gesture == "OK" and not is_playing:
            print("Resuming audio...")
            audio_controller.resume()
            is_playing = True
        
        # Handle Close gesture hold timer (runs every frame)
        if current_gesture == "Close" and is_playing:
          print(f"Close gesture active - timer: {close_gesture_start_time}")
          # Start hold timer for Close gesture
          if close_gesture_start_time is None:
            close_gesture_start_time = time.time()
            print("Close gesture detected - hold for 2 seconds to clear all effects...")
          else:
            # Check if held long enough
            hold_time = time.time() - close_gesture_start_time
            print(f"Close hold time: {hold_time:.2f}s / {close_hold_duration:.2f}s")
            if hold_time >= close_hold_duration:
              print("Resetting all audio effects...")
              audio_controller.clear_effects()
              audio_controller.set_controlled_effect("None")
              audio_controller.clear_saved_effects()
              current_effect = "None"
              close_gesture_start_time = None
            else:
              # Show countdown
              remaining = close_hold_duration - hold_time
              print(f"Hold Close gesture for {remaining:.1f} more seconds...")
              print(f"Hold time: {hold_time:.1f}s / {close_hold_duration:.1f}s")
        else:
          # Reset close gesture timer if not making Close gesture
          if close_gesture_start_time is not None:
            print(f"Close gesture timer reset - current gesture: {current_gesture}")
            close_gesture_start_time = None
        
        # Handle Open gesture hold timer (runs every frame)
        if current_gesture == "Open" and is_playing:
          # Start hold timer for Open gesture
          if open_gesture_start_time is None:
            open_gesture_start_time = time.time()
            print("Open gesture detected - hold for 1 second to pause audio...")
          else:
            # Check if held long enough
            hold_time = time.time() - open_gesture_start_time
            if hold_time >= open_hold_duration:
              print("Pausing audio...")
              audio_controller.pause()
              is_playing = False
              open_gesture_start_time = None
            else:
              # Show countdown
              remaining = open_hold_duration - hold_time
              print(f"Hold Open gesture for {remaining:.1f} more seconds...")
        else:
          # Reset open gesture timer if not making Open gesture
          open_gesture_start_time = None
        
        # Apply intensity control based on pinch distance
        if effect_intensity > 0 and current_effect != "None":
          audio_controller.set_effect_intensity(effect_intensity)
            
        elif effect_intensity == 0 and current_effect != "None":
          # Reset intensity when no left hand is detected
          audio_controller.set_effect_intensity(0.5)  # Default intensity
        
        # Add audio state to debug info
        audio_state = "Playing" if is_playing else "Paused"
        cv2.putText(debug_image, f"Audio: {audio_state}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.putText(debug_image, f"Effect: {current_effect}", (10, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
        
        if hand_sign_id == 2:  # Point gesture
          point_history.append(landmark_list[8])
        else:
          point_history.append([0, 0])

        # Finger gesture classification
        finger_gesture_id = 0
        point_history_len = len(pre_processed_point_history_list)
        if point_history_len == (history_length * 2):
          finger_gesture_id = point_history_classifier(
              pre_processed_point_history_list)

        # Calculates the gesture IDs in the latest detection
        finger_gesture_history.append(finger_gesture_id)
        most_common_fg_id = CollectionsCounter(
            finger_gesture_history).most_common()

        # Drawing part
        debug_image = draw_bounding_rect(use_brect, debug_image, brect)
        debug_image = draw_landmarks(debug_image, landmark_list)
        debug_image = draw_info_text(
            debug_image,
            brect,
            handedness,
            keypoint_classifier_labels[hand_sign_id],
            point_history_classifier_labels[most_common_fg_id[0][0]],
        )
      # If no right hand is detected
      else:
        point_history.append([0, 0])
        # Don't process any gesture changes when no hand is detected
        # this prevents accidental pausing when hand goes off screen
        current_gesture = None
    
    # Add audio state to debug info (always show)
    audio_state = "Playing" if is_playing else "Paused"
    cv2.putText(debug_image, f"Audio: {audio_state}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Show saved effects (these affect audio) - always show
    if audio_controller.saved_effects:
        saved_text = f"Active Effects: {', '.join([f'{k}({v:.1f})' for k, v in audio_controller.saved_effects.items()])}"
        cv2.putText(debug_image, saved_text, (10, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
    
    # Show which effect is being controlled (live preview) - always show
    if audio_controller.current_controlled_effect != "None":
        control_text = f"Live Preview: {audio_controller.current_controlled_effect}"
        cv2.putText(debug_image, control_text, (10, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    
    # Show Close gesture hold progress - always show
    if close_gesture_start_time is not None:
        hold_time = time.time() - close_gesture_start_time
        progress = min(hold_time / close_hold_duration, 1.0)
        remaining = max(close_hold_duration - hold_time, 0)
        
        # Progress bar
        bar_width = 200
        bar_height = 20
        bar_x, bar_y = 10, 250
        
        # Background
        cv2.rectangle(debug_image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        
        # Progress
        progress_width = int(bar_width * progress)
        cv2.rectangle(debug_image, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (0, 255, 0), -1)
        
        # Text
        cv2.putText(debug_image, f"Hold Close: {remaining:.1f}s", (bar_x, bar_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Show Open gesture hold progress 
    if open_gesture_start_time is not None:
        hold_time = time.time() - open_gesture_start_time
        progress = min(hold_time / open_hold_duration, 1.0)
        remaining = max(open_hold_duration - hold_time, 0)
        
        # Progress bar 
        bar_width = 200
        bar_height = 20
        bar_x, bar_y = 10, 280
        
        # Background
        cv2.rectangle(debug_image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        # Progress
        progress_width = int(bar_width * progress)
        cv2.rectangle(debug_image, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (0, 0, 255), -1)  # Red for pause
        
        # Text
        cv2.putText(debug_image, f"Hold Open: {remaining:.1f}s", (bar_x, bar_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Show effect gesture timing progress
    if effect_gesture_start_time is not None:
        hold_time = time.time() - effect_gesture_start_time
        progress = min(hold_time / effect_gesture_delay, 1.0)
        remaining = max(effect_gesture_delay - hold_time, 0)
        
        # Progress bar for effect gesture timing
        bar_width = 200
        bar_height = 20
        bar_x, bar_y = 10, 310
        
        # Background
        cv2.rectangle(debug_image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        
        # Progress
        progress_width = int(bar_width * progress)
        cv2.rectangle(debug_image, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (255, 255, 0), -1)  # Yellow for effect timing
        
        # Text
        cv2.putText(debug_image, f"Activating {current_gesture}: {remaining:.2f}s", (bar_x, bar_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    debug_image = draw_point_history(debug_image, point_history)
    debug_image = draw_info(debug_image, fps, mode, number)

    # Screen reflection
    cv2.imshow('Hand Gesture Recognition (PyAudio)', debug_image)

  # Cleanup
  audio_controller.cleanup()
  cap.release()
  cv2.destroyAllWindows()


def select_mode(key, mode):
  number = -1
  if 48 <= key <= 57:  # 0 ~ 9
    number = key - 48
  if key == 110:  # n
    mode = 0
  if key == 107:  # k
    mode = 1
  if key == 104:  # h
    mode = 2
  return number, mode


def calc_bounding_rect(image, landmarks):
  image_width, image_height = image.shape[1], image.shape[0]

  landmark_array = np.empty((0, 2), int)

  for _, landmark in enumerate(landmarks.landmark):
    landmark_x = min(int(landmark.x * image_width), image_width - 1)
    landmark_y = min(int(landmark.y * image_height), image_height - 1)

    landmark_point = [np.array((landmark_x, landmark_y))]

    landmark_array = np.append(landmark_array, landmark_point, axis=0)

  x, y, w, h = cv2.boundingRect(landmark_array)

  return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
  image_width, image_height = image.shape[1], image.shape[0]

  landmark_point = []

  # Keypoint
  for _, landmark in enumerate(landmarks.landmark):
    landmark_x = min(int(landmark.x * image_width), image_width - 1)
    landmark_y = min(int(landmark.y * image_height), image_height - 1)
    # landmark_z = landmark.z

    landmark_point.append([landmark_x, landmark_y])

  return landmark_point

# Converts 2D array of hand landmarks to normalized 1D array
# Normalizes values by using the wrist landmark as the 'base' (x,y) coordinate pair, then
# subtracts all following landmark (x,y) values by that base pair. 
def pre_process_landmark(landmark_list):
  temp_landmark_list = copy.deepcopy(landmark_list)

  # Convert to relative coordinates
  base_x, base_y = 0, 0
  for index, landmark_point in enumerate(temp_landmark_list):
    if index == 0:
      base_x, base_y = landmark_point[0], landmark_point[1]

    temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
    temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

  # Convert to a one-dimensional list
  # [ [x1, y1], [x2, y2] ] --> [ x1, y1, x2, y2 ]
  temp_landmark_list = list( itertools.chain.from_iterable(temp_landmark_list) )

  # Get maximum (absolute) value from our list
  max_value = max(list( map(abs, temp_landmark_list) ))

  def normalize_(n):
    return n / max_value

  # Normalize all values in our list by that max value --> [-1, 1]
  temp_landmark_list = list( map(normalize_, temp_landmark_list) )

  return temp_landmark_list


def pre_process_point_history(image, point_history):
  image_width, image_height = image.shape[1], image.shape[0]

  temp_point_history = copy.deepcopy(point_history)

  # Convert to relative coordinates
  base_x, base_y = 0, 0
  for index, point in enumerate(temp_point_history):
    if index == 0:
      base_x, base_y = point[0], point[1]

    temp_point_history[index][0] = ( temp_point_history[index][0] - base_x ) / image_width
    temp_point_history[index][1] = ( temp_point_history[index][1] - base_y ) / image_height

  # Convert to a one-dimensional list
  temp_point_history = list( itertools.chain.from_iterable(temp_point_history) )

  return temp_point_history


def logging_csv(number, mode, landmark_list, point_history_list):
  if mode == 0:
    pass
  if mode == 1 and (0 <= number <= 9):
    csv_path = 'model/keypoint_classifier/keypoint.csv'
    with open(csv_path, 'a', newline="") as f:
      writer = csv.writer(f)
      writer.writerow([number, *landmark_list])
  if mode == 2 and (0 <= number <= 9):
    csv_path = 'model/point_history_classifier/point_history.csv'
    with open(csv_path, 'a', newline="") as f:
      writer = csv.writer(f)
      writer.writerow([number, *point_history_list])
  return


def draw_landmarks(image, landmark_point):
  if len(landmark_point) > 0:
    # Thumb
    cv2.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
            (255, 255, 255), 2)

    # Index finger
    cv2.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
            (255, 255, 255), 2)

    # Middle finger
    cv2.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
            (255, 255, 255), 2)

    # Ring finger
    cv2.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
            (255, 255, 255), 2)

    # Little finger
    cv2.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
            (255, 255, 255), 2)

    # Palm
    cv2.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
            (255, 255, 255), 2)
    cv2.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
            (0, 0, 0), 6)
    cv2.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
            (255, 255, 255), 2)

  # Key Points
  for index, landmark in enumerate(landmark_point):
    if index == 0: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 1:  
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 2:
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 3:  
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 4:  
      cv2.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
    if index == 5:  
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 6:  
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 7:  
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 8: 
      cv2.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
    if index == 9: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 10:
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 11:
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 12: 
      cv2.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
    if index == 13: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 14: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 15: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 16:
      cv2.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
    if index == 17: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 18:  
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 19: 
      cv2.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
    if index == 20:  
      cv2.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255), -1)
      cv2.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)

  return image


def draw_bounding_rect(use_brect, image, brect):
  if use_brect:
    # Outer rectangle
    cv2.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]), (0, 0, 0), 1)

  return image


def draw_info_text(image, brect, handedness, hand_sign_text,
                    finger_gesture_text):
  
  cv2.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22), (0, 0, 0), -1)

  info_text = handedness.classification[0].label[0:]
  if hand_sign_text != "":
    info_text = info_text + ':' + hand_sign_text
    cv2.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

  if finger_gesture_text != "":
    cv2.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                cv2.LINE_AA)

  return image


def draw_point_history(image, point_history):
  for index, point in enumerate(point_history):
    if point[0] != 0 and point[1] != 0:
      cv2.circle(image, (point[0], point[1]), 1 + int(index / 2), (152, 251, 152), 2)

  return image


def draw_info(image, fps, mode, number):
  cv2.putText(image, "FPS:" + str(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
              1.0, (0, 0, 0), 4, cv2.LINE_AA)
  cv2.putText(image, "FPS:" + str(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
              1.0, (255, 255, 255), 2, cv2.LINE_AA)

  mode_string = ['Logging Key Point', 'Logging Point History']
  if 1 <= mode <= 2:
    cv2.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)
    if 0 <= number <= 9:
        cv2.putText(image, "NUM:" + str(number), (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
  return image


if __name__ == '__main__':
  main() 