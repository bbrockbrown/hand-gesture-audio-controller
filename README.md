# Hand Gesture Audio Controller

A real-time hand gesture recognition system that controls audio effects using computer vision and machine learning. Built with OpenCV, MediaPipe, TensorFlow, and PyAudio.

## Features

### **Audio Effects**
- **High Pass Filter** - Peace sign gesture
- **Echo** - Pointer gesture  
- **Distortion** - Rock On gesture
- **Live Preview** - Hear changes in real-time while adjusting
- **Stacked Effects** - Multiple effects can be active simultaneously
- **Save Presets** - Shaka gesture saves current effect settings

### **Gesture Control**
- **0.25s Delay** - Effect gestures require hold time to prevent accidental activation
- **Instant Save** - Shaka gesture saves effects immediately
- **Hold Timers** - Open (1s) and Close (2s) gestures require intentional holds
- **Pinch Control** - Left hand controls effect intensity via thumb-index distance

## Quick Start

### Prerequisites
```bash
# Install dependencies
pip install -r requirements.txt
```

### Run the Application
```bash
# Run with default audio
python3 main.py

# Run with specific audio file
# If you want to use your own audio, be sure to place
# it in the 'test_audios' directory.
python3 main.py --audio your_audio_file.wav
```

## Gesture Guide

### **Effect Gestures** (0.25s hold required)
- **Peace Sign** → High Pass Filter
- **Pointer** → Echo Effect  
- **Rock On** → Distortion Effect

### **Control Gestures** (instant)
- **Shaka** → Save current effect preset
- **Open** → Pause audio (hold 1s)
- **OK** → Resume audio
- **Close** → Clear all effects (hold 2s)

### **Left Hand Control**
- **Pinch Distance** → Controls effect intensity
- **Fingers Together** → Intensity = 0
- **Fingers Far Apart** → Intensity = 1

See `/example_gestures` for name to visual gesture mapping

## Workflow

### **Basic Setup**
1. **Make effect gesture** (e.g., "Pointer") → 0.25s timer starts
2. **Hold gesture** → Effect activates, live preview begins
3. **Adjust with left hand** → Hear changes in real-time
4. **Switch gestures** → Current effect auto-saves, new effect activates

### **Advanced Usage**
1. **Build layers** → Add multiple effects (HighPass + Echo + Distortion)
2. **Save presets** → Use "Shaka" to save effect settings
3. **Fine-tune** → Reactivate saved effects to adjust them
4. **Clear all** → Hold "Close" for 2 seconds

## Visual Feedback

### **Display Elements**
- **Green text** → "Active Effects: HighPass(0.8), Echo(0.6)"
- **Yellow text** → "Live Preview: Distortion"
- **Yellow progress bar** → "Activating Pointer: 0.15s"
- **Green progress bar** → "Hold Close: 1.5s"
- **Red progress bar** → "Hold Open: 0.8s"

### **Left Hand Visualization**
- **Blue circle** → Thumb tip
- **Red circle** → Index finger tip
- **Color-changing line** → Green (close) to red (far)
- **Right side text** → "Intensity: 0.75"

## Model Training

### **Adding New Gestures**

1. **Update labels file:**
   ```bash
   # Edit model/keypoint_classifier/keypoint_classifier_label.csv
   # Add new gesture names
   ```

2. **Collect training data:**
   ```bash
   python3 main_pyaudio.py
   # Press 'k' for keypoint logging mode
   # Press number key (0-9) for gesture ID
   # Make gesture and hold it
   # Press 'n' to return to normal mode
   ```

3. **Update training parameters:**
   ```python
   # In keypoint_classification_EN.ipynb:
   NUM_CLASSES = <total_gestures>
   ```

4. **Train the model:**
   ```bash
   # Run in Jupyter
   jupyter notebook keypoint_classification_EN.ipynb
   ```

Make sure you run `main.py` AFTER re-training the model to see classification of new gestures.

### **Gesture IDs (keys to press when in logging mode)**
- **0: Open** - Pause audio
- **1: Close** - Clear all effects  
- **2: Pointer** - Echo effect
- **3: OK** - Resume audio
- **4: Peace sign** - High pass filter
- **5: Rock On** - Distortion effect
- **6: Shaka** - Save current effect
- **7: [Future gesture]** - Some gesture effect...

## Finger Motion Effects

### **Current Finger Motions**
- AS OF NOW, FINGER MOTIONS HAVE NO EFFECT ON AUDIO.

### **Suggested Effect Mappings**
- **Clockwise** → Increase reverb
- **Counter Clockwise** → Decrease reverb
- **Up** → Increase current effect intensity
- **Down** → Decrease current effect intensity
- **Left** → Pan audio left
- **Right** → Pan audio right

### **Training Finger Motions**

1. **Start data collection:**
   ```bash
   python3 main_pyaudio.py
   # Press 'h' for point history logging mode
   ```

2. **Record motions:**
   ```bash
   # Press number key (0-7) for motion ID
   # Make the finger motion for 2-3 seconds
   # Press 'n' to return to normal mode
   ```

3. **Train model:**
   ```bash
   # Run in Jupyter
   jupyter notebook point_history_classification.ipynb
   ```

## Technical Details

### **Architecture**
- **OpenCV** → Camera capture and image processing
- **MediaPipe** → Hand landmark detection
- **TensorFlow Lite** → Gesture classification
- **PyAudio** → Real-time audio processing
- **SciPy** → Audio effects (filters, distortion, echo)

### **Audio Effects Implementation**
- **High Pass Filter** → Butterworth filter with adjustable frequency
- **Echo** → Circular buffer with delay and feedback
- **Distortion** → Soft clipping with harmonics
- **Real-time Processing** → Chunk-based audio streaming

### **Gesture Recognition**
- **Keypoint Classification** → Hand landmark-based gesture detection
- **Point History Classification** → Finger motion tracking
- **Multi-hand Support** → Left hand for control, right hand for gestures

## Project Structure

```
root/
├── main.py                      # Main application
├── audio_controller.py          # Audio processing engine
├── model/                       # Trained models
│   ├── keypoint_classifier/     # Gesture recognition model
│   └── point_history_classifier/ # Finger motion model
├── test_audios/                 # Audio files for testing
├── example_gestures/            # Training data examples
└── utils/                       # Utility functions
```

## Troubleshooting

### **Common Issues**

**Audio not playing:**
- Check audio file exists in `test_audios/`
- Verify PyAudio installation
- Check system audio settings

**Gestures not recognized:**
- Ensure good lighting
- Keep hands clearly visible
- Retrain model with more data

**Effects not working:**
- Check left hand is detected for intensity control
- Verify gesture is held for 0.25s
- Check console for error messages

### **Performance Tips**
- Use smaller audio files for testing
- Ensure adequate lighting for hand detection
- Close other applications to free up resources

## Credits
All mediapipe and initial setup credits go to [Kazuhito00](https://github.com/Kazuhito00) on GitHub, with his setup being available at [this repo](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe).