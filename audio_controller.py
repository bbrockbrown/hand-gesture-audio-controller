import pyaudio
import numpy as np
import wave
import threading
import time
from scipy import signal
from scipy.interpolate import interp1d

class AudioController:
    def __init__(self, audio_file="test_audios/club_classics_xcx.wav"):
        self.audio_file = audio_file
        self.is_playing = False
        self.is_paused = False
        self.current_effect = "None"
        self.active_effects = []  # List of active effects (saved + currently editing)
        self.effect_intensity = 0.0
        self.current_controlled_effect = "None"  
        self.saved_effects = {}  # Dictionary of saved effects and their intensities
        
        # Audio parameters - optimized for real-time playback
        self.CHUNK = 1024  # Smaller chunk for lower latency
        self.FORMAT = pyaudio.paFloat32
        self.CHANNELS = 2
        self.RATE = 44100
        
        # Effect parameters
        self.pitch_shift = 0.0  # Semitones
        
        # Echo buffer for storing delayed audio
        self.echo_buffer = np.zeros((int(0.5 * self.RATE), self.CHANNELS))  # 500ms buffer
        self.echo_position = 0
        
        # Initialize PyAudio
        self.p = pyaudio.PyAudio()
        
        # Load audio file
        self.load_audio()
        
        # Start audio thread
        self.audio_thread = threading.Thread(target=self.audio_loop, daemon=True)
        self.audio_thread.start()
    
    def load_audio(self):
        """Load audio file into memory"""
        with wave.open(self.audio_file, 'rb') as wf:
            # Get audio properties
            self.audio_channels = wf.getnchannels()
            self.audio_rate = wf.getframerate()
            self.audio_data = wf.readframes(wf.getnframes())
            
            # Convert to numpy array
            self.audio_array = np.frombuffer(self.audio_data, dtype=np.int16)
            self.audio_array = self.audio_array.astype(np.float32) / 32768.0
            
            # Reshape for stereo if needed
            if self.audio_channels == 1:
                # Convert mono to stereo
                self.audio_array = np.column_stack((self.audio_array, self.audio_array))
            elif self.audio_channels == 2:
                # Reshape stereo data
                self.audio_array = self.audio_array.reshape(-1, 2)
            
            self.audio_length = len(self.audio_array)
            self.position = 0
    
    def audio_loop(self):
        """Main audio processing loop"""
        stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            output=True,
            frames_per_buffer=self.CHUNK
        )
        
        while True:
            if self.is_playing and not self.is_paused:
                # Get next chunk of audio
                end_pos = min(self.position + self.CHUNK, self.audio_length)
                chunk = self.audio_array[self.position:end_pos]
                
                # Pad chunk if needed
                if len(chunk) < self.CHUNK:
                    # Loop back to beginning
                    remaining = self.CHUNK - len(chunk)
                    chunk = np.vstack((chunk, self.audio_array[:remaining]))
                    self.position = remaining
                else:
                    self.position += self.CHUNK
                
                # Loop back to beginning if we've reached the end
                if self.position >= self.audio_length:
                    self.position = 0
                
                # Apply effects
                chunk = self.apply_effects(chunk)
                
                # Play audio
                stream.write(chunk.astype(np.float32).tobytes())
            else:
                time.sleep(0.01)  # Small delay when paused
    
    def apply_effects(self, audio_chunk):
        """Apply real-time audio effects"""
        # Apply saved effects and currently controlled effect (for live preview)
        effects_to_apply = list(self.saved_effects.keys())
        if self.current_controlled_effect != "None" and self.current_controlled_effect not in effects_to_apply:
            effects_to_apply.append(self.current_controlled_effect)
        
        for effect in effects_to_apply:
            # Get intensity for this specific effect
            effect_intensity = self.get_effect_intensity(effect)
            
            if effect == "HighPass":
                # High pass filter - process each channel separately
                freq = 100 + (effect_intensity * 4900)
                b, a = signal.butter(4, freq / (self.RATE / 2), btype='high')
                
                # Apply filter to each channel
                for ch in range(audio_chunk.shape[1]):
                    audio_chunk[:, ch] = signal.filtfilt(b, a, audio_chunk[:, ch])
            
            elif effect == "LowPass":
                # Low pass filter - process each channel separately
                freq = 100 + (effect_intensity * 4900)
                b, a = signal.butter(4, freq / (self.RATE / 2), btype='low')
                
                # Apply filter to each channel
                for ch in range(audio_chunk.shape[1]):
                    audio_chunk[:, ch] = signal.filtfilt(b, a, audio_chunk[:, ch])
            
            elif effect == "Echo":
                # Echo effect using circular buffer
                delay_samples = int(0.2 * self.RATE)  # 200ms delay
                feedback = 0.3 + (effect_intensity * 0.6) 
                
                # Get delayed audio from buffer
                delayed = np.zeros_like(audio_chunk)
                for i in range(len(audio_chunk)):
                    # Calculate position in echo buffer
                    echo_pos = (self.echo_position - delay_samples + i) % len(self.echo_buffer)
                    if echo_pos >= 0:
                        delayed[i] = self.echo_buffer[echo_pos] * feedback
                
                # Update echo buffer with current audio
                for i in range(len(audio_chunk)):
                    self.echo_buffer[self.echo_position] = audio_chunk[i]
                    self.echo_position = (self.echo_position + 1) % len(self.echo_buffer)
                
                # Mix original and delayed audio
                audio_chunk = audio_chunk + delayed
                
                # Normalize to prevent clipping
                max_val = np.max(np.abs(audio_chunk))
                if max_val > 0:
                    audio_chunk = audio_chunk / max_val * 0.8
            
            elif effect == "Pitch":
                # Replace pitch shifting with a simple distortion effect
                # Reduced 'choppiness' of audio
                distortion_amount = 1.0 + (effect_intensity * 5.0) 
                
                # Apply soft clipping distortion
                for ch in range(audio_chunk.shape[1]):
                    audio_chunk[:, ch] = np.tanh(audio_chunk[:, ch] * distortion_amount)
                    audio_chunk[:, ch] = audio_chunk[:, ch] + (audio_chunk[:, ch] ** 2) * 0.3
                    
                    # Normalize
                    max_val = np.max(np.abs(audio_chunk[:, ch]))
                    if max_val > 0:
                        audio_chunk[:, ch] = audio_chunk[:, ch] / max_val * 0.8
        
        return audio_chunk
    
    def play(self):
        """Start playing audio"""
        self.is_playing = True
        self.is_paused = False
        print("Audio started")
    
    def pause(self):
        """Pause audio"""
        self.is_paused = True
        print("Audio paused")
    
    def resume(self):
        """Resume audio"""
        self.is_paused = False
        print("Audio resumed")
    
    def stop(self):
        """Stop audio"""
        self.is_playing = False
        self.is_paused = False
        print("Audio stopped")
    
    def set_effect(self, effect_name):
        """Set current audio effect"""
        self.current_effect = effect_name
        print(f"Effect set to: {effect_name}")
    
    def add_effect(self, effect_name):
        """Add an effect to the active effects list"""
        if effect_name not in self.active_effects and effect_name != "None":
            self.active_effects.append(effect_name)
            print(f"Added effect: {effect_name}")
            print(f"Active effects: {self.active_effects}")
    
    def remove_effect(self, effect_name):
        """Remove an effect from the active effects list"""
        if effect_name in self.active_effects:
            self.active_effects.remove(effect_name)
            print(f"Removed effect: {effect_name}")
            print(f"Active effects: {self.active_effects}")
    
    def clear_effects(self):
        """Clear all active effects"""
        self.active_effects.clear()
        self.current_effect = "None"
        print("Cleared all effects")
    
    def set_effect_intensity(self, intensity):
        """Set effect intensity (0.0 to 1.0)"""
        self.effect_intensity = max(0.0, min(1.0, intensity))
    
    def set_controlled_effect(self, effect_name):
        """Set which effect is currently being controlled by left hand"""
        self.current_controlled_effect = effect_name
        print(f"Controlling effect: {effect_name}")
    
    def get_effect_intensity(self, effect_name):
        """Get intensity for a specific effect"""
        # Check if effect is saved
        if effect_name in self.saved_effects:
            return self.saved_effects[effect_name]
        # Check if effect is currently being controlled (for live preview)
        elif effect_name == self.current_controlled_effect:
            return self.effect_intensity
        else:
            return 0.0  # No effect if not saved or controlled
    
    def save_current_effect(self):
        """Save the currently controlled effect with its current intensity"""
        if self.current_controlled_effect != "None":
            self.saved_effects[self.current_controlled_effect] = self.effect_intensity
            print(f"Saved {self.current_controlled_effect} with intensity {self.effect_intensity:.2f}")
            print(f"Saved effects: {self.saved_effects}")
            # Stop controlling this effect - user can reactivate it later
            self.current_controlled_effect = "None"
    
    def activate_effect_for_control(self, effect_name):
        """Activate an effect for left hand control (overwrites saved value)"""
        if effect_name in self.active_effects:
            # Remove from saved effects so it becomes controllable again
            if effect_name in self.saved_effects:
                del self.saved_effects[effect_name]
                print(f"Removed {effect_name} from saved effects - now controllable")
            # Set as current controlled effect
            self.current_controlled_effect = effect_name
            print(f"Now controlling: {effect_name}")
    
    def clear_saved_effects(self):
        """Clear all saved effects"""
        self.saved_effects.clear()
        print("Cleared all saved effects")
    
    def set_pitch_shift(self, semitones):
        """Set pitch shift in semitones (-12 to +12)"""
        self.pitch_shift = max(-12.0, min(12.0, semitones))
        print(f"Pitch shift set to: {self.pitch_shift} semitones")
    
    def cleanup(self):
        """Clean up audio resources"""
        self.p.terminate()

# Example usage:
if __name__ == "__main__":
    controller = AudioController()
    controller.play()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        controller.cleanup() 