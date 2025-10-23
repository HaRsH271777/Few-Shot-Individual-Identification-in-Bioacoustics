# src/realtime_cat_detection.py
"""
Real-time cat detection from microphone input using the fine-tuned champion model.
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
import librosa
import sounddevice as sd
from collections import deque
import threading
import time
from model import DualInputNet
from dataset import generate_spectrograms
import tempfile
import glob
import pandas as pd
from datetime import datetime

class RealTimeCatDetector:
    """Real-time cat detection from microphone input."""
    
    def __init__(self, model_path, target_cat_id=None, similarity_threshold=0.95):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.target_cat_id = target_cat_id
        self.similarity_threshold = similarity_threshold
        
        # Audio parameters
        self.sample_rate = 22050
        self.window_duration = 2.94  # Same as training
        self.hop_duration = 1.0  # Check every second
        self.window_samples = int(self.window_duration * self.sample_rate)
        self.hop_samples = int(self.hop_duration * self.sample_rate)
        
        # Rolling buffer for audio
        self.buffer_size = self.window_samples * 2  # Keep 2x window for sliding
        self.audio_buffer = deque(maxlen=self.buffer_size)
        
        # Detection state
        self.is_listening = False
        self.detections = []
        self.master_voiceprint = None
        
        # Load model
        self.load_model()
        
        print(f"🎤 Real-time Cat Detector initialized")
        print(f"📊 Threshold: {self.similarity_threshold}")
        print(f"🖥️ Device: {self.device}")
    
    def load_model(self):
        """Load the fine-tuned model."""
        print(f"Loading fine-tuned model from {self.model_path}...")
        self.model = DualInputNet(embedding_dim=64)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        print("✅ Model loaded successfully")
    
    def create_enrollment_from_dataset(self, cat_id, num_samples=5):
        """Create enrollment template from dataset files."""
        dataset_path = os.path.join('data', 'MyCatDetection', 'dataset')
        
        # Find files for the target cat
        filepaths = glob.glob(os.path.join(dataset_path, '*.wav'))
        cat_files = [f for f in filepaths if cat_id in os.path.basename(f)]
        
        if len(cat_files) < num_samples:
            print(f"⚠️ Only found {len(cat_files)} files for cat {cat_id}")
            num_samples = len(cat_files)
        
        if num_samples == 0:
            print(f"❌ No files found for cat {cat_id}")
            return False
        
        print(f"📝 Creating enrollment for cat {cat_id} using {num_samples} files...")
        
        # Generate embeddings for enrollment files
        enrollment_embeddings = []
        
        with torch.no_grad():
            for filepath in cat_files[:num_samples]:
                try:
                    freq, time = generate_spectrograms(filepath)
                    freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(self.device)
                    time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(self.device)
                    
                    embedding, _ = self.model(freq_tensor, time_tensor)
                    enrollment_embeddings.append(embedding.cpu().numpy().flatten())
                    print(f"✓ Enrolled: {os.path.basename(filepath)}")
                    
                except Exception as e:
                    print(f"✗ Failed: {os.path.basename(filepath)} - {e}")
        
        if enrollment_embeddings:
            self.master_voiceprint = np.mean(enrollment_embeddings, axis=0)
            print(f"✅ Master voiceprint created for cat {cat_id}")
            return True
        else:
            print(f"❌ Failed to create voiceprint for cat {cat_id}")
            return False
    
    def audio_callback(self, indata, frames, time, status):
        """Callback for real-time audio input."""
        if status:
            print(f"Audio status: {status}")
        
        # Add new audio to buffer
        audio_data = indata[:, 0]  # Take first channel
        self.audio_buffer.extend(audio_data)
    
    def process_audio_window(self, audio_window):
        """Process a single audio window for detection."""
        if len(audio_window) < self.window_samples:
            return None, 0.0
        
        # Ensure we have exactly the right number of samples
        audio_window = audio_window[:self.window_samples]
        
        try:
            # Save to temporary file for processing
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                # Write audio data
                import soundfile as sf
                sf.write(tmp_file.name, audio_window, self.sample_rate)
                
                # Generate spectrograms
                freq, time = generate_spectrograms(tmp_file.name)
                
                # Clean up temp file
                os.unlink(tmp_file.name)
                
                # Convert to tensors
                freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(self.device)
                time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(self.device)
                
                # Generate embedding
                with torch.no_grad():
                    embedding, _ = self.model(freq_tensor, time_tensor)
                    embedding_np = embedding.cpu().numpy().flatten()
                
                # Compare to master voiceprint
                if self.master_voiceprint is not None:
                    similarity = np.dot(embedding_np, self.master_voiceprint) / (
                        np.linalg.norm(embedding_np) * np.linalg.norm(self.master_voiceprint)
                    )
                    
                    detection = similarity > self.similarity_threshold
                    return detection, similarity
                
        except Exception as e:
            # Silent fail for real-time processing
            pass
            
        return None, 0.0
    
    def detection_loop(self):
        """Main detection loop running in separate thread."""
        print("🔍 Detection loop started")
        last_detection_time = 0
        detection_cooldown = 2.0  # Seconds between detection announcements
        
        while self.is_listening:
            if len(self.audio_buffer) >= self.window_samples and self.master_voiceprint is not None:
                # Get audio window from buffer
                audio_window = np.array(list(self.audio_buffer)[-self.window_samples:])
                
                # Process for detection
                detection, similarity = self.process_audio_window(audio_window)
                
                current_time = time.time()
                
                if detection and (current_time - last_detection_time) > detection_cooldown:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"\n🐱 [{timestamp}] CAT DETECTED! Similarity: {similarity:.3f}")
                    
                    self.detections.append({
                        'timestamp': timestamp,
                        'similarity': similarity
                    })
                    
                    last_detection_time = current_time
                
                elif similarity > 0.8:  # Show near-misses occasionally
                    if (current_time - last_detection_time) > detection_cooldown * 2:
                        print(f"🔍 Near-miss: {similarity:.3f} (threshold: {self.similarity_threshold})")
            
            time.sleep(0.1)  # Check 10 times per second
    
    def start_listening(self, cat_id=None):
        """Start real-time listening and detection."""
        if cat_id:
            self.target_cat_id = cat_id
            if not self.create_enrollment_from_dataset(cat_id):
                return False
        elif self.master_voiceprint is None:
            print("❌ No enrollment data available. Please specify a cat_id.")
            return False
        
        print(f"\n🎤 Starting real-time listening for cat: {self.target_cat_id}")
        print(f"📊 Using threshold: {self.similarity_threshold}")
        print("📢 Make some sounds or play cat audio near the microphone...")
        print("⌨️ Press Ctrl+C to stop\n")
        
        self.is_listening = True
        
        # Start detection thread
        detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        detection_thread.start()
        
        try:
            # Start audio stream
            with sd.InputStream(
                callback=self.audio_callback,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.hop_samples
            ):
                print("🟢 Listening... (Ctrl+C to stop)")
                while self.is_listening:
                    time.sleep(0.5)
                    
        except KeyboardInterrupt:
            print("\n⏹️ Stopping detection...")
        finally:
            self.stop_listening()
    
    def stop_listening(self):
        """Stop listening and show results."""
        self.is_listening = False
        print("\n📊 DETECTION SUMMARY")
        print("="*30)
        
        if self.detections:
            print(f"Total detections: {len(self.detections)}")
            for detection in self.detections[-5:]:  # Show last 5
                print(f"• {detection['timestamp']}: {detection['similarity']:.3f}")
        else:
            print("No detections during this session")
        
        print(f"\nTarget cat: {self.target_cat_id}")
        print(f"Threshold used: {self.similarity_threshold}")

def main():
    """Main function for real-time cat detection."""
    print("🐱 REAL-TIME CAT DETECTION SYSTEM")
    print("Using fine-tuned champion model")
    print("="*50)
    
    # Configuration
    model_path = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
    
    # Check if fine-tuned model exists
    if not os.path.exists(model_path):
        print(f"❌ Fine-tuned model not found: {model_path}")
        print("Please run finetune_champion_on_cats.py first!")
        return
    
    # Get available cats from dataset
    dataset_path = os.path.join('data', 'MyCatDetection', 'dataset')
    if os.path.exists(dataset_path):
        filepaths = glob.glob(os.path.join(dataset_path, '*.wav'))
        available_cats = sorted(list(set([os.path.basename(f).split('_')[1] for f in filepaths])))
        
        print(f"Available cats for detection: {available_cats[:10]}...")  # Show first 10
        
        # Choose a cat to detect
        target_cat = input(f"\nEnter cat ID to detect (e.g., {available_cats[0]}): ").strip() or available_cats[0]
        
        if target_cat not in available_cats:
            print(f"❌ Cat {target_cat} not found in dataset")
            return
        
        # Set detection threshold
        threshold_input = input("Enter detection threshold (0.90-0.99, default 0.95): ").strip()
        try:
            threshold = float(threshold_input) if threshold_input else 0.95
            threshold = max(0.5, min(0.99, threshold))  # Clamp to reasonable range
        except ValueError:
            threshold = 0.95
        
        # Create detector and start
        detector = RealTimeCatDetector(
            model_path=model_path,
            target_cat_id=target_cat,
            similarity_threshold=threshold
        )
        
        detector.start_listening(target_cat)
        
    else:
        print(f"❌ Dataset not found: {dataset_path}")

if __name__ == "__main__":
    main()
