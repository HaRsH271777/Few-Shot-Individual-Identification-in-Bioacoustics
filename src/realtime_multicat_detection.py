# src/realtime_multicat_detection.py
"""
Real-time multi-cat identification system - detects ANY cat from the dataset.
No need to specify which cat - it identifies which cat is making the sound!
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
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
import random

class MultiCatIdentifier:
    """Real-time identification of multiple cats from dataset."""
    
    def __init__(self, model_path, detection_threshold=0.92, min_files_per_cat=8):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.detection_threshold = detection_threshold
        self.min_files_per_cat = min_files_per_cat
        
        # Audio parameters
        self.sample_rate = 22050
        self.window_duration = 2.94
        self.hop_duration = 1.0
        self.window_samples = int(self.window_duration * self.sample_rate)
        self.hop_samples = int(self.hop_duration * self.sample_rate)
        
        # Rolling buffer for audio
        self.buffer_size = self.window_samples * 2
        self.audio_buffer = deque(maxlen=self.buffer_size)
        
        # Detection state
        self.is_listening = False
        self.detections = []
        
        # Cat enrollment data
        self.cat_voiceprints = {}
        self.cat_info = {}
        
        # Load model and prepare cats
        self.load_model()
        self.prepare_cat_enrollments()
        
        print(f"🎤 Multi-Cat Identifier ready!")
        print(f"📊 Detection threshold: {self.detection_threshold}")
        print(f"🐱 Enrolled cats: {len(self.cat_voiceprints)}")
        print(f"🖥️ Device: {self.device}")
    
    def load_model(self):
        """Load the enhanced fine-tuned model."""
        print(f"Loading enhanced model from {self.model_path}...")
        self.model = DualInputNet(embedding_dim=64)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        print("✅ Enhanced model loaded successfully")
    
    def prepare_cat_enrollments(self):
        """Pre-enroll all cats from the dataset."""
        dataset_path = os.path.join('data', 'MyCatDetection', 'dataset')
        
        print("\n📝 Preparing cat enrollments...")
        
        # Load dataset
        filepaths = glob.glob(os.path.join(dataset_path, '*.wav'))
        individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
        df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
        
        # Filter cats with sufficient files
        cat_counts = df['cat_id'].value_counts()
        valid_cats = cat_counts[cat_counts >= self.min_files_per_cat].index
        df_filtered = df[df['cat_id'].isin(valid_cats)]
        
        print(f"Found {len(valid_cats)} cats with ≥{self.min_files_per_cat} files each")
        
        # Create enrollment for each valid cat
        with torch.no_grad():
            for cat_id in valid_cats:
                cat_files = df_filtered[df_filtered['cat_id'] == cat_id]['file_path'].tolist()
                
                # Sample files for enrollment (use 30% of available files, min 3, max 8)
                n_enroll = min(max(3, len(cat_files) // 3), 8)
                enroll_files = random.sample(cat_files, n_enroll)
                
                # Generate embeddings
                embeddings = []
                for filepath in enroll_files:
                    try:
                        freq, time = generate_spectrograms(filepath)
                        freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(self.device)
                        time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(self.device)
                        
                        embedding, _ = self.model(freq_tensor, time_tensor)
                        embeddings.append(embedding.cpu().numpy().flatten())
                    except Exception as e:
                        continue
                
                if embeddings:
                    # Create master voiceprint for this cat
                    master_voiceprint = np.mean(embeddings, axis=0)
                    self.cat_voiceprints[cat_id] = master_voiceprint
                    self.cat_info[cat_id] = {
                        'total_files': len(cat_files),
                        'enrolled_files': len(embeddings),
                        'confidence': min(1.0, len(embeddings) / 5.0)  # Confidence based on enrollment data
                    }
                    
                    print(f"✓ Enrolled cat {cat_id}: {len(embeddings)} files")
                
        print(f"✅ Successfully enrolled {len(self.cat_voiceprints)} cats")
        
        # Show enrollment summary
        print("\n📋 ENROLLMENT SUMMARY:")
        for cat_id in sorted(self.cat_voiceprints.keys()):
            info = self.cat_info[cat_id]
            print(f"  {cat_id}: {info['enrolled_files']} files (confidence: {info['confidence']:.1f})")
    
    def audio_callback(self, indata, frames, time, status):
        """Callback for real-time audio input."""
        if status:
            print(f"Audio status: {status}")
        
        # Add new audio to buffer
        audio_data = indata[:, 0]  # Take first channel
        self.audio_buffer.extend(audio_data)
    
    def process_audio_window(self, audio_window):
        """Process audio window and identify which cat (if any)."""
        if len(audio_window) < self.window_samples:
            return None, 0.0, None
        
        # Ensure correct length
        audio_window = audio_window[:self.window_samples]
        
        try:
            # Save to temporary file for processing
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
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
                
                # Compare against all cat voiceprints
                best_cat = None
                best_similarity = 0.0
                all_similarities = {}
                
                for cat_id, voiceprint in self.cat_voiceprints.items():
                    similarity = np.dot(embedding_np, voiceprint) / (
                        np.linalg.norm(embedding_np) * np.linalg.norm(voiceprint)
                    )
                    all_similarities[cat_id] = similarity
                    
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_cat = cat_id
                
                # Apply detection threshold
                detection = best_similarity > self.detection_threshold
                
                return detection, best_similarity, best_cat
                
        except Exception as e:
            # Silent fail for real-time processing
            pass
            
        return None, 0.0, None
    
    def detection_loop(self):
        """Main detection loop running in separate thread."""
        print("🔍 Multi-cat detection loop started")
        last_detection_time = 0
        detection_cooldown = 3.0  # Seconds between detection announcements
        
        while self.is_listening:
            if len(self.audio_buffer) >= self.window_samples:
                # Get audio window from buffer
                audio_window = np.array(list(self.audio_buffer)[-self.window_samples:])
                
                # Process for detection
                detection, similarity, detected_cat = self.process_audio_window(audio_window)
                
                current_time = time.time()
                
                if detection and detected_cat and (current_time - last_detection_time) > detection_cooldown:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    confidence = self.cat_info[detected_cat]['confidence']
                    
                    print(f"\\n🐱 [{timestamp}] CAT IDENTIFIED: {detected_cat}")
                    print(f"   📊 Similarity: {similarity:.3f}")
                    print(f"   🎯 Confidence: {confidence:.1f}")
                    print(f"   📁 Training files: {self.cat_info[detected_cat]['enrolled_files']}")
                    
                    self.detections.append({
                        'timestamp': timestamp,
                        'cat_id': detected_cat,
                        'similarity': similarity,
                        'confidence': confidence
                    })
                    
                    last_detection_time = current_time
                
                elif similarity > self.detection_threshold * 0.85:  # Show near-misses
                    if (current_time - last_detection_time) > detection_cooldown * 2:
                        print(f"🔍 Near-miss: {detected_cat} - {similarity:.3f} (threshold: {self.detection_threshold})")
            
            time.sleep(0.1)  # Check 10 times per second
    
    def start_listening(self):
        """Start real-time multi-cat identification."""
        print(f"\\n🎤 STARTING MULTI-CAT IDENTIFICATION")
        print(f"📊 Detection threshold: {self.detection_threshold}")
        print(f"🐱 Ready to identify any of {len(self.cat_voiceprints)} enrolled cats")
        print("📢 Make cat sounds near the microphone or play cat audio...")
        print("⌨️ Press Ctrl+C to stop\\n")
        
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
                print("🟢 Listening for cats... (Ctrl+C to stop)")
                while self.is_listening:
                    time.sleep(0.5)
                    
        except KeyboardInterrupt:
            print("\\n⏹️ Stopping detection...")
        finally:
            self.stop_listening()
    
    def stop_listening(self):
        """Stop listening and show results."""
        self.is_listening = False
        print("\\n📊 DETECTION SUMMARY")
        print("="*50)
        
        if self.detections:
            print(f"Total detections: {len(self.detections)}")
            print("\\nDetected cats:")
            
            # Group detections by cat
            cat_detections = {}
            for detection in self.detections:
                cat_id = detection['cat_id']
                if cat_id not in cat_detections:
                    cat_detections[cat_id] = []
                cat_detections[cat_id].append(detection)
            
            # Show summary
            for cat_id, detections in cat_detections.items():
                avg_similarity = np.mean([d['similarity'] for d in detections])
                print(f"  🐱 {cat_id}: {len(detections)} detections (avg similarity: {avg_similarity:.3f})")
            
            # Show recent detections
            print("\\nRecent detections:")
            for detection in self.detections[-5:]:
                print(f"  • {detection['timestamp']}: {detection['cat_id']} ({detection['similarity']:.3f})")
        else:
            print("No cats detected during this session")
            print("💡 Try:")
            print("  - Playing cat audio files from the dataset")
            print("  - Lowering detection threshold")
            print("  - Making sounds near the microphone")
        
        print(f"\\nEnrolled cats: {list(self.cat_voiceprints.keys())}")
        print(f"Detection threshold: {self.detection_threshold}")

def main():
    """Main function for multi-cat identification."""
    print("🐱 REAL-TIME MULTI-CAT IDENTIFICATION SYSTEM")
    print("="*60)
    
    # Check for enhanced model first
    enhanced_model_path = os.path.join('models', 'embedding_net_champion_cats_enhanced.pth')
    regular_model_path = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
    
    if os.path.exists(enhanced_model_path):
        model_path = enhanced_model_path
        print("Using ENHANCED fine-tuned model 🔥")
    elif os.path.exists(regular_model_path):
        model_path = regular_model_path
        print("Using regular fine-tuned model")
    else:
        print("❌ No fine-tuned model found!")
        print("Please run enhanced training first: python src/train_champion_cats_enhanced.py")
        return
    
    # Set detection threshold
    threshold_input = input("\\nEnter detection threshold (0.85-0.95, default 0.92): ").strip()
    try:
        threshold = float(threshold_input) if threshold_input else 0.92
        threshold = max(0.5, min(0.99, threshold))  # Clamp to reasonable range
    except ValueError:
        threshold = 0.92
    
    print(f"\\nInitializing multi-cat identifier...")
    
    # Create and start the identifier
    identifier = MultiCatIdentifier(
        model_path=model_path,
        detection_threshold=threshold
    )
    
    identifier.start_listening()

if __name__ == "__main__":
    main()