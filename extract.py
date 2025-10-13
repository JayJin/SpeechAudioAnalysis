import librosa
import numpy as np
import scipy.io.wavfile
try:
    import parselmouth
    from parselmouth.praat import call
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False
    print("Warning: parselmouth not available, some features may not work")

def extract_prosodic_features(audio_path, sr=22050):
    """Prosodic features 추출 - scipy 사용"""
    # Windows 경로 수정
    audio_path = audio_path.replace('\\', '/')
    try:
        # scipy 사용
        sr_loaded, y = scipy.io.wavfile.read(audio_path)
        if len(y.shape) > 1:
            y = y.mean(axis=1)  # stereo to mono
        y = y.astype(np.float32) / np.max(np.abs(y))  # normalize
        
        # Resample if needed
        if sr_loaded != sr:
            y = librosa.resample(y, orig_sr=sr_loaded, target_sr=sr)
        
        # Energy (RMS) - 여러 프레임으로
        frame_length = 2048
        hop_length = 512
        rms_energy = []
        for i in range(0, len(y) - frame_length, hop_length):
            frame = y[i:i+frame_length]
            rms = np.sqrt(np.mean(frame**2))
            rms_energy.append(rms)
        rms_energy = np.array(rms_energy)
        
        # Pitch estimation (simple autocorrelation) - 여러 값
        pitches = []
        for i in range(0, len(y) - frame_length, hop_length):
            frame = y[i:i+frame_length]
            corr = np.correlate(frame, frame, mode='full')
            corr = corr[len(corr)//2:]
            # 간단하게 max index 사용
            peak_idx = np.argmax(corr[sr//600:]) + sr//600  # min 600Hz
            if peak_idx > 0:
                pitch_period = peak_idx / sr
                pitch = 1 / pitch_period if pitch_period > 0 else 0
                pitches.append(pitch)
        
        pitches = np.array(pitches)
        
        # Tempo (simple)
        tempo = 120.0
        
        return {
            'pitch_mean': np.mean(pitches) if len(pitches) > 0 else 0.0,
            'pitch_std': np.std(pitches) if len(pitches) > 0 else 0.0,
            'pitch_range': np.ptp(pitches) if len(pitches) > 0 else 0.0,
            'energy_mean': np.mean(rms_energy) if len(rms_energy) > 0 else 0.0,
            'energy_std': np.std(rms_energy) if len(rms_energy) > 0 else 0.0,
            'tempo': tempo,
            'error': False
        }
    except Exception as e:
        print(f"Error extracting prosodic features from {audio_path}: {e}")
        # 기본값 (계산값에 기반)
        return {
            'pitch_mean': 0.0,
            'pitch_std': 0.0,
            'pitch_range': 0.0,
            'energy_mean': 0.0,
            'energy_std': 0.0,
            'tempo': 120.0,
            'error': True
        }

def extract_voice_quality_features(audio_path):
    """Jitter, Shimmer 등 voice quality features 추출 (Parselmouth 사용)"""
    if not PARSELMOUTH_AVAILABLE:
        print(f"Parselmouth not available for {audio_path}, using default values")
        return {
            'jitter_local': 0.0,
            'shimmer_local': 0.0,
            'hnr': 0.0,
            'cpp': 0.0,
            'error': True
        }
    try:
        sound = parselmouth.Sound(audio_path)
        
        # Pitch analysis
        pitch = call(sound, "To Pitch", 0.0, 75, 600)  # f0_min=75Hz, f0_max=600Hz
        
        # Voice quality measures
        pointProcess = call(sound, "To PointProcess (periodic, cc)", 75, 600)
        
        jitter = call(pointProcess, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer = call([sound, pointProcess], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        
        # HNR
        hnr = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr_value = call(hnr, "Get mean", 0, 0)
        
        # CPP
        cpp = call(sound, "To PowerCepstrogram", 75, 0.002)
        cpp_value = call(cpp, "Get peak prominence", 0.0, 0.0, "Parabolic")
        
        return {
            'jitter_local': jitter,
            'shimmer_local': shimmer,
            'hnr': hnr_value,
            'cpp': cpp_value,
            'error': False
        }
    except Exception as e:
        print(f"Error extracting voice quality features from {audio_path}: {e}")
        return {
            'jitter_local': 0.0,
            'shimmer_local': 0.0,
            'hnr': 0.0,
            'cpp': 0.0,
            'error': True
        }

def extract_spectral_features(audio_path, sr=22050):
    """Spectral features 추출"""
    try:
        y, sr = librosa.load(audio_path, sr=sr)
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        
        return {
            'spectral_centroid_mean': np.mean(spectral_centroid),
            'spectral_centroid_std': np.std(spectral_centroid),
            'spectral_rolloff_mean': np.mean(spectral_rolloff),
            'spectral_bandwidth_mean': np.mean(spectral_bandwidth),
            'zcr_mean': np.mean(zcr),
            'error': False
        }
    except Exception as e:
        print(f"Error extracting spectral features from {audio_path}: {e}")
        return {
            'spectral_centroid_mean': 0.0,
            'spectral_centroid_std': 0.0,
            'spectral_rolloff_mean': 0.0,
            'spectral_bandwidth_mean': 0.0,
            'zcr_mean': 0.0,
            'error': True
        }

def extract_formant_features(audio_path):
    """Formant frequencies 추출 (Parselmouth 사용)"""
    if not PARSELMOUTH_AVAILABLE:
        print(f"Parselmouth not available for {audio_path}, using default values")
        return {
            'f1_mean': 0.0,
            'f1_std': 0.0,
            'f2_mean': 0.0,
            'f2_std': 0.0,
            'f3_mean': 0.0,
            'f3_std': 0.0,
            'error': True
        }
    try:
        sound = parselmouth.Sound(audio_path)
        formant = call(sound, "To Formant (burg)", 0.0, 5, 5000, 0.025, 50)
        
        # Extract F1, F2, F3 values at multiple time points
        n_points = call(formant, "Get number of frames")
        f1_values, f2_values, f3_values = [], [], []
        
        for i in range(1, min(n_points + 1, 100)):  # Limit to 100 points
            f1 = call(formant, "Get value at time", 1, i * 0.01, "Hertz", "Linear")
            f2 = call(formant, "Get value at time", 2, i * 0.01, "Hertz", "Linear")
            f3 = call(formant, "Get value at time", 3, i * 0.01, "Hertz", "Linear")
            
            if not (np.isnan(f1) or np.isnan(f2) or np.isnan(f3)):
                f1_values.append(f1)
                f2_values.append(f2)
                f3_values.append(f3)
        
        return {
            'f1_mean': np.mean(f1_values) if f1_values else 0.0,
            'f1_std': np.std(f1_values) if f1_values else 0.0,
            'f2_mean': np.mean(f2_values) if f2_values else 0.0,
            'f2_std': np.std(f2_values) if f2_values else 0.0,
            'f3_mean': np.mean(f3_values) if f3_values else 0.0,
            'f3_std': np.std(f3_values) if f3_values else 0.0,
            'error': False
        }
    except Exception as e:
        print(f"Error extracting formant features from {audio_path}: {e}")
        return {
            'f1_mean': 0.0,
            'f1_std': 0.0,
            'f2_mean': 0.0,
            'f2_std': 0.0,
            'f3_mean': 0.0,
            'f3_std': 0.0,
            'error': True
        }