import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

def extract_prosodic_features(audio_path, sr=22050):
    """Prosodic features 추출"""
    y, sr = librosa.load(audio_path, sr=sr)
    
    # Pitch extraction
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr, threshold=0.1)
    pitch_values = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t] if magnitudes[index, t] > 0 else 0
        if pitch > 0:
            pitch_values.append(pitch)
    
    # Energy extraction
    rms_energy = librosa.feature.rms(y=y)[0]
    
    # Tempo and rhythm
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    
    return {
        'pitch_mean': np.mean(pitch_values) if pitch_values else 0,
        'pitch_std': np.std(pitch_values) if pitch_values else 0,
        'pitch_range': np.ptp(pitch_values) if pitch_values else 0,
        'energy_mean': np.mean(rms_energy),
        'energy_std': np.std(rms_energy),
        'tempo': tempo
    }

def extract_voice_quality_features(audio_path):
    """Jitter, Shimmer 등 voice quality features 추출 (Parselmouth 사용)"""
    sound = parselmouth.Sound(audio_path)
    
    # Pitch analysis
    pitch = call(sound, "To Pitch", 0.0, 75, 600)  # f0_min=75Hz, f0_max=600Hz
    
    # Voice quality measures
    pointProcess = call(sound, "To PointProcess (periodic, cc)", 75, 600)
    
    jitter = call(pointProcess, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([sound, pointProcess], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    
    return {
        'jitter': jitter,
        'shimmer': shimmer
    }

def extract_spectral_features(audio_path, sr=22050):
    """Spectral features 추출"""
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
        'zcr_mean': np.mean(zcr)
    }

def extract_formant_features(audio_path):
    """Formant frequencies 추출 (Parselmouth 사용)"""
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
        'f1_mean': np.mean(f1_values) if f1_values else 0,
        'f1_std': np.std(f1_values) if f1_values else 0,
        'f2_mean': np.mean(f2_values) if f2_values else 0,
        'f2_std': np.std(f2_values) if f2_values else 0,
        'f3_mean': np.mean(f3_values) if f3_values else 0,
        'f3_std': np.std(f3_values) if f3_values else 0
    }