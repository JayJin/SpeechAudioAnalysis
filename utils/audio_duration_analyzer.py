import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from pathlib import Path
import logging

import os
import sys
from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parent.parent))
import json


def extract_duration_features(audio_path, sr=22050):
    """음성 길이 관련 특성 추출"""
    try:
        y, sr = librosa.load(audio_path, sr=sr)

        duration_features = {
            'duration_sec': len(y) / sr,
            'total_frames': len(y),
            'speech_rate': sr,  # sampling rate (frames per second)
            'silence_ratio': calculate_silence_ratio(y, sr),
            'voice_activity_ratio': 1 - calculate_silence_ratio(y, sr)
        }

        return duration_features
    except Exception as e:
        logging.error(f"Duration feature extraction failed for {audio_path}: {e}")
        return {
            'duration_sec': 0.0,
            'total_frames': 0,
            'speech_rate': 0.0,
            'silence_ratio': 1.0,
            'voice_activity_ratio': 0.0
        }


def calculate_silence_ratio(y, sr, threshold=0.01):
    """음성에서 무음 구간 비율 계산"""
    rms_energy = librosa.feature.rms(y=y)[0]
    silence_frames = np.sum(rms_energy < threshold)
    total_frames = len(rms_energy)
    return silence_frames / total_frames if total_frames > 0 else 1.0


def add_duration_to_existing_features(features_dir):
    """기존 feature CSV에 duration 특성 추가"""
    features_dir = Path(features_dir)

    for case_dir in features_dir.iterdir():
        if not case_dir.is_dir():
            continue

        case_id = case_dir.name
        print(f"Processing case {case_id}...")

        for csv_file in case_dir.glob("*.csv"):
            if "_with_duration.csv" in csv_file.name:
                continue  # 이미 처리된 파일 스킵

            feature_type = csv_file.stem.replace("_features", "")
            print(f"  - Adding duration to {feature_type}")

            df = pd.read_csv(csv_file)

            # file_path 컬럼 확인
            if 'file_path' not in df.columns:
                print(f"    Warning: No file_path column in {csv_file}")
                continue

            # duration 특성 추가
            duration_data = []
            for idx, row in df.iterrows():
                audio_path = row['file_path']
                if not os.path.exists(audio_path):
                    print(f"    Warning: Audio file not found: {audio_path}")
                    duration_features = {
                        'duration_sec': 0.0, 'total_frames': 0, 'speech_rate': 0.0,
                        'silence_ratio': 1.0, 'voice_activity_ratio': 0.0
                    }
                else:
                    duration_features = extract_duration_features(audio_path)

                duration_data.append(duration_features)

            # DataFrame에 duration 컬럼들 추가
            duration_df = pd.DataFrame(duration_data)
            df_combined = pd.concat([df, duration_df], axis=1)

            # 새 파일명으로 저장
            output_path = case_dir / f"{feature_type}_features_with_duration.csv"
            df_combined.to_csv(output_path, index=False)
            print(f"    Saved: {output_path} ({len(df_combined)} rows)")


if __name__ == '__main__':
    # 사용 예시
    import argparse

    parser = argparse.ArgumentParser(description="Add duration features to existing feature CSVs")
    parser.add_argument("--features_dir", default="results/features", 
                       help="Directory containing feature CSVs")

    args = parser.parse_args()

    if not os.path.exists(args.features_dir):
        print(f"Features directory not found: {args.features_dir}")
        exit(1)

    print(f"Adding duration features to CSVs in {args.features_dir}")
    add_duration_to_existing_features(args.features_dir)
    print("Duration feature addition complete!")