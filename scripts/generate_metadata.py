# scripts/generate_metadata.py

import os
import pandas as pd
from pathlib import Path
import re

# 감정 매핑 정의
EMOTION_MAPPING = {
    'ravdess': {'01': 'neutral', '03': 'happy', '04': 'sad', '05': 'angry', '06': 'fear', '07': 'disgust'},
    'cremad' : {'NEU': 'neutral', 'HAP': 'happy', 'SAD': 'sad', 'ANG': 'angry', 'FEA': 'fear', 'DIS': 'disgust'},
    'tess'   : {'neutral':'neutral','happy':'happy','sad':'sad','angry':'angry','fear':'fear','disgust':'disgust'},
    'savee'  : {'n':'neutral','h':'happy','sa':'sad','a':'angry','f':'fear','d':'disgust'},
    'emodb'  : {'N':'neutral','F':'happy','T':'sad','W':'angry','A':'fear','E':'disgust'}
}
TARGET_EMOTIONS = set(EMOTION_MAPPING['tess'].values())

class MetadataGenerator:
    def extract_cosyvoice_metadata(self, folder):
        metadata_list = []
        dataset_name = Path(folder).name
        files = list(Path(folder).glob('*.wav'))
        print(f"[{dataset_name}] {len(files)} files (COSYVOICE rule)")
        for wav in files:
            m = re.match(r'COSYVOICE_(?P<language>[^_]+)_(?P<origin>[^_]+)_(?P<prompt>[^_]+)_(?P<emotion>[^_]+)_(?P<actor>[^.]+)\.wav', wav.name)
            if not m:
                print(f"[{dataset_name}] [WARN] Unmatched filename: {wav.name}")
                continue
            language = m.group('language')
            origin = m.group('origin')
            prompt = m.group('prompt')
            emotion = m.group('emotion')
            actor = m.group('actor')
            metadata_list.append({
                'filename': wav.name,
                'file_path': str(wav),
                'dataset': dataset_name,
                'language': language,
                'origin_data': origin,
                'prompt': prompt,
                'emotion_raw': emotion,
                'emotion': emotion,
                'actor': actor
            })
        df = pd.DataFrame(metadata_list)
        print(f"[{dataset_name}] processed {len(df)} rows (COSYVOICE rule)")
        return df
    def __init__(self):
        self.emotion_mapping = EMOTION_MAPPING

    def extract_original_metadata(self, dataset_type, base_path):
        metadata_list = []
        base = Path(base_path)

        if dataset_type == 'ravdess':
            # 폴더 내 바로 wav 파일
            for wav in base.glob('*.wav'):
                # 예시: 01-01-01-01-01-01-01.wav
                parts = wav.stem.split('-')
                if len(parts) < 3:
                    continue
                code = parts[2]
                emo = self.emotion_mapping['ravdess'].get(code)
                if emo:
                    actor_id = parts[6] if len(parts) > 6 else 'unknown'
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'ravdess','actor':actor_id,
                        'emotion_raw':code,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'cremad':
            for wav in base.glob('*.wav'):
                parts = wav.stem.split('_')
                if len(parts) < 3:
                    continue
                code = parts[2]
                emo = self.emotion_mapping['cremad'].get(code)
                if emo:
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'cremad','actor':parts[0],
                        'emotion_raw':code,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'tess':
            for wav in base.glob('*.wav'):
                # 예시: OAF_bite_neutral.wav, YAF_read_disgust.wav
                parts = wav.stem.split('_')
                if len(parts) < 3:
                    continue
                raw = parts[2].lower()
                emo = self.emotion_mapping['tess'].get(raw)
                if emo:
                    actor = parts[0]
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'tess','actor':actor,
                        'emotion_raw':raw,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'savee':
            for wav in base.glob('*.wav'):
                parts = wav.stem.lower().split('_')
                if len(parts)<2: continue
                actor = parts[0]
                code_full = parts[1]
                raw = code_full[0]
                emo = self.emotion_mapping['savee'].get(raw)
                if emo:
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'savee','actor':actor,
                        'emotion_raw':raw,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'emodb':
            for wav in base.glob('*.wav'):
                # 예시: 03a02.wav, 15e03.wav 등
                if len(wav.stem) < 3:
                    continue
                raw = wav.stem[2].upper()
                emo = self.emotion_mapping['emodb'].get(raw)
                if emo:
                    actor = wav.stem[:2]
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'emodb','actor':actor,
                        'emotion_raw':raw,'emotion':emo,'language':'de'
                    })

        df = pd.DataFrame(metadata_list)
        print(f"[{dataset_type}] files: {len(metadata_list)} rows")
        return df

    def extract_synthetic_metadata(self, syn_type, base_path):
        metadata_list = []
        base = Path(base_path)
        for lang_dir in base.iterdir():
            if not lang_dir.is_dir(): continue
            language = lang_dir.name
            wavs = list(lang_dir.glob('*.wav'))
            print(f"[{syn_type}] {language}: {len(wavs)} files")
            for wav in wavs:
                m = re.match(r'.*_(?P<raw>CRE|RAV)_[^_]+_(?P<emo>[a-zA-Z]+)_.*_p(?P<actor>\d+)$', wav.stem)
                if not m: continue
                raw_data = m.group('raw').lower()
                emo_raw = m.group('emo').lower()
                if emo_raw not in TARGET_EMOTIONS: continue
                actor = m.group('actor')[-2:]
                metadata_list.append({
                    'filename':wav.name,'file_path':str(wav),
                    'dataset':syn_type,'raw_data':raw_data,
                    'language':language,'emotion_raw':emo_raw,
                    'emotion':emo_raw,'actor':actor
                })
        df = pd.DataFrame(metadata_list)
        print(f"[{syn_type}] processed {len(df)} rows")
        return df

if __name__ == '__main__':
    mg = MetadataGenerator()
    outputs = {}

    # 실제 경로 사용 (config.json 기준)
    base_path = 'data/datasets/target'
    for folder in Path(base_path).iterdir():
        if not folder.is_dir():
            continue
        dataset_name = folder.name.lower()
        files = list(folder.glob('*.wav'))
        # real/synthetic 구분
        if dataset_name in ['ravdess', 'cremad', 'tess', 'savee', 'emodb']:
            df = mg.extract_original_metadata(dataset_name, str(folder))
            outputs[f"data/metadata/real_audio_metadata_{folder.name}.csv"] = df
        else:
            # synthetic: COSYVOICE 네이밍 규칙 적용
            df = mg.extract_cosyvoice_metadata(str(folder))
            outputs[f"data/metadata/synthetic_audio_metadata_{folder.name}.csv"] = df

    # 저장 경로 변경: data/metadata
    os.makedirs('data/metadata', exist_ok=True)
    print("\nSaving CSVs:")
    for fp, df in outputs.items():
        # 파일 경로를 data/metadata로 변경
        out_fp = os.path.join('data/metadata', os.path.basename(fp))
        df.to_csv(out_fp, index=False)
        print(f" - {out_fp}: {len(df)} rows")

    print("\nMetadata generation complete!")
