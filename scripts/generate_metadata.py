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
    def __init__(self):
        self.emotion_mapping = EMOTION_MAPPING

    def extract_original_metadata(self, dataset_type, base_path):
        metadata_list = []
        base = Path(base_path)

        if dataset_type == 'ravdess':
            for d in base.glob('Actor_*'):
                actor_id = d.name.split('_')[1]
                for wav in d.glob('*.wav'):
                    code = wav.stem.split('-')[2]
                    emo = self.emotion_mapping['ravdess'].get(code)
                    if emo:
                        metadata_list.append({
                            'filename':wav.name,'file_path':str(wav),
                            'dataset':'ravdess','actor':actor_id,
                            'emotion_raw':code,'emotion':emo,'language':'en'
                        })

        elif dataset_type == 'cremad':
            for wav in base.glob('*.wav'):
                parts = wav.stem.split('_')
                code = parts[2]
                emo = self.emotion_mapping['cremad'].get(code)
                if emo:
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'cremad','actor':parts[0],
                        'emotion_raw':code,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'tess':
            # TESS: .../TESS Toronto emotional speech set data/{EMO}_.../*.wav
            for wav in base.rglob('*.wav'):
                emo_folder = wav.parent.name.lower()
                # e.g. 'oaf_angry' -> split '_'[-1] = 'angry'
                raw = emo_folder.split('_')[-1]
                emo = self.emotion_mapping['tess'].get(raw)
                if emo:
                    # actor: from filename prefix before first '_'
                    actor = wav.stem.split('_')[0]
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'tess','actor':actor,
                        'emotion_raw':raw,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'savee':
            # SAVEE: .../ALL/*.wav, filename 'DC_a01.wav'
            for wav in base.rglob('*.wav'):
                parts = wav.stem.lower().split('_')
                if len(parts)<2: continue
                actor = parts[0]            # 'dc'
                code_full = parts[1]        # 'a01'
                raw = code_full[0]          # 'a'
                emo = self.emotion_mapping['savee'].get(raw)
                if emo:
                    metadata_list.append({
                        'filename':wav.name,'file_path':str(wav),
                        'dataset':'savee','actor':actor,
                        'emotion_raw':raw,'emotion':emo,'language':'en'
                    })

        elif dataset_type == 'emodb':
            for wav in base.glob('wav/*.wav'):
                # EMO-DB: filename e.g. '03a02.wav' emotion at index 2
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

    # 원본
    outputs['data/real_audio_metadata_ravdess.csv'] = mg.extract_original_metadata('ravdess', '../datasets/test/ravdess')
    outputs['data/real_audio_metadata_cremad.csv']  = mg.extract_original_metadata('cremad',  '../datasets/test/cremad/AudioWAV')
    outputs['data/real_audio_metadata_tess.csv']   = mg.extract_original_metadata('tess',   '../datasets/test/tess/TESS Toronto emotional speech set data')
    outputs['data/real_audio_metadata_savee.csv']  = mg.extract_original_metadata('savee',  '../datasets/test/savee/ALL')
    outputs['data/real_audio_metadata_emodb.csv']  = mg.extract_original_metadata('emodb',  '../datasets/test/emodb')

    # 합성
    outputs['data/synthetic_audio_metadata_CC_en.csv'] = mg.extract_synthetic_metadata('CC-en', '../datasets/test/CC')
    outputs['data/synthetic_audio_metadata_CC_ko.csv'] = mg.extract_synthetic_metadata('CC-ko', '../datasets/test/CC')
    outputs['data/synthetic_audio_metadata_CR_en.csv'] = mg.extract_synthetic_metadata('CR-en', '../datasets/test/CR')
    outputs['data/synthetic_audio_metadata_CR_ko.csv'] = mg.extract_synthetic_metadata('CR-ko', '../datasets/test/CR')
    outputs['data/synthetic_audio_metadata_SR_en.csv'] = mg.extract_synthetic_metadata('SR-en', '../datasets/test/SR')

    # 저장
    os.makedirs('data', exist_ok=True)
    print("\nSaving CSVs:")
    for fp, df in outputs.items():
        df.to_csv(fp, index=False)
        print(f" - {fp}: {len(df)} rows")

    print("\nMetadata generation complete!")
