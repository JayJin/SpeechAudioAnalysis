# services/batch_feature_service.py

import sys
from pathlib import Path
import os
import json
import logging
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import multiprocessing as mp

# 프로젝트 루트 추가
sys.path.append(str(Path(__file__).resolve().parent.parent))

mp.set_start_method('spawn', force=True)

from extract import (
    extract_prosodic_features,
    extract_voice_quality_features,
    extract_spectral_features,
    extract_formant_features
)


class BatchFeatureExtractor:
    def __init__(self, config, n_workers=None):
        cpu = mp.cpu_count()
        self.n_workers = n_workers or max(cpu - 1, 1)
        self.config = config
        self.logger = logging.getLogger(__name__)

    def extract_all_cases_features(self):
        from pathlib import Path
        meta_dir = Path('results') / 'case_metadata'
        case_files = list(meta_dir.glob('*.csv'))
        
        feature_groups = [
            ('[1/4]Prosodic',     'prosodic',       extract_prosodic_features),
            ('[2/4]Voice_Quality','voice_quality',  extract_voice_quality_features),
            ('[3/4]Spectral',     'spectral',       extract_spectral_features),
            ('[4/4]Formant',      'formant',        extract_formant_features),
        ]

        for label, feature_type, fn in feature_groups:
            self.logger.info(f"Starting {label}")
            for fp in case_files:
                case_id = fp.stem
                df = pd.read_csv(fp)
                self.logger.info(f"Loaded metadata for case {case_id}: {len(df)} rows")
                print(f"[DEBUG] {case_id}: df.shape={df.shape}, columns={list(df.columns)}")
                if df.empty:
                    print(f"[WARN] {case_id} is empty, skipping")
                    continue
                desc = f"{case_id}-{label}"
                tasks = [(case_id, row.to_dict(), feature_type) for _, row in df.iterrows()]
                print(f"[DEBUG] {case_id}: {len(tasks)} tasks")
                if tasks:
                    # 첫 task 수동 테스트
                    try:
                        test_res = self._process_single(tasks[0])
                        print(f"[DEBUG] First task success: {test_res is not None}")
                    except Exception as e:
                        print(f"[ERROR] First task failed: {e}")
                        continue
                results = []
                # ThreadPoolExecutor로 실행 (CPU 사용률 높이기 위해)
                with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
                    futures = [executor.submit(self._process_single, task) for task in tasks]
                    for future in tqdm(as_completed(futures), total=len(tasks), desc=desc, unit="file"):
                        try:
                            res = future.result()
                            results.append(res)
                        except Exception as e:
                            print(f"[ERROR] Task failed: {e}")
                            break

                # 결과 저장
                # res = (case_id, feature_type, feats_dict)  
                for cid, ftype, feats_list in self._group_results(results):
                    out_dir = Path(self.config['output']['output_dir']) / 'features'
                    out_dir.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(feats_list).to_csv(
                        out_dir / f"{ftype}_features_{cid}.csv", index=False
                    )
                    self.logger.info(f"Saved {cid}-{ftype}: {len(feats_list)} rows")

    @staticmethod
    def _process_single(task):
        case_id, row, feature_type = task
        extractor_map = {
            'prosodic': extract_prosodic_features,
            'voice_quality': extract_voice_quality_features,
            'spectral': extract_spectral_features,
            'formant': extract_formant_features
        }
        fn = extractor_map[feature_type]
        audio_path = row['file_path']

        feats = fn(audio_path)
        # 여기에 file_path 추가
        feats.update({
            'file_path': audio_path,
            'case_id': case_id,
            'emotion': row['emotion'],
            'data_type': row['data_type'],
            'dataset': row['dataset'],
            'actor': row['actor'],
            'language': row['language']
        })
        return case_id, feature_type, feats

    @staticmethod
    def _group_results(results):
        """
        results: list of (case_id, feature_type, feats_dict)
        return: dict mapping (case_id,feature_type) -> list of feats_dict
        """
        grouped = {}
        for cid, ftype, feats in results:
            grouped.setdefault((cid, ftype), []).append(feats)
        for (cid,ftype), feats_list in grouped.items():
            yield cid, ftype, feats_list


if __name__ == '__main__':
    # 로그 설정: 파일 + 콘솔
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/feature_extraction.log', mode='w'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    # 설정 로드
    with open('config.json', 'r') as f:
        config = json.load(f)

    # 실행
    extractor = BatchFeatureExtractor(config)
    extractor.extract_all_cases_features()
    logger.info("All case features extraction complete.")
