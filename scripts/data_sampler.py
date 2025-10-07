# scripts/data_sampler.py

import random
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import json
import os

class BalancedSampler:
    def __init__(self, random_seed=42):
        random.seed(random_seed)
        np.random.seed(random_seed)
        
    def sample_case_data(self, case_id, config, original_metadata, synthetic_metadata):
        case_config = config[case_id]
        sampled_data = []
        
        # Real 데이터 샘플링
        if case_config["real"][1] > 0:
            real_dataset = case_config["real"][0]
            real_count   = case_config["real"][1]
            real_subset  = original_metadata[original_metadata['dataset'] == real_dataset]
            real_sampled = self._balanced_sample(real_subset, real_count)
            real_sampled['data_type'] = 'real'
            sampled_data.append(real_sampled)
        
        # Synthetic 데이터 샘플링
        syn_configs = self._parse_synthetic_config(case_config["syn"])
        for syn_dataset, syn_count, syn_ratio in syn_configs:
            syn_subset  = synthetic_metadata[synthetic_metadata['dataset'] == syn_dataset]
            syn_sampled = self._balanced_sample(syn_subset, syn_count)
            syn_sampled['data_type'] = 'synthetic'
            syn_sampled['syn_type']  = syn_dataset
            sampled_data.append(syn_sampled)
        
        case_data = pd.concat(sampled_data, ignore_index=True)
        case_data['case_id'] = case_id
        return case_data
    
    def _balanced_sample(self, data, target_count):
        emotions = data['emotion'].unique()
        per_emotion = target_count // len(emotions)
        remainder   = target_count % len(emotions)
        
        sampled_list = []
        for i, emo in enumerate(emotions):
            subset = data[data['emotion'] == emo]
            n = per_emotion + (1 if i < remainder else 0)
            if len(subset) >= n:
                samp = subset.sample(n=n, random_state=42)
            else:
                samp = subset.sample(n=n, replace=True, random_state=42)
            sampled_list.append(samp)
        
        return pd.concat(sampled_list, ignore_index=True)
    
    def _parse_synthetic_config(self, syn_config):
        parsed = []
        arr = syn_config
        for i in range(0, len(arr), 3):
            parsed.append((arr[i], arr[i+1], arr[i+2]))
        return parsed

if __name__ == '__main__':

    with open('../configs/test_configs.json', 'r') as f:
        configs = json.load(f)

    sampler = BalancedSampler(random_seed=42)
    os.makedirs('results/case_metadata', exist_ok=True)

    print("Starting case sampling...")
    for case_id, cfg in configs.items():
        samples = []

        # 1) Real 데이터 샘플링
        real_ds, real_count, _ = cfg['real']
        real_meta_fp = f"data/real_audio_metadata_{real_ds}.csv"
        real_df = pd.read_csv(real_meta_fp)
        real_sampled = sampler._balanced_sample(real_df, real_count)
        real_sampled['data_type'] = 'real'
        samples.append(real_sampled)

        # 2) Synthetic 데이터 샘플링
        syn_entries = sampler._parse_synthetic_config(cfg['syn'])
        for syn_ds, syn_count, _ in syn_entries:
            # '-'를 '_'로 바꿔 파일명 매칭
            syn_key = syn_ds.replace('-', '_')
            syn_meta_fp = f"data/synthetic_audio_metadata_{syn_key}.csv"
            syn_df = pd.read_csv(syn_meta_fp)
            syn_sampled = sampler._balanced_sample(syn_df, syn_count)
            syn_sampled['data_type'] = 'synthetic'
            samples.append(syn_sampled)

        # 3) 합치고 저장
        case_df = pd.concat(samples, ignore_index=True)
        case_df['case_id'] = case_id
        out_fp = f"results/case_metadata/{case_id}.csv"
        case_df.to_csv(out_fp, index=False)

        print(f" - {case_id}: real={real_count}, syn={[c for (_,c,_) in syn_entries]} → total {len(case_df)} rows saved to {out_fp}")

    print("Case sampling complete.")