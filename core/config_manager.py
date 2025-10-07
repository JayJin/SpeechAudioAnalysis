import json
import os
from pathlib import Path
from typing import Dict, Any

class ConfigManager:
    """설정 파일 관리 클래스"""
    
    def __init__(self, config_path: str = 'config.json'):
        self.config_path = config_path
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """설정 파일 로드 또는 기본 설정 생성"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """기본 설정 반환"""
        return {
            'data': {
                'real_metadata_path': 'data/real_audio_metadata.csv',
                'synthetic_metadata_path': 'data/synthetic_audio_metadata.csv',
                'audio_base_path': 'data/audio'
            },
            'processing': {
                'sample_rate': 22050,
                'batch_size': 100,
                'cache_features': True
            },
            'features': {
                'prosodic_features': True,
                'voice_quality_features': True,
                'spectral_features': True,
                'formant_features': True
            },
            'analysis': {
                'statistical_tests': True,
                'emotion_specific_analysis': True,
                'generate_plots': True,
                'save_intermediate_results': True
            },
            'output': {
                'output_dir': 'results',
                'save_cache': True,
                'plot_format': 'png'
            }
        }
    
    def get_config(self) -> Dict[str, Any]:
        """설정 반환"""
        return self.config
    
    def save_config(self, config_path: str = None):
        """설정 파일 저장"""
        path = config_path or self.config_path
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
