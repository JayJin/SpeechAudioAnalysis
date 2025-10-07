# services/tsne_visualization_service.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import os
import json
import logging
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

TARGET_EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']

class TSNEVisualizationService:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.tsne_configs = {
            'overview': {'perplexity': 30, 'n_iter': 1000, 'random_state': 42},
            'detailed': {'perplexity': 50, 'n_iter': 2000, 'random_state': 42},
            'fine_grained': {'perplexity': 100, 'n_iter': 3000, 'random_state': 42}
        }

    def load_all_features(self):
        """모든 케이스의 특성 데이터를 통합하여 로드"""
        features_dir = Path(self.config['output']['output_dir']) / 'features'
        all_data = []

        for case_dir in features_dir.iterdir():
            if not case_dir.is_dir():
                continue

            case_id = case_dir.name
            self.logger.info(f"Loading features for case {case_id}")

            # 각 특성 타입별로 데이터 로드
            case_features = {}
            for feature_type in ['prosodic', 'voice_quality', 'spectral', 'formant']:
                feature_file = case_dir / f"{feature_type}_features_with_duration.csv"
                if not feature_file.exists():
                    feature_file = case_dir / f"{feature_type}_features.csv"

                if feature_file.exists():
                    df = pd.read_csv(feature_file)
                    # 수치 컬럼만 선택
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    for col in numeric_cols:
                        case_features[f"{feature_type}_{col}"] = df[col].values

                    # 메타데이터 컬럼 저장 (첫 번째 특성 파일에서만)
                    if not case_features.get('meta_saved'):
                        for meta_col in ['case_id', 'emotion', 'data_type', 'dataset', 'actor', 'language']:
                            if meta_col in df.columns:
                                case_features[meta_col] = df[meta_col].values
                        case_features['meta_saved'] = True

            # DataFrame으로 변환하여 추가
            if case_features:
                case_df = pd.DataFrame(case_features)
                case_df.drop('meta_saved', axis=1, errors='ignore')
                all_data.append(case_df)

        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            self.logger.info(f"Combined features: {len(combined_df)} samples, {len(combined_df.columns)} columns")
            return combined_df
        else:
            self.logger.error("No feature data found")
            return pd.DataFrame()

    def generate_comprehensive_tsne_analysis(self, all_features_data=None):
        """포괄적 t-SNE 분석 생성"""
        if all_features_data is None:
            all_features_data = self.load_all_features()

        if all_features_data.empty:
            self.logger.error("No data available for t-SNE analysis")
            return {}

        self.logger.info("Starting comprehensive t-SNE analysis...")

        tsne_results = {
            'dimension_1_data_type': self._tsne_by_data_type(all_features_data),
            'dimension_2_emotions': self._tsne_by_emotions(all_features_data),
            'dimension_3_datasets': self._tsne_by_datasets(all_features_data),
            'dimension_4_languages': self._tsne_by_languages(all_features_data),
            'dimension_5_synthesis_methods': self._tsne_by_synthesis_methods(all_features_data),
            'dimension_6_case_clusters': self._tsne_by_case_clusters(all_features_data)
        }

        # 결과 저장
        output_dir = Path(self.config['output']['output_dir']) / 'tsne_analysis'
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / 'tsne_results.json', 'w') as f:
            # numpy arrays는 직렬화할 수 없으므로 제외
            serializable_results = {}
            for key, value in tsne_results.items():
                serializable_results[key] = {
                    k: v for k, v in value.items() 
                    if k not in ['embeddings']  # embeddings 제외
                }
            json.dump(serializable_results, f, indent=2, default=str)

        return tsne_results

    def _get_feature_columns(self, data):
        """수치형 특성 컬럼 선택"""
        meta_columns = ['case_id', 'emotion', 'data_type', 'dataset', 'actor', 'language', 'file_path']
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        feature_cols = [col for col in numeric_cols if col not in meta_columns]
        return feature_cols

    def _tsne_by_data_type(self, data):
        """데이터 타입별 t-SNE (Real vs Synthetic)"""
        self.logger.info("Generating t-SNE by data type...")

        feature_columns = self._get_feature_columns(data)
        X = data[feature_columns].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)

        tsne = TSNE(**self.tsne_configs['overview'])
        X_embedded = tsne.fit_transform(X_scaled)

        # 시각화
        plt.figure(figsize=(12, 8))
        colors = {'real': 'blue', 'synthetic': 'red'}

        for data_type in data['data_type'].unique():
            mask = data['data_type'] == data_type
            plt.scatter(X_embedded[mask, 0], X_embedded[mask, 1], 
                       c=colors.get(data_type, 'gray'), label=data_type, alpha=0.6)

        plt.title('t-SNE: Real vs Synthetic Speech Features')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')  
        plt.legend()
        plt.tight_layout()

        plot_path = Path(self.config['output']['output_dir']) / 'tsne_data_type.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        return {
            'embeddings': X_embedded,
            'plot_path': str(plot_path),
            'separation_score': self._calculate_separation_score(X_embedded, data['data_type'])
        }

    def _tsne_by_emotions(self, data):
        """감정별 t-SNE 분석"""
        self.logger.info("Generating t-SNE by emotions...")

        feature_columns = self._get_feature_columns(data)
        X = data[feature_columns].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)

        tsne = TSNE(**self.tsne_configs['detailed'])
        X_embedded = tsne.fit_transform(X_scaled)

        # 감정별 색상 맵
        emotion_colors = {
            'neutral': 'gray', 'happy': 'yellow', 'sad': 'blue',
            'angry': 'red', 'fear': 'purple', 'disgust': 'green'
        }

        plt.figure(figsize=(15, 10))

        for emotion in TARGET_EMOTIONS:
            mask = data['emotion'] == emotion
            if mask.sum() > 0:
                plt.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                           c=emotion_colors[emotion], label=emotion, alpha=0.6, s=50)

        plt.title('t-SNE: Speech Features by Emotions')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()

        plot_path = Path(self.config['output']['output_dir']) / 'tsne_emotions.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        return {
            'embeddings': X_embedded,
            'plot_path': str(plot_path),
            'emotion_clustering_score': self._calculate_emotion_clustering_score(X_embedded, data['emotion'])
        }

    def _tsne_by_datasets(self, data):
        """데이터셋별 t-SNE 분석"""
        self.logger.info("Generating t-SNE by datasets...")

        feature_columns = self._get_feature_columns(data)
        X = data[feature_columns].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)

        tsne = TSNE(**self.tsne_configs['overview'])
        X_embedded = tsne.fit_transform(X_scaled)

        plt.figure(figsize=(12, 8))
        datasets = data['dataset'].unique()
        colors = plt.cm.tab10(np.linspace(0, 1, len(datasets)))

        for i, dataset in enumerate(datasets):
            mask = data['dataset'] == dataset
            plt.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                       c=[colors[i]], label=dataset, alpha=0.6)

        plt.title('t-SNE: Speech Features by Dataset')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.legend()
        plt.tight_layout()

        plot_path = Path(self.config['output']['output_dir']) / 'tsne_datasets.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        return {
            'embeddings': X_embedded,
            'plot_path': str(plot_path),
            'dataset_separation_score': self._calculate_separation_score(X_embedded, data['dataset'])
        }

    def _tsne_by_languages(self, data):
        """언어별 t-SNE 분석"""
        self.logger.info("Generating t-SNE by languages...")

        feature_columns = self._get_feature_columns(data)
        X = data[feature_columns].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)

        tsne = TSNE(**self.tsne_configs['overview'])
        X_embedded = tsne.fit_transform(X_scaled)

        plt.figure(figsize=(10, 8))
        colors = {'en': 'blue', 'ko': 'red', 'de': 'green'}

        for lang in data['language'].unique():
            mask = data['language'] == lang
            plt.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                       c=colors.get(lang, 'gray'), label=lang, alpha=0.6)

        plt.title('t-SNE: Speech Features by Language')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.legend()
        plt.tight_layout()

        plot_path = Path(self.config['output']['output_dir']) / 'tsne_languages.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        return {
            'embeddings': X_embedded,
            'plot_path': str(plot_path),
            'language_separation_score': self._calculate_separation_score(X_embedded, data['language'])
        }

    def _tsne_by_synthesis_methods(self, data):
        """합성 방법별 t-SNE 분석"""
        self.logger.info("Generating t-SNE by synthesis methods...")

        # 합성 데이터만 필터링
        synthetic_data = data[data['data_type'] == 'synthetic'].copy()

        if synthetic_data.empty:
            return {'error': 'No synthetic data available'}

        # 데이터셋 이름에서 합성 방법 추출
        synthetic_data['synthesis_method'] = synthetic_data['dataset'].str.extract(r'(CR|CC|SR)')

        feature_columns = self._get_feature_columns(synthetic_data)
        X = synthetic_data[feature_columns].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)

        tsne = TSNE(**self.tsne_configs['overview'])
        X_embedded = tsne.fit_transform(X_scaled)

        plt.figure(figsize=(10, 8))
        colors = {'CR': 'red', 'CC': 'blue', 'SR': 'green'}

        for method in synthetic_data['synthesis_method'].dropna().unique():
            mask = synthetic_data['synthesis_method'] == method
            plt.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                       c=colors.get(method, 'gray'), label=method, alpha=0.6)

        plt.title('t-SNE: Synthetic Speech by Synthesis Method')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.legend()
        plt.tight_layout()

        plot_path = Path(self.config['output']['output_dir']) / 'tsne_synthesis_methods.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        return {
            'embeddings': X_embedded,
            'plot_path': str(plot_path),
            'method_separation_score': self._calculate_separation_score(
                X_embedded, synthetic_data['synthesis_method'].dropna()
            )
        }

    def _tsne_by_case_clusters(self, data):
        """케이스별 클러스터 분석"""
        self.logger.info("Generating t-SNE by case clusters...")

        # 주요 케이스 그룹 선택
        representative_cases = ['O-01', 'O-02', 'S-01', 'S-02', 'S-04']
        available_cases = [case for case in representative_cases if case in data['case_id'].unique()]

        if not available_cases:
            # 사용 가능한 케이스 중에서 선택
            available_cases = data['case_id'].unique()[:10]

        case_data = data[data['case_id'].isin(available_cases)]

        feature_columns = self._get_feature_columns(case_data)
        X = case_data[feature_columns].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)

        tsne = TSNE(**self.tsne_configs['fine_grained'])
        X_embedded = tsne.fit_transform(X_scaled)

        plt.figure(figsize=(16, 12))
        colors = plt.cm.tab10(np.linspace(0, 1, len(available_cases)))

        for i, case_id in enumerate(available_cases):
            mask = case_data['case_id'] == case_id
            plt.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                       c=[colors[i]], label=case_id, alpha=0.7, s=60)

        plt.title('t-SNE: Representative Case Clusters')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()

        plot_path = Path(self.config['output']['output_dir']) / 'tsne_case_clusters.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        return {
            'embeddings': X_embedded,
            'plot_path': str(plot_path),
            'case_separation_analysis': self._analyze_case_separations(
                X_embedded, case_data['case_id'], available_cases
            )
        }

    def _calculate_separation_score(self, embeddings, labels):
        """클러스터 분리도 점수 계산"""
        try:
            unique_labels = labels.unique()
            if len(unique_labels) < 2:
                return 0.0
            return silhouette_score(embeddings, labels)
        except:
            return 0.0

    def _calculate_emotion_clustering_score(self, embeddings, emotions):
        """감정별 클러스터링 점수 계산"""
        return self._calculate_separation_score(embeddings, emotions)

    def _analyze_case_separations(self, embeddings, case_ids, representative_cases):
        """케이스 간 분리 분석"""
        separations = {}
        for case in representative_cases:
            case_mask = case_ids == case
            if case_mask.sum() > 0:
                case_points = embeddings[case_mask]
                other_points = embeddings[~case_mask]

                if len(case_points) > 0 and len(other_points) > 0:
                    # 케이스 내 점들의 평균 거리 vs 다른 케이스와의 평균 거리
                    from scipy.spatial.distance import cdist
                    intra_dist = np.mean(cdist(case_points, case_points))
                    inter_dist = np.mean(cdist(case_points, other_points))
                    separations[case] = {
                        'intra_distance': float(intra_dist),
                        'inter_distance': float(inter_dist),
                        'separation_ratio': float(inter_dist / (intra_dist + 1e-6))
                    }
        return separations


if __name__ == '__main__':
    # 로깅 설정
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/tsne_visualization.log', mode='w'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    # 설정 로드
    with open('config.json', 'r') as f:
        config = json.load(f)

    # 로그 폴더 생성
    os.makedirs('logs', exist_ok=True)

    # t-SNE 시각화 서비스 실행
    tsne_service = TSNEVisualizationService(config, logger)
    tsne_results = tsne_service.generate_comprehensive_tsne_analysis()

    logger.info("t-SNE visualization completed!")
    print("t-SNE plots saved to results/ directory")
    print("Analysis results saved to results/tsne_analysis/tsne_results.json")