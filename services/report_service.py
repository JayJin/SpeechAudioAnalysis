import json
import os
from datetime import datetime
from typing import Dict, Any, List
import pandas as pd

from plot import plot_feature_comparison, plot_emotion_distributions, save_comparison_plots

class ReportService:
    """리포트 생성 서비스 클래스"""
    
    def __init__(self, config: Dict, logger):
        self.config = config
        self.logger = logger
    
    def generate_visualizations(self, real_features: pd.DataFrame, synthetic_features: pd.DataFrame):
        """시각화 생성"""
        self.logger.info("=== Generating Visualizations ===")
        
        if not self.config['analysis']['generate_plots']:
            self.logger.info("Plot generation disabled in config")
            return
        
        priority_features = [
            'pitch_mean', 'pitch_std', 'energy_mean', 
            'spectral_centroid_mean', 'jitter', 'shimmer'
        ]
        
        # Feature comparison plots
        plot_feature_comparison(
            real_features, synthetic_features, priority_features, real_features['emotion']
        )
        
        # 감정별 분포 플롯
        for feature in priority_features:
            if feature in real_features.columns:
                plot_emotion_distributions(real_features, real_features['emotion'], feature)
        
        # 종합 비교 플롯 저장
        save_comparison_plots(
            real_features, synthetic_features, priority_features, self.config['output']['output_dir']
        )
        
        self.logger.info("Visualizations generated and saved")
    
    def generate_summary_report(self, analysis_results: Dict[str, Any], real_features: pd.DataFrame, synthetic_features: pd.DataFrame) -> Dict[str, Any]:
        """요약 리포트 생성"""
        self.logger.info("=== Generating Summary Report ===")
        
        report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'dataset_info': self._get_dataset_info(real_features, synthetic_features),
            'key_findings': self._extract_key_findings(analysis_results),
            'statistical_significance': self._summarize_statistical_results(analysis_results),
            'recommendations': self._generate_recommendations(analysis_results)
        }
        
        # 리포트 저장
        self._save_report(report)
        return report
    
    def _get_dataset_info(self, real_features: pd.DataFrame, synthetic_features: pd.DataFrame) -> Dict[str, Any]:
        """데이터셋 정보 수집"""
        return {
            'real_samples': len(real_features),
            'synthetic_samples': len(synthetic_features),
            'emotions_analyzed': list(real_features['emotion'].unique()),
            'features_extracted': [col for col in real_features.columns if col not in ['file_id', 'emotion', 'speaker']]
        }
    
    def _extract_key_findings(self, analysis_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """주요 발견사항 추출"""
        key_findings = []
        
        for category, results in analysis_results.items():
            if not category.endswith('_by_emotion'):
                for feature, stats in results.items():
                    if stats.get('significant', False):
                        effect_size = abs(stats.get('cohens_d', 0))
                        if effect_size > 0.5:  # Medium effect size
                            key_findings.append({
                                'feature': feature,
                                'category': category,
                                'effect_size': effect_size,
                                'p_value': stats.get('p_value', 1.0),
                                'interpretation': self._interpret_difference(feature, stats)
                            })
        
        return key_findings
    
    def _interpret_difference(self, feature: str, stats: Dict[str, Any]) -> str:
        """차이점 해석"""
        real_mean = stats.get('real_mean', 0)
        synthetic_mean = stats.get('synthetic_mean', 0)
        
        if 'pitch' in feature:
            return "Real audio shows higher pitch variability" if real_mean > synthetic_mean else "Synthetic audio shows higher pitch values"
        elif 'energy' in feature:
            return "Real audio has higher energy levels" if real_mean > synthetic_mean else "Synthetic audio has higher energy levels"
        elif 'jitter' in feature or 'shimmer' in feature:
            return "Real audio shows more voice quality variation" if real_mean > synthetic_mean else "Synthetic audio shows more stable voice quality"
        else:
            return "Significant difference observed between real and synthetic"
    
    def _summarize_statistical_results(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """통계 결과 요약"""
        summary = {}
        total_features = 0
        significant_features = 0
        
        for category, results in analysis_results.items():
            if not category.endswith('_by_emotion'):
                category_significant = sum(1 for stats in results.values() if stats.get('significant', False))
                category_total = len(results)
                
                total_features += category_total
                significant_features += category_significant
                
                summary[category] = {
                    'total_features': category_total,
                    'significant_features': category_significant,
                    'significance_rate': category_significant / category_total if category_total > 0 else 0
                }
        
        summary['overall'] = {
            'total_features': total_features,
            'significant_features': significant_features,
            'overall_significance_rate': significant_features / total_features if total_features > 0 else 0
        }
        
        return summary
    
    def _generate_recommendations(self, analysis_results: Dict[str, Any]) -> List[str]:
        """분석 결과 기반 권장사항 생성"""
        recommendations = []
        significance_rate = self._summarize_statistical_results(analysis_results)['overall']['overall_significance_rate']
        
        if significance_rate > 0.7:
            recommendations.append(
                "High significant difference rate suggests synthetic data has distinct characteristics. "
                "Consider domain adaptation techniques when mixing datasets."
            )
        elif significance_rate > 0.4:
            recommendations.append(
                "Moderate differences detected. Synthetic data can complement real data but may need "
                "careful balancing in training."
            )
        else:
            recommendations.append(
                "Low difference rate suggests synthetic data closely matches real data characteristics. "
                "Good candidate for data augmentation."
            )
        
        return recommendations
    
    def _save_report(self, report: Dict[str, Any]):
        """리포트 저장"""
        output_dir = self.config['output']['output_dir']
        
        # JSON 리포트
        json_path = os.path.join(output_dir, 'analysis_summary_report.json')
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # 텍스트 리포트
        text_path = os.path.join(output_dir, 'analysis_summary_report.txt')
        self._generate_text_report(report, text_path)
        
        self.logger.info(f"Summary report saved to {json_path} and {text_path}")
    
    def _generate_text_report(self, report: Dict[str, Any], output_path: str):
        """텍스트 형태의 리포트 생성"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("Speech Feature Analysis Summary Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Analysis Date: {report['analysis_timestamp']}\n")
            f.write(f"Real Samples: {report['dataset_info']['real_samples']}\n")
            f.write(f"Synthetic Samples: {report['dataset_info']['synthetic_samples']}\n")
            f.write(f"Emotions: {', '.join(report['dataset_info']['emotions_analyzed'])}\n\n")
            
            f.write("Key Findings:\n")
            f.write("-" * 20 + "\n")
            for finding in report['key_findings']:
                f.write(f"- {finding['feature']}: {finding['interpretation']}\n")
                f.write(f"  (Effect size: {finding['effect_size']:.3f}, p-value: {finding['p_value']:.3f})\n")
            
            f.write("\nRecommendations:\n")
            f.write("-" * 20 + "\n")
            for rec in report['recommendations']:
                f.write(f"- {rec}\n")
