import argparse
import sys
from pathlib import Path

from core.config_manager import ConfigManager
from core.analyzer import SpeechFeatureAnalyzer
from utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description='Real vs Synthetic Speech Feature Analysis')
    parser.add_argument('--config', default='config.json', help='Configuration file path')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--skip-extraction', action='store_true', help='Skip feature extraction if cached')
    parser.add_argument('--features-only', action='store_true', help='Only extract features, skip analysis')
    parser.add_argument('--analysis-only', action='store_true', help='Only run analysis, skip extraction')
    
    args = parser.parse_args()
    
    try:
        # 설정 로드 및 로거 초기화
        config_manager = ConfigManager(args.config)
        config = config_manager.get_config()
        config['output_dir'] = args.output_dir
        
        logger = setup_logger(config['output_dir'])
        logger.info("Starting Speech Feature Analysis Pipeline")
        
        # 분석기 초기화 및 실행
        analyzer = SpeechFeatureAnalyzer(config, logger)
        
        if args.features_only:
            analyzer.extract_features_only()
        elif args.analysis_only:
            analyzer.analyze_only()
        else:
            analyzer.run_full_analysis(skip_extraction=args.skip_extraction)
            
        logger.info("Analysis completed successfully!")
        print(f"\n✅ 분석 완료! 결과는 {config['output_dir']} 디렉토리에서 확인하세요.")
        
    except Exception as e:
        print(f"❌ 오류 발생: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()


'''
# 전체 파이프라인 실행
python main.py

# 특성 추출만 수행
python main.py --features-only

# 분석만 수행 (캐시된 특성 사용)
python main.py --analysis-only

# 특성 추출 건너뛰기
python main.py --skip-extraction

# 설정 파일 지정
python main.py --config my_config.json --output-dir my_results
'''