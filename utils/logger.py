import logging
import sys
import os
from datetime import datetime
from pathlib import Path

def setup_logger(output_dir: str, log_level: str = "INFO") -> logging.Logger:
    """로거 설정"""
    # 로그 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    
    # 로그 파일명
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(output_dir, f"analysis_{timestamp}.log")
    
    # 로거 설정
    logger = logging.getLogger('SpeechAnalysis')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # 핸들러 제거 (중복 방지)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # 파일 핸들러
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # 콘솔 핸들러
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # 포매터
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger
