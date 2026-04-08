# =============================================================================
# 森林火灾风险评价数据自动化获取与预处理系统
# Forest Fire Risk Assessment Data Automation System
# =============================================================================

from .config import Config, load_config
from .logger import setup_logger, log_section, log_step

__version__ = "1.0.0"
__author__ = "Fire Risk Assessment Team"

__all__ = [
    'Config',
    'load_config',
    'setup_logger',
    'log_section',
    'log_step'
]