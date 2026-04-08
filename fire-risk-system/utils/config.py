# =============================================================================
# 配置加载模块
# Configuration Loader Module
# =============================================================================

import os
import yaml
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

logger = logging.getLogger(__name__)


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self._load_config()
    
    def _load_config(self) -> None:
        """加载YAML配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            
            # 替换环境变量
            self._resolve_env_vars()
            
            # 替换日期变量
            self._resolve_date_vars()
            
            logger.info(f"配置文件加载成功: {self.config_path}")
            
        except FileNotFoundError:
            logger.error(f"配置文件不存在: {self.config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"YAML解析错误: {e}")
            raise
    
    def _resolve_env_vars(self) -> None:
        """递归替换环境变量"""
        self.config = self._recursive_replace(self.config)
    
    def _recursive_replace(self, obj):
        """递归替换字典/列表中的环境变量"""
        if isinstance(obj, dict):
            return {k: self._recursive_replace(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._recursive_replace(item) for item in obj]
        elif isinstance(obj, str):
            if obj.startswith('${') and obj.endswith('}'):
                env_var = obj[2:-1]
                return os.getenv(env_var, obj)
            return obj
        return obj
    
    def _resolve_date_vars(self) -> None:
        """替换日期变量"""
        if 'experiment' in self.config and 'date' in self.config['experiment']:
            date_str = self.config['experiment']['date']
            if date_str == '${CURRENT_DATE}':
                self.config['experiment']['date'] = datetime.now().strftime('%Y-%m-%d')
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项"""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value
    
    def get_path(self, key: str) -> Path:
        """获取路径配置并转换为Path对象"""
        path_str = self.get(key)
        if path_str:
            # 相对路径基于项目根目录
            return Path(path_str)
        return Path()
    
    @property
    def project_name(self) -> str:
        return self.get('project.name', 'FireRiskPipeline')
    
    @property
    def resolution(self) -> float:
        return self.get('spatial.resolution', 30.0)
    
    @property
    def target_crs(self) -> str:
        return self.get('spatial.target_crs', 'EPSG:4326')
    
    @property
    def roi_bbox(self) -> Optional[list]:
        return self.get('spatial.roi_bbox')
    
    @property
    def data_dir(self) -> Path:
        return Path(self.get('paths.data_dir', 'data'))
    
    @property
    def output_dir(self) -> Path:
        return Path(self.get('paths.output_dir', 'output'))
    
    @property
    def logs_dir(self) -> Path:
        return Path(self.get('paths.logs_dir', 'logs'))
    
    @property
    def srtm_dir(self) -> Path:
        return Path(self.get('paths.srtm_dir', 'data/srtm'))
    
    @property
    def landuse_dir(self) -> Path:
        return Path(self.get('paths.landuse_dir', 'data/landuse'))
    
    @property
    def roads_dir(self) -> Path:
        return Path(self.get('paths.roads_dir', 'data/roads'))
    
    @property
    def landuse_reclass(self) -> Dict[int, int]:
        """获取土地利用重分类映射表"""
        return self.get('landuse.reclassify', {})
    
    @property
    def log_level(self) -> str:
        return self.get('logging.level', 'INFO')
    
    def save(self, path: Optional[str] = None) -> None:
        """保存配置到文件"""
        save_path = Path(path) if path else self.config_path
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)


def load_config(config_path: str = "config.yaml") -> Config:
    """加载配置的便捷函数"""
    return Config(config_path)