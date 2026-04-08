# =============================================================================
# 日志配置模块
# Logging Configuration Module
# =============================================================================

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
from loguru import logger
from rich.console import Console
from rich.logging import RichHandler

# 全局控制台
console = Console()


def setup_logging(
    log_dir: str = "logs",
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    rotation: str = "100 MB",
    retention: str = "30 days",
    format_string: Optional[str] = None
) -> None:
    """
    配置日志系统
    
    Parameters:
    -----------
    log_dir : str
        日志目录
    log_level : str
        日志级别
    log_file : str, optional
        日志文件名，默认自动生成
    rotation : str
        日志轮转大小
    retention : str
        日志保留时间
    format_string : str, optional
        日志格式
    """
    # 移除默认处理器
    logger.remove()
    
    # 日志格式
    if format_string is None:
        format_string = (
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        )
    
    # 确保日志目录存在
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # 自动生成日志文件名
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"fire_risk_{timestamp}.log"
    
    log_file_path = log_path / log_file
    
    # 添加文件处理器
    logger.add(
        log_file_path,
        level=log_level,
        format=format_string,
        rotation=rotation,
        retention=retention,
        encoding="utf-8",
        enqueue=True,  # 线程安全
        backtrace=True,  # 完整回溯
        diagnose=True  # 详细诊断
    )
    
    # 添加Rich控制台处理器（美化输出）
    logger.add(
        RichHandler(
            console=console,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
            show_time=True,
            show_path=False,
            markup=True
        ),
        level=log_level,
        format=format_string,
        colorize=True
    )
    
    # 设置全局日志级别
    logger.level(log_level)
    
    logger.info(f"日志系统初始化完成")
    logger.info(f"日志文件: {log_file_path}")
    logger.info(f"日志级别: {log_level}")


def get_logger(name: str = __name__) -> logger:
    """获取日志记录器"""
    return logger.bind(name=name)


class LogContext:
    """日志上下文管理器"""
    
    def __init__(self, logger, stage: str, description: str = ""):
        self.logger = logger
        self.stage = stage
        self.description = description
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"=== 开始 {self.stage} ===")
        if self.description:
            self.logger.info(self.description)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (datetime.now() - self.start_time).total_seconds()
        if exc_type is None:
            self.logger.success(f"=== {self.stage} 完成 (耗时: {elapsed:.2f}秒) ===")
        else:
            self.logger.error(f"=== {self.stage} 失败 (耗时: {elapsed:.2f}秒) ===")
            self.logger.exception(f"错误详情: {exc_val}")
        return False  # 不抑制异常


def log_section(title: str) -> None:
    """打印分隔标题"""
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  {title}")
    logger.info("=" * 60)
    logger.info("")


def log_step(step: int, total: int, description: str) -> None:
    """打印步骤信息"""
    logger.info(f"[{step}/{total}] {description}")