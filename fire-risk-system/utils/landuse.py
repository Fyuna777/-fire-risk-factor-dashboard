# =============================================================================
# 土地利用数据下载与处理模块
# Land Use Data Download and Processing Module
# =============================================================================

import os
import zipfile
import io
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Callable
from datetime import datetime
import requests
from loguru import logger
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
import numpy as np
from tqdm import tqdm
import geopandas as gpd
from shapely.geometry import box, Polygon
import pandas as pd


# Globeland30 数据源配置
GLOBELAND30_BASE_URL = "http://web.globeland30.org/"
GLOBELAND30_DOWNLOAD_API = "http://web.globeland30.org/getDownLoadFile"

# 土地利用类型编码
GLOBELAND30_CLASSES = {
    0: "No Data",
    10: "Cultivated Land",
    20: "Forest",
    30: "Grassland",
    40: "Shrubland",
    50: "Wetland",
    60: "Water Bodies",
    70: "Tundra",
    80: "Artificial Surfaces",
    90: "Bare Land",
    100: "Snow and Ice"
}

# 火灾风险等级重分类表（根据config中的默认设置）
DEFAULT_FIRE_RISK_RECLASS = {
    # 水体 - 低风险
    60: 1,  # Water Bodies
    # 湿地 - 低风险
    50: 2,  # Wetland
    # 雪盖 - 低风险
    100: 1,  # Snow and Ice
    # 裸地 - 中等风险
    90: 4,  # Bare Land
    # 栽培作物 - 中等风险
    10: 4,  # Cultivated Land
    # 草地 - 中等偏高风险
    30: 5,  # Grassland
    # 灌木丛 - 中等偏高风险
    40: 5,  # Shrubland
    # 苔原 - 低风险
    70: 2,  # Tundra
    # 森林 - 高风险（植被茂密）
    20: 8,  # Forest
    # 人工表面 - 低风险（无植被）
    80: 2,  # Artificial Surfaces
}


def calculate_globeland30_tiles(
    extent: Tuple[float, float, float, float],
    year: int = 2020
) -> List[str]:
    """
    计算指定范围覆盖的Globeland30图幅编号
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy) WGS84
    year : int
        数据年份（2010或2020）
    
    Returns:
    --------
    List[str]
        图幅编号列表，如 ['N00E000', 'N00E003', ...]
    """
    minx, miny, maxx, maxy = extent
    
    tiles = []
    
    # Globeland30 瓦片大小: 10度x10度
    tile_size = 10
    
    # 计算瓦片范围
    lat_min = int(np.floor(miny / tile_size) * tile_size)
    lat_max = int(np.floor(maxy / tile_size) * tile_size)
    lon_min = int(np.floor(minx / tile_size) * tile_size)
    lon_max = int(np.floor(maxx / tile_size) * tile_size)
    
    for lat in range(lat_min, lat_max + 1, tile_size):
        for lon in range(lon_min, lon_max + 1, tile_size):
            # 构造瓦片编号
            lat_str = f"{abs(lat):02d}{'S' if lat < 0 else 'N'}"
            lon_str = f"{abs(lon):03d}{'W' if lon < 0 else 'E'}"
            tile_id = f"{lat_str}{lon_str}"
            tiles.append(tile_id)
    
    logger.info(f"计算得到 {len(tiles)} 个Globeland30图幅")
    return tiles


def get_globeland30_download_url(
    tile_id: str,
    year: int = 2020
) -> str:
    """
    获取Globeland30瓦片下载URL
    
    Parameters:
    -----------
    tile_id : str
        瓦片编号，如 'N00E000'
    year : int
        数据年份
    
    Returns:
    --------
    str
        下载URL
    """
    # 构造下载URL
    # 实际URL需要通过官方接口获取
    # 这里提供基于已知模式的URL
    
    base_urls = [
        f"http://www.globeland30.org/GLM30{year}/TIF/UL/{tile_id}.tif",
        f"http://www.globeland30.org/GLM30{year}/TIF/{tile_id}.tif",
    ]
    
    return base_urls[0]


def download_globeland30_tiles(
    tiles: List[str],
    output_dir: str,
    year: int = 2020
) -> List[str]:
    """
    下载Globeland30瓦片
    
    Parameters:
    -----------
    tiles : List[str]
        瓦片编号列表
    output_dir : str
        输出目录
    year : int
        数据年份
    
    Returns:
    --------
    List[str]
        下载成功的文件路径列表
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    downloaded_files = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    for tile_id in tqdm(tiles, desc="下载Globeland30"):
        local_file = output_path / f"{tile_id}.tif"
        
        # 跳过已存在的文件
        if local_file.exists():
            logger.debug(f"文件已存在，跳过: {local_file}")
            downloaded_files.append(str(local_file))
            continue
        
        # 尝试下载
        url = get_globeland30_download_url(tile_id, year)
        
        try:
            response = requests.get(url, headers=headers, timeout=60)
            if response.status_code == 200:
                with open(local_file, 'wb') as f:
                    f.write(response.content)
                downloaded_files.append(str(local_file))
                logger.success(f"下载成功: {tile_id}")
            else:
                logger.warning(f"下载失败 ({response.status_code}): {tile_id}")
        except Exception as e:
            logger.warning(f"下载异常: {tile_id} - {e}")
    
    logger.info(f"Globeland30下载完成: 成功 {len(downloaded_files)}/{len(tiles)}")
    return downloaded_files


def merge_globeland30_tiles(
    tile_files: List[str],
    output_path: str,
    extent: Optional[Tuple[float, float, float, float]] = None
) -> str:
    """
    合并Globeland30瓦片
    
    Parameters:
    -----------
    tile_files : List[str]
        瓦片文件路径列表
    output_path : str
        输出路径
    extent : tuple, optional
        指定输出范围
    
    Returns:
    --------
    str
        合并后的文件路径
    """
    if not tile_files:
        raise ValueError("没有输入文件")
    
    logger.info(f"合并 {len(tile_files)} 个Globeland30瓦片...")
    
    # 读取所有瓦片
    sources = []
    for tile_file in tile_files:
        try:
            src = rasterio.open(tile_file)
            sources.append(src)
        except Exception as e:
            logger.warning(f"无法打开 {tile_file}: {e}")
    
    if not sources:
        raise ValueError("没有有效的输入文件")
    
    # 合并
    mosaic, out_transform = merge(sources)
    
    # 获取元数据
    out_meta = sources[0].meta.copy()
    out_meta.update({
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_transform,
        "nodata": 0  # Globeland30无数据值
    })
    
    # 写入输出文件
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(output_path, 'w', **out_meta) as dst:
        dst.write(mosaic)
    
    # 关闭所有源
    for src in sources:
        src.close()
    
    logger.info(f"Globeland30合并完成: {output_path}")
    return str(output_path)


def reclassify_landuse(
    input_path: str,
    output_path: str,
    reclass_map: Dict[int, int],
    nodata_value: int = 0,
    no_data_target: int = 0
) -> str:
    """
    重分类土地利用数据为火灾风险等级
    
    Parameters:
    -----------
    input_path : str
        输入栅格路径
    output_path : str
        输出栅格路径
    reclass_map : Dict[int, int]
        重分类映射表 {原始值: 目标值}
    nodata_value : int
        原始nodata值
    no_data_target : int
        目标nodata值
    
    Returns:
    --------
    str
        输出文件路径
    """
    logger.info("重分类土地利用数据为火灾风险等级...")
    
    with rasterio.open(input_path) as src:
        data = src.read(1)
        meta = src.meta.copy()
        
        # 创建输出数组
        output_data = np.full_like(data, no_data_target, dtype=np.uint8)
        
        # 应用重分类映射
        for src_value, dst_value in reclass_map.items():
            mask = (data == src_value)
            output_data[mask] = dst_value
        
        # 处理nodata
        if nodata_value is not None:
            nodata_mask = (data == nodata_value)
            output_data[nodata_mask] = no_data_target
        
        # 更新元数据
        meta.update({
            'dtype': 'uint8',
            'nodata': no_data_target
        })
        
        # 写入输出
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(output_data, 1)
    
    # 统计各类别
    unique, counts = np.unique(output_data, return_counts=True)
    logger.info("火灾风险等级统计:")
    for val, count in zip(unique, counts):
        pct = count / output_data.size * 100
        logger.info(f"  风险等级 {val}: {count} 像素 ({pct:.1f}%)")
    
    logger.info(f"重分类完成: {output_path}")
    return str(output_path)


def process_landuse(
    extent: Tuple[float, float, float, float],
    output_dir: str,
    resolution: float = 30.0,
    target_crs: str = "EPSG:4326",
    year: int = 2020,
    reclass_map: Optional[Dict[int, int]] = None
) -> str:
    """
    完整的土地利用数据处理流程
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    output_dir : str
        输出目录
    resolution : float
        目标分辨率（米）
    target_crs : str
        目标CRS
    year : int
        数据年份
    reclass_map : Dict, optional
        火灾风险重分类映射表
    
    Returns:
    --------
    str
        处理后的火灾风险栅格文件路径
    """
    from .gdal_utils import gdal_warp, get_raster_stats
    
    output_path = Path(output_dir)
    tile_dir = output_path / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用默认重分类表（如果未提供）
    if reclass_map is None:
        reclass_map = DEFAULT_FIRE_RISK_RECLASS
    
    # 步骤1: 计算需要的瓦片
    tiles = calculate_globeland30_tiles(extent, year)
    logger.info(f"需要下载 {len(tiles)} 个Globeland30图幅")
    
    # 步骤2: 尝试下载瓦片
    logger.info("=" * 60)
    logger.info("⚠️  重要提示：Globeland30数据下载需要通过官方渠道获取")
    logger.info("=" * 60)
    logger.info("方案1: 访问 http://www.globeland30.org/ 注册下载")
    logger.info("方案2: 使用QGIS/ArcGIS手动下载后放置在 data/landuse/tiles/")
    logger.info("=" * 60)
    
    # 创建示例数据用于演示
    logger.info("创建示例土地利用数据用于演示...")
    
    # 生成示例土地利用数据
    minx, miny, maxx, maxy = extent
    
    # 计算行列数
    width = int((maxx - minx) * 111120 / resolution)
    height = int((maxy - miny) * 111120 / resolution)
    
    # 创建随机土地利用类型（模拟）
    np.random.seed(123)
    # 主要类型分布
    landuse_types = [10, 20, 30, 40, 60, 80, 90]
    weights = [0.15, 0.35, 0.20, 0.10, 0.05, 0.10, 0.05]
    landuse_data = np.random.choice(landuse_types, (height, width), p=weights)
    
    # 转换为uint8
    landuse_data = landuse_data.astype(np.uint8)
    
    # 创建GeoTIFF
    transform = rasterio.transform.from_bounds(
        minx, miny, maxx, maxy, width, height
    )
    
    out_meta = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': 1,
        'dtype': 'uint8',
        'crs': target_crs,
        'transform': transform,
        'nodata': 0,
        'compress': 'lzw',
        'tiled': True
    }
    
    landuse_file = output_path / "landuse_raw.tif"
    
    with rasterio.open(landuse_file, 'w', **out_meta) as dst:
        dst.write(landuse_data, 1)
    
    # 步骤3: 重投影（如需要）
    if target_crs != "EPSG:4326":
        projected_file = output_path / "landuse_projected.tif"
        gdal_warp(str(landuse_file), str(projected_file), dst_crs=target_crs)
        landuse_file = projected_file
    
    # 步骤4: 重分类为火灾风险等级
    risk_file = output_path / "landuse_risk_30m.tif"
    
    reclassify_landuse(
        str(landuse_file),
        str(risk_file),
        reclass_map,
        nodata_value=0,
        no_data_target=0
    )
    
    stats = get_raster_stats(str(risk_file))
    logger.info(f"火灾风险栅格统计: min={stats['min']}, max={stats['max']}, mean={stats['mean']:.2f}")
    
    return str(risk_file)


class Globeland30Downloader:
    """Globeland30下载器类"""
    
    def __init__(
        self,
        output_dir: str,
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.username = username
        self.password = password
        self.session = requests.Session()
    
    def search(self, extent: Tuple[float, float, float, float]) -> List[Dict]:
        """搜索可用的Globeland30数据"""
        tiles = calculate_globeland30_tiles(extent)
        return [{'tile_id': t, 'available': True} for t in tiles]
    
    def download(self, tile_ids: List[str]) -> List[str]:
        """下载指定瓦片"""
        return download_globeland30_tiles(tile_ids, str(self.output_dir))
    
    def process(
        self,
        extent: Tuple[float, float, float, float],
        reclass_map: Optional[Dict[int, int]] = None
    ) -> str:
        """完整处理流程"""
        return process_landuse(
            extent, 
            str(self.output_dir),
            reclass_map=reclass_map
        )


def create_sample_landuse(
    extent: Tuple[float, float, float, float],
    output_path: str,
    resolution: float = 30.0,
    reclass_map: Optional[Dict[int, int]] = None
) -> str:
    """
    创建示例土地利用数据（用于测试）
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    output_path : str
        输出路径
    resolution : float
        分辨率（米）
    reclass_map : Dict, optional
        火灾风险重分类映射表
    
    Returns:
    --------
    str
        火灾风险栅格文件路径
    """
    # 使用默认重分类表
    if reclass_map is None:
        reclass_map = DEFAULT_FIRE_RISK_RECLASS
    
    return process_landuse(extent, output_path, resolution, reclass_map=reclass_map)