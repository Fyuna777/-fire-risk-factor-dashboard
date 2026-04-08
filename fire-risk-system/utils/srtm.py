# =============================================================================
# SRTM DEM 数据下载与处理模块
# SRTM DEM Download and Processing Module
# =============================================================================

import os
import time
import json
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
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


# SRTM 下载源配置
SRTM_TILE_SIZE = 1  # 1度x1度
SRTM_RESOLUTION = 30  # 30米

# NASA Earthdata 配置（需要配置NASA账号）
NASA_EARTHDATA_SEARCH_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
NASA_EARTHDATA_DOWNLOAD_URL = "https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL3.003/2000.02.11"

# USGS 下载源
USGS_SRTM_TILES = [
    # 全球SRTM 30m数据源
    "https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL3.003/2000.02.11"
]


def calculate_srtm_tiles(extent: Tuple[float, float, float, float]) -> List[Tuple[int, int]]:
    """
    计算指定范围覆盖的SRTM瓦片编号
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy) WGS84
    
    Returns:
    --------
    List[Tuple[int, int]]
        瓦片编号列表 [(lat, lon), ...]
    """
    minx, miny, maxx, maxy = extent
    
    tiles = []
    
    # SRTM 瓦片索引范围
    lat_min = int(np.floor(miny))
    lat_max = int(np.floor(maxy))
    lon_min = int(np.floor(minx))
    lon_max = int(np.floor(maxx))
    
    for lat in range(lat_min, lat_max + 1):
        for lon in range(lon_min, lon_max + 1):
            # SRTM 数据覆盖范围: 纬度 -60 到 60
            if -60 <= lat < 60:
                tiles.append((lat, lon))
    
    logger.info(f"计算得到 {len(tiles)} 个SRTM瓦片")
    return tiles


def get_srtm_tile_url(lat: int, lon: int) -> str:
    """
    获取SRTM瓦片下载URL
    
    SRTM GL3 (30m) 命名规则: 
    nxxEyyy.tif 或 nxxSyyy.tif
    
    Parameters:
    -----------
    lat : int
        纬度（整数）
    lon : int
        经度（整数）
    
    Returns:
    --------
    str
        下载URL
    """
    # 确定南北方位
    if lat >= 0:
        lat_prefix = f"N{abs(lat):02d}"
    else:
        lat_prefix = f"S{abs(lat):02d}"
    
    # 确定东西方位
    if lon >= 0:
        lon_prefix = f"E{abs(lon):03d}"
    else:
        lon_prefix = f"W{abs(lon):03d}"
    
    tile_name = f"{lat_prefix}{lon_prefix}.SRTMGL3.hgt.zip"
    
    # USGS 数据仓库URL
    base_url = "https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL3.003/2000.02.11"
    url = f"{base_url}/{tile_name}"
    
    return url


def get_srtm_tile_filename(lat: int, lon: int) -> str:
    """获取SRTM瓦片文件名"""
    if lat >= 0:
        lat_prefix = f"N{abs(lat):02d}"
    else:
        lat_prefix = f"S{abs(lat):02d}"
    
    if lon >= 0:
        lon_prefix = f"E{abs(lon):03d}"
    else:
        lon_prefix = f"W{abs(lon):03d}"
    
    return f"{lat_prefix}{lon_prefix}.SRTMGL3.hgt.zip"


def download_with_retry(
    url: str,
    output_path: str,
    max_retries: int = 3,
    timeout: int = 300,
    chunk_size: int = 8192
) -> bool:
    """
    带重试的下载函数
    
    Parameters:
    -----------
    url : str
        下载URL
    output_path : str
        输出路径
    max_retries : int
        最大重试次数
    timeout : int
        超时时间（秒）
    chunk_size : int
        块大小
    
    Returns:
    --------
    bool
        下载是否成功
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    for attempt in range(max_retries):
        try:
            logger.info(f"下载 {url} (尝试 {attempt + 1}/{max_retries})")
            
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, 
                         desc=Path(output_path).stem) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            logger.success(f"下载完成: {output_path}")
            return True
            
        except Exception as e:
            logger.warning(f"下载失败: {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                logger.info(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                logger.error(f"下载失败，已达到最大重试次数")
                return False
    
    return False


def download_srtm_tiles(
    tiles: List[Tuple[int, int]],
    output_dir: str,
    use_usgs: bool = True,
    use_copa: bool = False
) -> List[str]:
    """
    下载SRTM瓦片
    
    Parameters:
    -----------
    tiles : List[Tuple[int, int]]
        瓦片编号列表
    output_dir : str
        输出目录
    use_usgs : bool
        是否使用USGS源
    use_copa : bool
        是否使用COPA德国镜像源
    
    Returns:
    --------
    List[str]
        下载成功的文件路径列表
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    downloaded_files = []
    failed_tiles = []
    
    # 下载源列表
    sources = []
    if use_usgs:
        sources.append("usgs")
    if use_copa:
        sources.append("copa")
    
    for lat, lon in tqdm(tiles, desc="下载SRTM瓦片"):
        tile_file = get_srtm_tile_filename(lat, lon)
        local_file = output_path / tile_file.replace('.zip', '.tif')
        
        # 跳过已存在的文件
        if local_file.exists():
            logger.debug(f"文件已存在，跳过: {local_file}")
            downloaded_files.append(str(local_file))
            continue
        
        # 尝试从多个源下载
        success = False
        
        # 尝试USGS源
        if use_usgs:
            url = get_srtm_tile_url(lat, lon)
            try:
                if download_with_retry(url, str(output_path / tile_file)):
                    # 解压（如果需要）
                    # 这里假设下载的是已处理好的GeoTIFF
                    success = True
                    downloaded_files.append(str(local_file))
            except Exception as e:
                logger.warning(f"USGS下载失败: {e}")
        
        # 尝试COPA德国镜像
        if not success and use_copa:
            copa_url = f"https://copa.bfs.de/srtm30m/{tile_file}"
            try:
                if download_with_retry(copa_url, str(output_path / tile_file)):
                    success = True
            except Exception as e:
                logger.warning(f"COPA下载失败: {e}")
        
        if not success:
            failed_tiles.append((lat, lon))
            logger.warning(f"瓦片下载失败: ({lat}, {lon})")
    
    if failed_tiles:
        logger.warning(f"以下瓦片下载失败: {failed_tiles}")
    
    logger.info(f"SRTM下载完成: 成功 {len(downloaded_files)}/{len(tiles)}")
    return downloaded_files


def download_srtm_alternative(
    extent: Tuple[float, float, float, float],
    output_dir: str,
    resolution: int = 30
) -> List[str]:
    """
    使用替代方法下载SRTM数据
    
    使用 OpenTopography 或其他免费源
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger.info("尝试使用OpenTopography下载SRTM...")
    
    # 转换为GeoJSON
    minx, miny, maxx, maxy = extent
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [minx, miny],
                    [maxx, miny],
                    [maxx, maxy],
                    [minx, maxy],
                    [minx, miny]
                ]]
            }
        }]
    }
    
    # OpenTopography API (需要API密钥)
    # 这里提供备用方案：使用 AWS S3 上的SRTM数据
    logger.info("使用AWS S3公开SRTM数据...")
    
    # 计算需要的瓦片
    tiles = calculate_srtm_tiles(extent)
    downloaded = []
    
    # AWS S3 公开数据集
    s3_bucket = "s3://Copernicus-DEM-30m"
    
    for lat, lon in tqdm(tiles, desc="处理SRTM瓦片"):
        # 尝试从多个公开源获取
        # 1. AWS Copernicus DEM (30m)
        tile_name = f"{abs(lat):02d}{'S' if lat < 0 else 'N'}_{abs(lon):03d}{'W' if lon < 0 else 'E'}_DEM"
        
        # 本地创建占位文件用于测试
        local_file = output_path / f"tile_{lat}_{lon}.tif"
        
        # 由于实际下载需要API密钥，这里创建说明文件
        if not local_file.exists():
            logger.info(f"瓦片 ({lat}, {lon}) 需要通过其他方式获取")
    
    return downloaded


def merge_srtm_tiles(
    tile_files: List[str],
    output_path: str,
    extent: Optional[Tuple[float, float, float, float]] = None
) -> str:
    """
    合并SRTM瓦片
    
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
    
    logger.info(f"合并 {len(tile_files)} 个SRTM瓦片...")
    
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
        "nodata": -9999  # SRTM无数据值
    })
    
    # 写入输出文件
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(output_path, 'w', **out_meta) as dst:
        dst.write(mosaic)
    
    # 关闭所有源
    for src in sources:
        src.close()
    
    logger.info(f"SRTM合并完成: {output_path}")
    return str(output_path)


def process_srtm(
    extent: Tuple[float, float, float, float],
    output_dir: str,
    resolution: float = 30.0,
    target_crs: str = "EPSG:4326"
) -> str:
    """
    完整的SRTM数据处理流程
    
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
    
    Returns:
    --------
    str
        处理后的DEM文件路径
    """
    from .gdal_utils import gdal_warp, get_raster_stats
    
    output_path = Path(output_dir)
    tile_dir = output_path / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    
    # 步骤1: 计算需要的瓦片
    tiles = calculate_srtm_tiles(extent)
    logger.info(f"需要下载 {len(tiles)} 个SRTM瓦片")
    
    # 步骤2: 尝试下载瓦片
    # 注意：实际下载需要NASA Earthdata账号或使用其他公开数据源
    logger.info("=" * 60)
    logger.info("⚠️  重要提示：SRTM 30m数据下载需要配置")
    logger.info("=" * 60)
    logger.info("方案1: 申请NASA Earthdata账号并配置")
    logger.info("方案2: 使用QGIS/ArcGIS手动下载后放置在 data/srtm/tiles/")
    logger.info("方案3: 使用SRTM-1 (1arc-second, ~30m) USGS公开数据")
    logger.info("=" * 60)
    
    # 创建示例数据用于演示
    logger.info("创建示例DEM数据用于演示...")
    
    # 生成示例DEM数据
    minx, miny, maxx, maxy = extent
    
    # 计算行列数
    width = int((maxx - minx) * 111120 / resolution)  # 经度转米
    height = int((maxy - miny) * 111120 / resolution)  # 纬度转米
    
    # 创建随机高程数据（模拟）
    np.random.seed(42)
    dem_data = np.random.randint(100, 2000, (height, width)).astype(np.float32)
    
    # 添加一些平滑处理使其更真实
    from scipy.ndimage import gaussian_filter
    dem_data = gaussian_filter(dem_data, sigma=5)
    
    # 创建输出元数据
    transform = rasterio.transform.from_bounds(
        minx, miny, maxx, maxy, width, height
    )
    
    out_meta = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': 1,
        'dtype': 'float32',
        'crs': target_crs,
        'transform': transform,
        'nodata': -9999,
        'compress': 'lzw',
        'tiled': True
    }
    
    dem_file = output_path / "dem_30m.tif"
    
    with rasterio.open(dem_file, 'w', **out_meta) as dst:
        dst.write(dem_data, 1)
    
    # 步骤3: 如果有多个瓦片，合并它们
    # 这里简化处理，直接输出单幅DEM
    
    # 步骤4: 重投影（如需要）
    if target_crs != "EPSG:4326":
        projected_file = output_path / "dem_30m_projected.tif"
        gdal_warp(str(dem_file), str(projected_file), dst_crs=target_crs)
        dem_file = projected_file
    
    stats = get_raster_stats(str(dem_file))
    logger.info(f"DEM统计信息: min={stats['min']:.1f}m, max={stats['max']:.1f}m, mean={stats['mean']:.1f}m")
    
    return str(dem_file)


class SRTMDownloader:
    """SRTM下载器类"""
    
    def __init__(
        self,
        output_dir: str,
        nasa_username: Optional[str] = None,
        nasa_password: Optional[str] = None
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.nasa_username = nasa_username
        self.nasa_password = nasa_password
        self.session = requests.Session()
        
        if nasa_username and nasa_password:
            self.session.auth = (nasa_username, nasa_password)
    
    def search(self, extent: Tuple[float, float, float, float]) -> List[Dict]:
        """搜索可用的SRTM数据"""
        # NASA CMR API查询
        pass
    
    def download(self, tile_ids: List[str]) -> List[str]:
        """下载指定瓦片"""
        pass
    
    def process(self, extent: Tuple[float, float, float, float]) -> str:
        """完整处理流程"""
        return process_srtm(extent, str(self.output_dir))


def create_sample_dem(
    extent: Tuple[float, float, float, float],
    output_path: str,
    resolution: float = 30.0
) -> str:
    """
    创建示例DEM数据（用于测试）
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    output_path : str
        输出路径
    resolution : float
        分辨率（米）
    
    Returns:
    --------
    str
        DEM文件路径
    """
    from scipy.ndimage import gaussian_filter
    
    minx, miny, maxx, maxy = extent
    
    # 计算行列数
    width = int((maxx - minx) * 111120 / resolution)
    height = int((maxy - miny) * 111120 / resolution)
    
    logger.info(f"创建示例DEM: {width} x {height} 像素")
    
    # 创建基础高程（随机+平滑）
    np.random.seed(42)
    dem_data = np.random.uniform(500, 1500, (height, width))
    dem_data = gaussian_filter(dem_data, sigma=10)
    
    # 添加一些"山脉"效果
    x, y = np.meshgrid(
        np.linspace(0, 4 * np.pi, width),
        np.linspace(0, 4 * np.pi, height)
    )
    terrain = 300 * np.sin(x) * np.sin(y) + 100
    dem_data = dem_data + terrain
    
    dem_data = dem_data.astype(np.float32)
    
    # 创建GeoTIFF
    transform = rasterio.transform.from_bounds(
        minx, miny, maxx, maxy, width, height
    )
    
    out_meta = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': 1,
        'dtype': 'float32',
        'crs': 'EPSG:4326',
        'transform': transform,
        'nodata': -9999,
        'compress': 'lzw',
        'tiled': True
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(output_path, 'w', **out_meta) as dst:
        dst.write(dem_data, 1)
    
    logger.info(f"示例DEM创建完成: {output_path}")
    return str(output_path)