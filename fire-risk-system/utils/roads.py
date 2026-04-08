# =============================================================================
# 道路矢量数据下载与欧氏距离栅格化模块
# Road Vector Data Download and Euclidean Distance Rasterization Module
# =============================================================================

import os
import networkx as nx
import osmnx as ox
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union
from loguru import logger
import rasterio
import numpy as np
from tqdm import tqdm
import geopandas as gpd
from shapely.geometry import Point, LineString, MultiLineString, box
import pandas as pd
from scipy import ndimage


# OSMNX 配置
ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.timeout = 300  # 5分钟超时


def download_osm_roads(
    extent: Tuple[float, float, float, float],
    network_type: str = "drive",
    custom_filter: Optional[str] = None
) -> gpd.GeoDataFrame:
    """
    下载OpenStreetMap道路矢量数据
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy) WGS84
    network_type : str
        网络类型: 'walk', 'bike', 'drive', 'drive_service', 'all'
    custom_filter : str, optional
        OSM过滤条件，如 "highway~'motorway|trunk|primary'"
    
    Returns:
    --------
    gpd.GeoDataFrame
        道路矢量数据
    """
    logger.info(f"下载OSM道路数据: 范围 {extent}, 网络类型 {network_type}")
    
    minx, miny, maxx, maxy = extent
    
    # 创建边界多边形
    polygon = box(minx, miny, maxx, maxy)
    
    # 下载道路数据
    try:
        if custom_filter:
            logger.info(f"使用自定义过滤: {custom_filter}")
            G = ox.graph_from_polygon(
                polygon,
                network_type=network_type,
                custom_filter=custom_filter,
                simplify=True
            )
        else:
            G = ox.graph_from_polygon(
                polygon,
                network_type=network_type,
                simplify=True
            )
        
        logger.info(f"下载完成: {len(G.nodes())} 节点, {len(G.edges())} 边")
        
        # 转换为GeoDataFrame
        gdf_nodes, gdf_edges = ox.graph_to_gdfs(G)
        
        # 合并边数据
        if isinstance(gdf_edges, gpd.GeoDataFrame):
            gdf_edges['length'] = gdf_edges.apply(
                lambda row: row.geometry.length if row.geometry else 0, 
                axis=1
            )
        
        logger.info(f"道路数据统计: {len(gdf_edges)} 条道路")
        return gdf_edges
        
    except Exception as e:
        logger.error(f"OSM下载失败: {e}")
        raise


def download_osm_roads_advanced(
    extent: Tuple[float, float, float, float],
    road_types: Optional[List[str]] = None
) -> gpd.GeoDataFrame:
    """
    下载多种类型道路
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    road_types : List[str]
        道路类型列表，如 ['motorway', 'trunk', 'primary', 'secondary', 'tertiary']
    
    Returns:
    --------
    gpd.GeoDataFrame
        道路矢量数据
    """
    if road_types is None:
        # 默认下载主要道路
        road_types = ['motorway', 'trunk', 'primary', 'secondary', 'tertiary']
    
    minx, miny, maxx, maxy = extent
    polygon = box(minx, miny, maxx, maxy)
    
    all_roads = []
    
    for road_type in road_types:
        try:
            logger.info(f"下载 {road_type} 道路...")
            filter_str = f"highway~'{road_type}'"
            
            G = ox.graph_from_polygon(
                polygon,
                network_type='drive',
                custom_filter=filter_str,
                simplify=True
            )
            
            if len(G.edges()) > 0:
                gdf_nodes, gdf_edges = ox.graph_to_gdfs(G)
                all_roads.append(gdf_edges)
                logger.info(f"  {road_type}: {len(gdf_edges)} 条")
                
        except Exception as e:
            logger.warning(f"下载 {road_type} 失败: {e}")
    
    if not all_roads:
        logger.warning("没有下载到任何道路数据")
        # 返回空GeoDataFrame
        return gpd.GeoDataFrame(columns=['geometry', 'highway', 'length'])
    
    # 合并所有道路
    combined = pd.concat(all_roads, ignore_index=True)
    combined['length'] = combined.apply(
        lambda row: row.geometry.length if row.geometry else 0, 
        axis=1
    )
    
    logger.info(f"道路数据汇总: {len(combined)} 条")
    return combined


def project_roads_to_utm(
    roads_gdf: gpd.GeoDataFrame,
    extent: Tuple[float, float, float, float]
) -> gpd.GeoDataFrame:
    """
    将道路数据投影到UTM坐标系
    
    Parameters:
    -----------
    roads_gdf : gpd.GeoDataFrame
        WGS84道路数据
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    
    Returns:
    --------
    gpd.GeoDataFrame
        投影后的道路数据
    """
    minx, miny, maxx, maxy = extent
    center_lon = (minx + maxx) / 2
    center_lat = (miny + maxy) / 2
    
    # 计算最佳UTMzone
    utm_zone = int((center_lon + 180) / 6) + 1
    crs = f"+proj=utm +zone={utm_zone} +datum=WGS84 +units=m +no_defs"
    
    # 如果在北半球
    if center_lat > 0:
        crs = f"+proj=utm +zone={utm_zone} +north +datum=WGS84 +units=m +no_defs"
    
    logger.info(f"投影到 UTM Zone {utm_zone}")
    
    roads_projected = roads_gdf.to_crs(crs)
    
    return roads_projected


def roads_to_raster(
    roads_gdf: gpd.GeoDataFrame,
    output_path: str,
    resolution: float = 30.0,
    extent: Optional[Tuple[float, float, float, float]] = None,
    default_value: float = 1.0,
    all_touched: bool = True
) -> str:
    """
    将道路矢量栅格化
    
    Parameters:
    -----------
    roads_gdf : gpd.GeoDataFrame
        道路矢量数据（已投影）
    output_path : str
        输出路径
    resolution : float
        分辨率（米）
    extent : tuple, optional
        范围 (minx, miny, maxx, maxy)
    default_value : float
        道路栅格值
    all_touched : bool
        是否栅格化所有接触的像素
    
    Returns:
    --------
    str
        输出栅格路径
    """
    logger.info("栅格化道路数据...")
    
    # 获取范围
    if extent is None:
        bounds = roads_gdf.total_bounds
        extent = (bounds[0], bounds[1], bounds[2], bounds[3])
    
    minx, miny, maxx, maxy = extent
    
    # 计算行列数
    width = int((maxx - minx) / resolution)
    height = int((maxy - miny) / resolution)
    
    # 创建变换
    transform = rasterio.transform.from_origin(minx, maxy, resolution, resolution)
    
    # 创建输出数组
    raster_data = np.zeros((height, width), dtype=np.float32)
    
    # 栅格化每条道路
    for idx, row in tqdm(roads_gdf.iterrows(), total=len(roads_gdf), desc="栅格化"):
        geometry = row.geometry
        
        if geometry is None or geometry.is_empty:
            continue
        
        try:
            # 使用rasterio的rasterize
            from rasterio.features import rasterize
            
            shapes = [(geometry, default_value)]
            burned = rasterize(
                shapes,
                out_shape=(height, width),
                transform=transform,
                all_touched=all_touched
            )
            raster_data = np.maximum(raster_data, burned)
            
        except Exception as e:
            logger.warning(f"栅格化失败: {e}")
    
    # 写入GeoTIFF
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    out_meta = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': 1,
        'dtype': 'float32',
        'crs': roads_gdf.crs,
        'transform': transform,
        'nodata': 0,
        'compress': 'lzw',
        'tiled': True
    }
    
    with rasterio.open(output_path, 'w', **out_meta) as dst:
        dst.write(raster_data, 1)
    
    logger.info(f"道路栅格化完成: {output_path}")
    return str(output_path)


def calculate_euclidean_distance(
    road_raster_path: str,
    output_path: str,
    max_distance: Optional[float] = None
) -> str:
    """
    计算道路欧氏距离栅格
    
    Parameters:
    -----------
    road_raster_path : str
        道路栅格路径（值为1表示道路）
    output_path : str
        输出距离栅格路径
    max_distance : float, optional
        最大距离（米），None表示无限制
    
    Returns:
    --------
    str
        距离栅格路径
    """
    logger.info("计算道路欧氏距离...")
    
    with rasterio.open(road_raster_path) as src:
        road_data = src.read(1)
        meta = src.meta.copy()
        transform = src.transform
        resolution = src.res[0]
    
    # 计算距离
    # 使用scipy的distance_transform_edt
    # 道路位置为0（源），非道路位置为需要计算的距离
    
    # 创建二值数组：1表示道路，0表示非道路
    road_binary = (road_data > 0).astype(np.uint8)
    
    # 计算距离（单位：像素）
    distance_pixels = ndimage.distance_transform_edt(1 - road_binary)
    
    # 转换为实际距离（米）
    distance_meters = distance_pixels * resolution
    
    # 限制最大距离
    if max_distance is not None:
        distance_meters = np.minimum(distance_meters, max_distance)
    
    # 更新元数据
    meta.update({
        'dtype': 'float32',
        'nodata': -9999
    })
    
    # 处理nodata区域
    # 原始nodata区域保持nodata
    if 'nodata' in meta and meta['nodata'] is not None:
        nodata_mask = (road_data == meta['nodata'])
        distance_meters[nodata_mask] = -9999
    
    # 写入输出
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(distance_meters.astype(np.float32), 1)
    
    # 统计
    valid_data = distance_meters[distance_meters > 0]
    if len(valid_data) > 0:
        logger.info(f"距离统计: min={valid_data.min():.1f}m, max={valid_data.max():.1f}m, mean={valid_data.mean():.1f}m")
    
    logger.info(f"欧氏距离计算完成: {output_path}")
    return str(output_path)


def process_roads(
    extent: Tuple[float, float, float, float],
    output_dir: str,
    resolution: float = 30.0,
    network_type: str = "drive",
    max_distance: Optional[float] = None,
    road_types: Optional[List[str]] = None
) -> str:
    """
    完整的道路数据处理流程
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    output_dir : str
        输出目录
    resolution : float
        目标分辨率（米）
    network_type : str
        网络类型
    max_distance : float, optional
        最大距离
    road_types : List[str], optional
        道路类型列表
    
    Returns:
    --------
    str
        道路距离栅格文件路径
    """
    from .gdal_utils import gdal_warp, get_raster_stats
    
    output_path = Path(output_dir)
    vector_dir = output_path / "vector"
    vector_dir.mkdir(parents=True, exist_ok=True)
    
    # 步骤1: 下载OSM道路数据
    logger.info("=" * 60)
    logger.info("步骤1: 下载OSM道路数据")
    logger.info("=" * 60)
    
    try:
        if road_types:
            roads_gdf = download_osm_roads_advanced(extent, road_types)
        else:
            roads_gdf = download_osm_roads(extent, network_type)
        
        # 保存矢量数据
        vector_file = vector_dir / "roads.shp"
        roads_gdf.to_file(vector_file)
        logger.info(f"道路矢量保存: {vector_file}")
        
    except Exception as e:
        logger.warning(f"OSM下载失败: {e}")
        logger.info("创建示例道路数据用于演示...")
        
        # 创建示例道路数据
        roads_gdf = create_sample_roads(extent)
        vector_file = vector_dir / "roads_sample.shp"
        roads_gdf.to_file(vector_file)
    
    # 步骤2: 投影到UTM
    logger.info("=" * 60)
    logger.info("步骤2: 投影到UTM坐标系")
    logger.info("=" * 60)
    
    roads_projected = project_roads_to_utm(roads_gdf, extent)
    
    # 步骤3: 栅格化
    logger.info("=" * 60)
    logger.info("步骤3: 栅格化道路")
    logger.info("=" * 60)
    
    # 计算投影后的范围
    bounds = roads_projected.total_bounds
    proj_extent = (bounds[0], bounds[1], bounds[2], bounds[3])
    
    road_raster = output_path / "road_binary.tif"
    roads_to_raster(
        roads_projected,
        str(road_raster),
        resolution=resolution,
        extent=proj_extent
    )
    
    # 步骤4: 计算欧氏距离
    logger.info("=" * 60)
    logger.info("步骤4: 计算道路欧氏距离")
    logger.info("=" * 60)
    
    dist_raster = output_path / "dist_road_30m.tif"
    calculate_euclidean_distance(
        str(road_raster),
        str(dist_raster),
        max_distance=max_distance
    )
    
    # 步骤5: 如需要，重投影回WGS84
    # （如需与其他数据叠加，可能需要统一坐标系）
    
    stats = get_raster_stats(str(dist_raster))
    logger.info(f"道路距离栅格统计: min={stats['min']:.1f}m, max={stats['max']:.1f}m, mean={stats['mean']:.1f}m")
    
    return str(dist_raster)


def create_sample_roads(
    extent: Tuple[float, float, float, float],
    num_roads: int = 50
) -> gpd.GeoDataFrame:
    """
    创建示例道路数据（用于测试）
    
    Parameters:
    -----------
    extent : tuple
        范围 (minx, miny, maxx, maxy)
    num_roads : int
        生成道路数量
    
    Returns:
    --------
    gpd.GeoDataFrame
        道路矢量数据
    """
    minx, miny, maxx, maxy = extent
    
    logger.info(f"创建示例道路数据: {num_roads} 条")
    
    roads = []
    
    # 创建一些随机道路线段
    np.random.seed(456)
    
    # 主要道路（东西方向）
    for i in range(num_roads // 3):
        y = miny + (maxy - miny) * np.random.random()
        x1 = minx
        x2 = maxx
        # 添加一些弯曲
        mid_x = (x1 + x2) / 2 + (np.random.random() - 0.5) * (maxx - minx) * 0.3
        mid_y = y + (np.random.random() - 0.5) * (maxy - miny) * 0.1
        
        line = LineString([
            (x1, y),
            (mid_x, mid_y),
            (x2, y)
        ])
        roads.append({
            'geometry': line,
            'highway': 'primary',
            'name': f'Road_{i+1}E'
        })
    
    # 次要道路（南北方向）
    for i in range(num_roads // 3):
        x = minx + (maxx - minx) * np.random.random()
        y1 = miny
        y2 = maxy
        mid_x = x + (np.random.random() - 0.5) * (maxx - minx) * 0.1
        
        line = LineString([
            (x, y1),
            (mid_x, (y1 + y2) / 2),
            (x, y2)
        ])
        roads.append({
            'geometry': line,
            'highway': 'secondary',
            'name': f'Road_{i+1}N'
        })
    
    # 支路（随机方向）
    for i in range(num_roads - 2 * (num_roads // 3)):
        start_x = minx + (maxx - minx) * np.random.random()
        start_y = miny + (maxy - miny) * np.random.random()
        angle = np.random.random() * 2 * np.pi
        length = (maxx - minx) * (0.2 + 0.3 * np.random.random())
        
        end_x = start_x + length * np.cos(angle)
        end_y = start_y + length * np.sin(angle)
        
        # 确保在范围内
        end_x = max(minx, min(maxx, end_x))
        end_y = max(miny, min(maxy, end_y))
        
        line = LineString([(start_x, start_y), (end_x, end_y)])
        roads.append({
            'geometry': line,
            'highway': 'tertiary',
            'name': f'Road_{i+1}R'
        })
    
    # 创建GeoDataFrame
    gdf = gpd.GeoDataFrame(roads, crs="EPSG:4326")
    
    # 计算长度（米）
    gdf['length'] = gdf.geometry.length * 111120  # 近似转换
    
    logger.info(f"创建完成: {len(gdf)} 条道路")
    return gdf


class RoadDownloader:
    """道路数据下载器类"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download(
        self,
        extent: Tuple[float, float, float, float],
        network_type: str = "drive"
    ) -> gpd.GeoDataFrame:
        """下载道路数据"""
        return download_osm_roads(extent, network_type)
    
    def process(
        self,
        extent: Tuple[float, float, float, float],
        resolution: float = 30.0,
        max_distance: Optional[float] = None
    ) -> str:
        """完整处理流程"""
        return process_roads(
            extent,
            str(self.output_dir),
            resolution=resolution,
            max_distance=max_distance
        )


def create_sample_distance_raster(
    extent: Tuple[float, float, float, float],
    output_path: str,
    resolution: float = 30.0
) -> str:
    """
    创建示例道路距离栅格（用于测试）
    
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
        距离栅格文件路径
    """
    # 先创建示例道路
    roads_gdf = create_sample_roads(extent, num_roads=30)
    
    # 投影到UTM
    roads_projected = project_roads_to_utm(roads_gdf, extent)
    
    # 栅格化
    bounds = roads_projected.total_bounds
    proj_extent = (bounds[0], bounds[1], bounds[2], bounds[3])
    
    temp_raster = str(Path(output_path).parent / "temp_road.tif")
    
    roads_to_raster(
        roads_projected,
        temp_raster,
        resolution=resolution,
        extent=proj_extent
    )
    
    # 计算距离
    result = calculate_euclidean_distance(temp_raster, output_path)
    
    # 清理临时文件
    Path(temp_raster).unlink(missing_ok=True)
    
    return result