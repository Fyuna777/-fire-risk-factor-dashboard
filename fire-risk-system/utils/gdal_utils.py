# =============================================================================
# GDAL 工具模块
# GDAL Utilities Module for Raster Processing
# =============================================================================

import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import rasterio
from rasterio.warp import calculate_default_crs, reproject, Resampling
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from loguru import logger
import geopandas as gpd
from shapely.geometry import box


# =============================================================================
# 基础GDAL命令封装
# =============================================================================

def run_gdal_command(
    command: List[str],
    env: Optional[dict] = None,
    capture_output: bool = True
) -> subprocess.CompletedProcess:
    """执行GDAL命令"""
    logger.debug(f"执行GDAL命令: {' '.join(command)}")
    
    # 继承当前环境变量
    cmd_env = os.environ.copy()
    if env:
        cmd_env.update(env)
    
    try:
        result = subprocess.run(
            command,
            capture_output=capture_output,
            text=True,
            check=True,
            env=cmd_env
        )
        if result.stdout:
            logger.debug(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"GDAL命令执行失败: {e.stderr}")
        raise


def gdal_info(path: str) -> dict:
    """获取栅格文件信息"""
    result = run_gdal_command(['gdalinfo', '-json', path])
    import json
    return json.loads(result.stdout)


def gdal_translate(
    src_path: str,
    dst_path: str,
    options: Optional[List[str]] = None,
    creation_options: Optional[List[str]] = None
) -> None:
    """GDAL翻译命令封装"""
    cmd = ['gdal_translate']
    
    if options:
        cmd.extend(options)
    
    if creation_options:
        cmd.extend(['-co', ' '.join(creation_options)] if isinstance(creation_options, str) else 
                   [item for co in creation_options for item in ['-co', co]])
    
    cmd.extend([src_path, dst_path])
    
    run_gdal_command(cmd)
    logger.info(f"栅格转换完成: {dst_path}")


def gdal_warp(
    src_path: str,
    dst_path: str,
    options: Optional[List[str]] = None,
    creation_options: Optional[List[str]] = None,
    dst_crs: Optional[str] = None,
    dst_resolution: Optional[float] = None,
    dst_nodata: Optional[float] = None,
    crop_to_cutline: bool = False,
    cutline_path: Optional[str] = None
) -> None:
    """GDAL重投影/镶嵌命令封装"""
    cmd = ['gdalwarp']
    
    if options:
        cmd.extend(options)
    
    if dst_crs:
        cmd.extend(['-t_srs', dst_crs])
    
    if dst_resolution:
        cmd.extend(['-tr', str(dst_resolution), str(dst_resolution)])
    
    if dst_nodata is not None:
        cmd.extend(['-dstnodata', str(dst_nodata)])
    
    if crop_to_cutline and cutline_path:
        cmd.extend(['-cutline', cutline_path])
    
    if creation_options:
        for co in creation_options:
            cmd.extend(['-co', co])
    
    cmd.extend(['-overwrite', src_path, dst_path])
    
    run_gdal_command(cmd)
    logger.info(f"栅格重投影完成: {dst_path}")


def gdal_merge(
    src_files: List[str],
    dst_path: str,
    options: Optional[List[str]] = None,
    creation_options: Optional[List[str]] = None,
    nodata: Optional[float] = None,
    separate: bool = False
) -> None:
    """GDAL合并命令封装"""
    cmd = ['gdal_merge.py']
    
    if options:
        cmd.extend(options)
    
    if nodata is not None:
        cmd.extend(['-n', str(nodata), '-a_nodata', str(nodata)])
    
    if separate:
        cmd.append('-separate')
    
    if creation_options:
        cmd.extend(['-co', f'{opt}' for opt in creation_options])
    
    cmd.extend(['-o', dst_path] + src_files)
    
    run_gdal_command(cmd)
    logger.info(f"栅格合并完成: {dst_path}")


def gdal_calc(
    input_files: List[str],
    output_path: str,
    calc_expr: str,
    creation_options: Optional[List[str]] = None,
    NoData_value: Optional[float] = None,
    datatype: str = 'Float32'
) -> None:
    """GDAL计算器封装"""
    cmd = ['gdal_calc.py']
    
    # 添加输入文件
    for i, f in enumerate(input_files):
        cmd.extend([f'--input_file{i+1}={f}'])
    
    cmd.extend(['--calc', calc_expr])
    cmd.extend(['--outfile', output_path])
    cmd.extend(['--type', datatype])
    
    if NoData_value is not None:
        cmd.extend(['--NoDataValue', str(NoData_value)])
    
    if creation_options:
        cmd.extend(['--co', f'{opt}' for opt in creation_options])
    
    run_gdal_command(cmd)
    logger.info(f"栅格计算完成: {output_path}")


def gdal_rasterize(
    vector_path: str,
    raster_path: str,
    output_path: str,
    attribute: Optional[str] = None,
    burn_values: Optional[List[float]] = None,
    all_touched: bool = False,
    creation_options: Optional[List[str]] = None
) -> None:
    """GDAL栅格化命令封装"""
    cmd = ['gdal_rasterize']
    
    if attribute:
        cmd.extend(['-a', attribute])
    elif burn_values:
        cmd.extend(['-burn', str(v) for v in burn_values])
    
    if all_touched:
        cmd.append('-at')
    
    if creation_options:
        cmd.extend(['-co', f'{opt}' for opt in creation_options])
    
    cmd.extend(['-te', raster_path, output_path])
    cmd.extend(['-tr', raster_path, vector_path])
    
    cmd.extend([vector_path, output_path])
    
    run_gdal_command(cmd)
    logger.info(f"栅格化完成: {output_path}")


# =============================================================================
# 高级栅格处理函数
# =============================================================================

def merge_and_project_rasters(
    input_files: List[str],
    output_path: str,
    target_crs: str = 'EPSG:4326',
    target_resolution: Optional[float] = None,
    nodata: float = -9999,
    merge_options: Optional[List[str]] = None
) -> None:
    """合并并重投影多个栅格文件"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_merge = Path(tmpdir) / 'merged.tif'
        
        # 步骤1: 合并栅格
        logger.info(f"合并 {len(input_files)} 个栅格文件...")
        gdal_merge(
            input_files,
            str(tmp_merge),
            nodata=nodata,
            creation_options=['COMPRESS=LZW', 'TILED=YES']
        )
        
        # 步骤2: 重投影
        logger.info(f"重投影到 {target_crs}...")
        if target_resolution:
            warp_options = ['-r', 'bilinear']
        else:
            warp_options = []
        
        gdal_warp(
            str(tmp_merge),
            output_path,
            dst_crs=target_crs,
            dst_resolution=target_resolution,
            dst_nodata=nodata,
            creation_options=['COMPRESS=LZW', 'TILED=YES'],
            options=warp_options
        )


def clip_raster(
    input_path: str,
    output_path: str,
    extent: Tuple[float, float, float, float],  # minx, miny, maxx, maxy
    nodata: float = -9999
) -> None:
    """裁剪栅格到指定范围"""
    minx, miny, maxx, maxy = extent
    
    gdal_warp(
        input_path,
        output_path,
        options=['-te', str(minx), str(miny), str(maxx), str(maxy)],
        dst_nodata=nodata,
        creation_options=['COMPRESS=LZW', 'TILED=YES']
    )


def resample_raster(
    input_path: str,
    output_path: str,
    target_resolution: float,
    resampling: str = 'bilinear'
) -> None:
    """重采样栅格"""
    gdal_warp(
        input_path,
        output_path,
        dst_resolution=target_resolution,
        options=['-r', resampling],
        creation_options=['COMPRESS=LZW', 'TILED=YES']
    )


def create_proximity_raster(
    vector_path: str,
    output_path: str,
    reference_raster: str,
    nodata: float = -9999,
    max_distance: Optional[float] = None,
    values: Optional[List[int]] = None
) -> None:
    """创建距离栅格（欧氏距离）"""
    # 首先栅格化矢量
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_raster = Path(tmpdir) / 'rasterized.tif'
        
        # 获取参考栅格的分辨率和范围
        with rasterio.open(reference_raster) as ref:
            res = ref.res[0]
            extent = ref.bounds
        
        # 栅格化
        cmd = [
            'gdal_rasterize',
            '-burn', '1',
            '-tr', str(res), str(res),
            '-te', str(extent.left), str(extent.bottom), 
                  str(extent.right), str(extent.top),
            '-init', '0',
            vector_path,
            str(tmp_raster)
        ]
        run_gdal_command(cmd)
        
        # 计算距离
        cmd = [
            'gdal_proximity.py',
            str(tmp_raster),
            output_path,
            '-distunits', 'GEO',
            '-nodata', str(nodata)
        ]
        
        if max_distance:
            cmd.extend(['-maxdist', str(max_distance)])
        
        if values:
            cmd.extend(['-values', ' '.join(map(str, values))])
        
        run_gdal_command(cmd)
        
    logger.info(f"距离栅格创建完成: {output_path}")


def calculate_slope_aspect(
    dem_path: str,
    slope_path: Optional[str] = None,
    aspect_path: Optional[str] = None,
    scale: float = 111120
) -> Tuple[Optional[str], Optional[str]]:
    """计算坡度和坡向"""
    if slope_path:
        cmd = ['gdaldem', 'slope', dem_path, slope_path, '-s', str(scale)]
        run_gdal_command(cmd)
        logger.info(f"坡度计算完成: {slope_path}")
    
    if aspect_path:
        cmd = ['gdaldem', 'aspect', dem_path, aspect_path]
        run_gdal_command(cmd)
        logger.info(f"坡向计算完成: {aspect_path}")
    
    return slope_path, aspect_path


# =============================================================================
# 栅格统计与分析
# =============================================================================

def get_raster_stats(path: str) -> dict:
    """获取栅格统计信息"""
    with rasterio.open(path) as src:
        data = src.read(masked=True)
        
        return {
            'width': src.width,
            'height': src.height,
            'crs': str(src.crs),
            'transform': src.transform,
            'bounds': src.bounds,
            'nodata': src.nodata,
            'dtype': src.dtypes[0],
            'count': src.count,
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'mean': float(np.mean(data)),
            'std': float(np.std(data))
        }


def align_rasters(
    reference_path: str,
    input_paths: List[str],
    output_dir: str,
    target_crs: Optional[str] = None,
    resampling: str = 'bilinear'
) -> List[str]:
    """对齐多个栅格到参考栅格"""
    output_paths = []
    
    with rasterio.open(reference_path) as ref:
        ref_crs = str(ref.crs)
        ref_transform = ref.transform
        ref_res = ref.res
        ref_bounds = ref.bounds
    
    for input_path in input_paths:
        filename = Path(input_path).name
        output_path = Path(output_dir) / f"aligned_{filename}"
        
        gdal_warp(
            input_path,
            str(output_path),
            dst_crs=target_crs or ref_crs,
            dst_resolution=ref_res[0],
            creation_options=['COMPRESS=LZW', 'TILED=YES'],
            options=['-r', resampling]
        )
        
        output_paths.append(str(output_path))
    
    return output_paths


def validate_raster_alignment(
    raster_paths: List[str]
) -> bool:
    """验证多个栅格是否对齐（分辨率、范围、CRS）"""
    if len(raster_paths) < 2:
        return True
    
    with rasterio.open(raster_paths[0]) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_res = ref.res
        ref_bounds = ref.bounds
    
    for path in raster_paths[1:]:
        with rasterio.open(path) as src:
            if src.crs != ref_crs:
                logger.error(f"CRS不匹配: {path}")
                return False
            
            if src.res != ref_res:
                logger.error(f"分辨率不匹配: {path}")
                return False
            
            if not np.allclose([src.bounds.left, src.bounds.bottom, 
                               src.bounds.right, src.bounds.top],
                              [ref_bounds.left, ref_bounds.bottom,
                               ref_bounds.right, ref_bounds.top],
                              atol=0.01):
                logger.error(f"范围不匹配: {path}")
                return False
    
    logger.info("所有栅格已对齐")
    return True