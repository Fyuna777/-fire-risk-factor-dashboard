# =============================================================================
# 实验报告生成模块
# Experiment Report Generation Module
# =============================================================================

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
from loguru import logger
import rasterio
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import geopandas as gpd
from shapely.geometry import box
import jinja2


def generate_raster_quicklook(
    raster_path: str,
    output_path: str,
    title: Optional[str] = None,
    cmap: str = 'terrain',
    figsize: Tuple[int, int] = (10, 8)
) -> str:
    """
    生成栅格数据快速浏览图
    
    Parameters:
    -----------
    raster_path : str
        栅格文件路径
    output_path : str
        输出图像路径
    title : str, optional
        标题
    cmap : str
        色板名称
    figsize : tuple
        图像尺寸
    
    Returns:
    --------
    str
        输出图像路径
    """
    logger.info(f"生成快速浏览图: {raster_path}")
    
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        extent = src.bounds
        transform = src.transform
        
        # 处理nodata
        nodata = src.nodata
        if nodata is not None:
            data = np.ma.masked_equal(data, nodata)
        
        # 统计信息
        valid_data = data[~data.mask] if hasattr(data, 'mask') else data[data != nodata]
        vmin = np.nanmin(valid_data) if len(valid_data) > 0 else 0
        vmax = np.nanmax(valid_data) if len(valid_data) > 0 else 1
    
    # 创建图像
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制栅格
    im = ax.imshow(
        data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[extent.left, extent.right, extent.bottom, extent.top],
        origin='upper'
    )
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Value', fontsize=12)
    
    # 设置标题
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    else:
        ax.set_title(Path(raster_path).stem, fontsize=14, fontweight='bold')
    
    # 添加统计信息
    stats_text = f'Min: {vmin:.2f}\nMax: {vmax:.2f}\nMean: {np.mean(valid_data):.2f}'
    ax.text(
        0.02, 0.98, stats_text,
        transform=ax.transAxes,
        verticalalignment='top',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"快速浏览图已保存: {output_path}")
    return str(output_path)


def generate_landuse_risk_legend() -> Dict[int, str]:
    """生成土地利用火灾风险图例"""
    return {
        1: "低风险 (水体/雪盖)",
        2: "低风险 (湿地/人工表面)",
        3: "较低风险",
        4: "中等风险 (裸地/耕地)",
        5: "中等偏高风险 (草地/灌木)",
        6: "较高风险",
        7: "高风险",
        8: "高风险 (森林)",
        9: "极高风险",
        10: "极高风险"
    }


def create_comparison_figure(
    raster_files: List[Tuple[str, str, str]],
    output_path: str,
    figsize: Tuple[int, int] = (18, 6)
) -> str:
    """
    创建多栅格对比图
    
    Parameters:
    -----------
    raster_files : List[Tuple[str, str, str]]
        [(raster_path, title, colormap), ...]
    output_path : str
        输出图像路径
    figsize : tuple
    
    Returns:
    --------
    str
        输出图像路径
    """
    n = len(raster_files)
    
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    
    for idx, (raster_path, title, cmap) in enumerate(raster_files):
        ax = axes[idx]
        
        with rasterio.open(raster_path) as src:
            data = src.read(1)
            extent = src.bounds
            
            nodata = src.nodata
            if nodata is not None:
                data = np.ma.masked_equal(data, nodata)
        
        im = ax.imshow(
            data,
            cmap=cmap,
            extent=[extent.left, extent.right, extent.bottom, extent.top],
            origin='upper'
        )
        
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"对比图已保存: {output_path}")
    return str(output_path)


def verify_data_alignment(
    raster_files: List[str],
    tolerance: float = 0.01
) -> Dict[str, Any]:
    """
    验证栅格数据对齐
    
    Parameters:
    -----------
    raster_files : List[str]
        栅格文件路径列表
    tolerance : float
        允许的误差
    
    Returns:
    --------
    Dict
        验证结果
    """
    logger.info("验证栅格数据对齐...")
    
    ref_meta = None
    ref_path = None
    results = {
        'aligned': True,
        'reference': None,
        'details': []
    }
    
    for raster_path in raster_files:
        with rasterio.open(raster_path) as src:
            meta = {
                'crs': str(src.crs),
                'transform': src.transform,
                'width': src.width,
                'height': src.height,
                'res': src.res,
                'bounds': src.bounds
            }
        
        if ref_meta is None:
            ref_meta = meta
            ref_path = raster_path
            results['reference'] = raster_path
        else:
            # 检查CRS
            crs_match = str(meta['crs']) == str(ref_meta['crs'])
            
            # 检查分辨率
            res_match = (
                abs(meta['res'][0] - ref_meta['res'][0]) < tolerance and
                abs(meta['res'][1] - ref_meta['res'][1]) < tolerance
            )
            
            # 检查行列数
            shape_match = (
                meta['width'] == ref_meta['width'] and
                meta['height'] == ref_meta['height']
            )
            
            # 检查范围
            bounds_match = (
                abs(meta['bounds'].left - ref_meta['bounds'].left) < tolerance and
                abs(meta['bounds'].right - ref_meta['bounds'].right) < tolerance and
                abs(meta['bounds'].top - ref_meta['bounds'].top) < tolerance and
                abs(meta['bounds'].bottom - ref_meta['bounds'].bottom) < tolerance
            )
            
            aligned = crs_match and res_match and shape_match and bounds_match
            
            results['details'].append({
                'path': raster_path,
                'crs_match': crs_match,
                'res_match': res_match,
                'shape_match': shape_match,
                'bounds_match': bounds_match,
                'aligned': aligned
            })
            
            if not aligned:
                results['aligned'] = False
    
    if results['aligned']:
        logger.success("所有栅格数据已对齐")
    else:
        logger.warning("部分栅格数据未对齐")
    
    return results


def get_raster_info(raster_path: str) -> Dict[str, Any]:
    """
    获取栅格信息
    
    Parameters:
    -----------
    raster_path : str
        栅格文件路径
    
    Returns:
    --------
    Dict
        栅格信息
    """
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        
        nodata = src.nodata
        if nodata is not None:
            valid_data = data[data != nodata]
        else:
            valid_data = data[~np.isnan(data)]
        
        info = {
            'path': raster_path,
            'name': Path(raster_path).name,
            'crs': str(src.crs),
            'driver': src.driver,
            'width': src.width,
            'height': src.height,
            'count': src.count,
            'dtype': src.dtypes[0],
            'res': src.res,
            'bounds': {
                'left': src.bounds.left,
                'right': src.bounds.right,
                'top': src.bounds.top,
                'bottom': src.bounds.bottom
            },
            'nodata': nodata,
            'stats': {
                'min': float(np.min(valid_data)) if len(valid_data) > 0 else None,
                'max': float(np.max(valid_data)) if len(valid_data) > 0 else None,
                'mean': float(np.mean(valid_data)) if len(valid_data) > 0 else None,
                'std': float(np.std(valid_data)) if len(valid_data) > 0 else None
            }
        }
    
    return info


def generate_experiment_report(
    output_dir: str,
    dem_path: Optional[str] = None,
    landuse_risk_path: Optional[str] = None,
    dist_road_path: Optional[str] = None,
    config: Optional[Dict] = None,
    template_path: Optional[str] = None,
    output_report: str = "experiment_report.md"
) -> str:
    """
    生成实验报告
    
    Parameters:
    -----------
    output_dir : str
        输出目录
    dem_path : str, optional
        DEM文件路径
    landuse_risk_path : str, optional
        土地利用火灾风险文件路径
    dist_road_path : str, optional
        道路距离文件路径
    config : Dict, optional
        配置信息
    template_path : str, optional
        模板路径
    output_report : str
        输出报告文件名
    
    Returns:
    --------
    str
        报告文件路径
    """
    logger.info("生成实验报告...")
    
    output_path = Path(output_dir)
    report_path = output_path / output_report
    
    # 收集栅格信息
    raster_info = []
    
    if dem_path and Path(dem_path).exists():
        info = get_raster_info(dem_path)
        info['type'] = 'DEM (数字高程模型)'
        info['description'] = 'SRTM 30m 分辨率高程数据'
        raster_info.append(info)
    
    if landuse_risk_path and Path(landuse_risk_path).exists():
        info = get_raster_info(landuse_risk_path)
        info['type'] = '土地利用火灾风险'
        info['description'] = 'Globeland30重分类为火灾风险等级'
        raster_info.append(info)
    
    if dist_road_path and Path(dist_road_path).exists():
        info = get_raster_info(dist_road_path)
        info['type'] = '道路距离'
        info['description'] = 'OSM道路欧氏距离栅格'
        raster_info.append(info)
    
    # 生成快速浏览图
    quicklook_dir = output_path / "quicklooks"
    quicklook_dir.mkdir(exist_ok=True)
    
    quicklooks = {}
    
    if dem_path and Path(dem_path).exists():
        try:
            ql_path = quicklook_dir / "dem_quicklook.png"
            generate_raster_quicklook(
                dem_path,
                str(ql_path),
                title='DEM (数字高程模型)',
                cmap='terrain'
            )
            quicklooks['DEM'] = str(ql_path)
        except Exception as e:
            logger.warning(f"生成DEM快速浏览图失败: {e}")
    
    if landuse_risk_path and Path(landuse_risk_path).exists():
        try:
            ql_path = quicklook_dir / "landuse_risk_quicklook.png"
            # 使用红黄色阶表示风险
            generate_raster_quicklook(
                landuse_risk_path,
                str(ql_path),
                title='火灾风险等级 (1-10)',
                cmap='YlOrRd'
            )
            quicklooks['火灾风险'] = str(ql_path)
        except Exception as e:
            logger.warning(f"生成火灾风险快速浏览图失败: {e}")
    
    if dist_road_path and Path(dist_road_path).exists():
        try:
            ql_path = quicklook_dir / "dist_road_quicklook.png"
            generate_raster_quicklook(
                dist_road_path,
                str(ql_path),
                title='道路距离 (米)',
                cmap='Blues'
            )
            quicklooks['道路距离'] = str(ql_path)
        except Exception as e:
            logger.warning(f"生成道路距离快速浏览图失败: {e}")
    
    # 验证数据对齐
    raster_files = [r['path'] for r in raster_info]
    alignment_results = verify_data_alignment(raster_files) if len(raster_files) > 1 else {'aligned': True}
    
    # 生成报告内容
    report_content = f"""# 森林火灾风险评价实验报告

**生成时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. 实验概述

本实验旨在构建森林火灾风险评价数据自动化获取与预处理系统，实现以下数据源的自动下载、处理与标准化：

- **DEM高程数据**: NASA SRTM 30m分辨率
- **土地利用数据**: 清华大学Globeland30 30m分辨率，重分类为火灾风险等级
- **道路数据**: OpenStreetMap道路网，生成欧氏距离栅格

---

## 2. 实验参数

"""
    
    if config:
        report_content += f"""### 2.1 区域范围
- **最小经度**: {config.get('extent', [0])[0]:.4f}°
- **最小纬度**: {config.get('extent', [0])[1]:.4f}°
- **最大经度**: {config.get('extent', [0])[2]:.4f}°
- **最大纬度**: {config.get('extent', [0])[3]:.4f}°

### 2.2 处理参数
- **目标分辨率**: {config.get('resolution', 30)} 米
- **目标坐标系**: {config.get('target_crs', 'EPSG:4326')}
- **数据年份**: {config.get('year', 2020)}

"""
    
    report_content += f"""---

## 3. 输出数据

### 3.1 数据清单

"""
    
    for info in raster_info:
        report_content += f"""#### {info['type']}
- **文件**: `{info['name']}`
- **描述**: {info['description']}
- **坐标参考系**: {info['crs']}
- **分辨率**: {info['res'][0]:.2f} x {info['res'][1]:.2f} 米
- **行列数**: {info['width']} x {info['height']}
- **数据范围**: 
  - 左下: ({info['bounds']['left']:.4f}°, {info['bounds']['bottom']:.4f}°)
  - 右上: ({info['bounds']['right']:.4f}°, {info['bounds']['top']:.4f}°)
- **统计信息**:
  - 最小值: {info['stats']['min']:.4f}
  - 最大值: {info['stats']['max']:.4f}
  - 平均值: {info['stats']['mean']:.4f}
  - 标准差: {info['stats']['std']:.4f}

"""
    
    report_content += """### 3.2 火灾风险等级说明

| 等级 | 风险类型 | 地物类型 |
|:----:|:--------:|:---------|
| 1 | 极低风险 | 水体、雪盖 |
| 2 | 低风险 | 湿地、人工表面 |
| 3 | 较低风险 | - |
| 4 | 中等风险 | 裸地、耕地 |
| 5 | 中等偏高风险 | 草地、灌木丛 |
| 6 | 较高风险 | - |
| 7 | 高风险 | - |
| 8 | 很高风险 | 森林 |
| 9-10 | 极高风险 | - |

"""
    
    # 数据对齐验证
    report_content += """---

## 4. 数据质量检查

### 4.1 空间对齐验证

"""
    
    if alignment_results.get('aligned'):
        report_content += "✅ **所有栅格数据已对齐** - 具有相同的空间范围、分辨率和坐标系\n\n"
    else:
        report_content += "⚠️ **部分栅格数据未完全对齐** - 请检查以下详情:\n\n"
        for detail in alignment_results.get('details', []):
            status = "✅" if detail['aligned'] else "❌"
            report_content += f"- {status} `{Path(detail['path']).name}`\n"
        report_content += "\n"
    
    # 快速浏览图
    report_content += """### 4.2 快速浏览图

"""
    
    for name, ql_path in quicklooks.items():
        rel_path = Path(ql_path).name
        report_content += f"""**{name}**

![Quicklook](quicklooks/{rel_path})

"""
    
    # 数据来源
    report_content += """---

## 5. 数据来源说明

| 数据类型 | 数据源 | 分辨率 | 说明 |
|:--------:|:-------|:------:|:-----|
| DEM | NASA SRTM v003 | 30m | NASA Earthdata / USGS EarthExplorer |
| 土地利用 | 清华大学 Globeland30 | 30m | 全球土地覆盖数据 |
| 道路 | OpenStreetMap | - | 道路网矢量数据 |

---

## 6. 下一步建议

1. **权重叠加模型**: 使用AHP或熵权法确定各因子权重
2. **空间叠加**: 使用GIS叠加分析计算综合火灾风险指数
3. **精度验证**: 与历史火灾数据进行对比验证
4. **时间序列**: 扩展为多时相分析

---

*报告由森林火灾风险评价数据自动化系统生成*
"""
    
    # 写入报告
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    logger.success(f"实验报告已生成: {report_path}")
    return str(report_path)


class ExperimentReporter:
    """实验报告生成器类"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.raster_files = {}
    
    def add_raster(self, name: str, path: str):
        """添加栅格文件"""
        self.raster_files[name] = path
    
    def add_config(self, config: Dict):
        """添加配置信息"""
        self.config = config
    
    def generate(
        self,
        output_report: str = "experiment_report.md"
    ) -> str:
        """生成报告"""
        return generate_experiment_report(
            str(self.output_dir),
            dem_path=self.raster_files.get('dem'),
            landuse_risk_path=self.raster_files.get('landuse_risk'),
            dist_road_path=self.raster_files.get('dist_road'),
            config=getattr(self, 'config', None),
            output_report=output_report
        )
    
    def generate_quicklooks(self) -> Dict[str, str]:
        """生成快速浏览图"""
        quicklooks = {}
        
        if 'dem' in self.raster_files:
            ql_path = self.output_dir / "quicklooks" / "dem.png"
            generate_raster_quicklook(
                self.raster_files['dem'],
                str(ql_path),
                title='DEM',
                cmap='terrain'
            )
            quicklooks['dem'] = str(ql_path)
        
        if 'landuse_risk' in self.raster_files:
            ql_path = self.output_dir / "quicklooks" / "landuse_risk.png"
            generate_raster_quicklook(
                self.raster_files['landuse_risk'],
                str(ql_path),
                title='Fire Risk',
                cmap='YlOrRd'
            )
            quicklooks['landuse_risk'] = str(ql_path)
        
        if 'dist_road' in self.raster_files:
            ql_path = self.output_dir / "quicklooks" / "dist_road.png"
            generate_raster_quicklook(
                self.raster_files['dist_road'],
                str(ql_path),
                title='Road Distance',
                cmap='Blues'
            )
            quicklooks['dist_road'] = str(ql_path)
        
        return quicklooks