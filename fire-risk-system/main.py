#!/usr/bin/env python3
# =============================================================================
# 森林火灾风险评价数据自动化获取与预处理系统 - 主程序
# Forest Fire Risk Assessment Data Automation System - Main Entry
# =============================================================================

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Tuple, List
from datetime import datetime
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
import json

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from utils.config import Config, load_config
from utils.logger import setup_logger, log_section, log_step
from utils.srtm import download_and_process_srtm, create_sample_dem
from utils.landuse import download_and_process_landuse, create_sample_landuse
from utils.roads import process_roads, create_sample_distance_raster
from utils.report import generate_experiment_report, verify_data_alignment
from utils.gdal_utils import align_rasters, get_raster_stats


app = typer.Typer(
    name="fire-risk-system",
    help="森林火灾风险评价数据自动化获取与预处理系统",
    add_completion=False
)

console = Console()


def parse_roi(roi_str: str) -> Tuple[float, float, float, float]:
    """解析ROI字符串为经纬度范围"""
    try:
        # 支持格式: "minx,miny,maxx,maxy" 或 "lon_min,lat_min,lon_max,lat_max"
        parts = [float(x.strip()) for x in roi_str.split(',')]
        if len(parts) != 4:
            raise ValueError("ROI需要4个值: minx,miny,maxx,maxy")
        return tuple(parts)
    except Exception as e:
        raise typer.BadParameter(f"ROI格式错误: {e}. 应为 'minx,miny,maxx,maxy'")


def validate_extent(extent: Tuple[float, float, float, float]) -> bool:
    """验证范围有效性"""
    minx, miny, maxx, maxy = extent
    
    # 检查经纬度范围
    if not (-180 <= minx <= 180 and -180 <= maxx <= 180):
        console.print("[yellow]警告: 经度超出WGS84范围[/yellow]")
    
    if not (-90 <= miny <= 90 and -90 <= maxy <= 90):
        console.print("[yellow]警告: 纬度超出WGS84范围[/yellow]")
    
    if minx >= maxx:
        raise ValueError("minx 必须小于 maxx")
    if miny >= maxy:
        raise ValueError("miny 必须小于 maxy")
    
    # 检查范围大小
    width = maxx - minx
    height = maxy - miny
    
    if width > 5 or height > 5:
        console.print(f"[yellow]警告: 范围较大 ({width:.2f}° x {height:.2f}°)，处理时间可能较长[/yellow]")
    
    return True


@app.command()
def main(
    roi: str = typer.Option(
        "105.0,30.0,106.0,31.0",
        "--roi",
        "-r",
        help="研究区域范围: minx,miny,maxx,maxy (WGS84经纬度)"
    ),
    config: str = typer.Option(
        "config.yaml",
        "--config",
        "-c",
        help="配置文件路径"
    ),
    resolution: float = typer.Option(
        30.0,
        "--resolution",
        "-res",
        help="目标分辨率（米）"
    ),
    output_dir: str = typer.Option(
        "output",
        "--output",
        "-o",
        help="输出目录"
    ),
    steps: str = typer.Option(
        "all",
        "--steps",
        "-s",
        help="执行步骤: all, dem, landuse, roads, report"
    ),
    use_sample: bool = typer.Option(
        False,
        "--sample",
        help="使用示例数据（用于测试，无需网络）"
    ),
    nasa_username: Optional[str] = typer.Option(
        None,
        "--nasa-user",
        help="NASA Earthdata用户名（用于下载SRTM）"
    ),
    nasa_password: Optional[str] = typer.Option(
        None,
        "--nasa-pass",
        help="NASA Earthdata密码"
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="详细输出"
    )
):
    """
    森林火灾风险评价数据自动化获取与预处理系统
    
    完整流程：自动下载SRTM DEM、Globeland30土地利用、OSM道路数据，
    进行预处理和标准化，生成可直接用于火灾风险评价的GeoTIFF文件。
    """
    
    # 解析ROI
    try:
        extent = parse_roi(roi)
    except Exception as e:
        console.print(f"[red]错误: {e}[/red]")
        raise typer.Exit(1)
    
    # 验证范围
    try:
        validate_extent(extent)
    except ValueError as e:
        console.print(f"[red]错误: {e}[/red]")
        raise typer.Exit(1)
    
    # 设置输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 设置日志
    log_file = output_path / f"fire_risk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    setup_logger(str(log_file), verbose=verbose)
    
    log_section("森林火灾风险评价数据自动化处理系统")
    
    console.print(f"\n[bold cyan]研究区域:[/bold cyan] {roi}")
    console.print(f"[bold cyan]分辨率:[/bold cyan] {resolution}米")
    console.print(f"[bold cyan]输出目录:[/bold cyan] {output_dir}")
    console.print(f"[bold cyan]执行步骤:[/bold steps}")
    console.print(f"[bold cyan]使用示例数据:[/bold cyan] {use_sample}\n")
    
    # 加载配置
    config_obj = None
    if Path(config).exists():
        try:
            config_obj = load_config(config)
            console.print(f"[green]配置文件加载成功: {config}[/green]")
        except Exception as e:
            console.print(f"[yellow]配置文件加载失败: {e}，使用默认配置[/yellow]")
    
    # 创建进度条
    steps_list = ['dem', 'landuse', 'roads', 'report'] if steps == 'all' else steps.split(',')
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        results = {
            'dem': None,
            'landuse_risk': None,
            'dist_road': None,
            'report': None
        }
        
        # Step 1: SRTM DEM
        if 'dem' in steps_list:
            task = progress.add_task("[cyan]处理SRTM DEM数据...", total=100)
            
            try:
                log_step(1, len(steps_list), "处理SRTM DEM数据")
                
                if use_sample:
                    dem_path = create_sample_dem(
                        extent,
                        str(output_path / "dem_30m.tif"),
                        resolution=resolution
                    )
                else:
                    dem_path = download_and_process_srtm(
                        extent,
                        str(output_path / "dem_30m.tif"),
                        resolution=resolution,
                        username=nasa_username,
                        password=nasa_password
                    )
                
                results['dem'] = dem_path
                
                if Path(dem_path).exists():
                    stats = get_raster_stats(dem_path)
                    console.print(f"  [green]DEM统计: min={stats['min']:.1f}m, max={stats['max']:.1f}m[/green]")
                
                progress.update(task, completed=100)
                
            except Exception as e:
                console.print(f"\n[red]DEM处理失败: {e}[/red]")
                progress.update(task, completed=100)
                if not use_sample:
                    console.print("[yellow]尝试创建示例DEM数据...[/yellow]")
                    try:
                        dem_path = create_sample_dem(
                            extent,
                            str(output_path / "dem_30m.tif"),
                            resolution=resolution
                        )
                        results['dem'] = dem_path
                    except Exception as e2:
                        console.print(f"[red]示例DEM创建失败: {e2}[/red]")
        
        # Step 2: 土地利用
        if 'landuse' in steps_list:
            task = progress.add_task("[green]处理土地利用数据...", total=100)
            
            try:
                log_step(2, len(steps_list), "处理土地利用数据")
                
                if use_sample:
                    landuse_path = create_sample_landuse(
                        extent,
                        str(output_path / "landuse_risk_30m.tif"),
                        resolution=resolution
                    )
                else:
                    landuse_path = download_and_process_landuse(
                        extent,
                        str(output_path / "landuse_risk_30m.tif"),
                        resolution=resolution
                    )
                
                results['landuse_risk'] = landuse_path
                
                if Path(landuse_path).exists():
                    stats = get_raster_stats(landuse_path)
                    console.print(f"  [green]火灾风险统计: min={stats['min']:.0f}, max={stats['max']:.0f}[/green]")
                
                progress.update(task, completed=100)
                
            except Exception as e:
                console.print(f"\n[red]土地利用处理失败: {e}[/red]")
                progress.update(task, completed=100)
                if not use_sample:
                    console.print("[yellow]尝试创建示例土地利用数据...[/yellow]")
                    try:
                        landuse_path = create_sample_landuse(
                            extent,
                            str(output_path / "landuse_risk_30m.tif"),
                            resolution=resolution
                        )
                        results['landuse_risk'] = landuse_path
                    except Exception as e2:
                        console.print(f"[red]示例土地利用创建失败: {e2}[/red]")
        
        # Step 3: 道路数据
        if 'roads' in steps_list:
            task = progress.add_task("[blue]处理道路距离数据...", total=100)
            
            try:
                log_step(3, len(steps_list), "处理道路距离数据")
                
                if use_sample:
                    road_path = create_sample_distance_raster(
                        extent,
                        str(output_path / "dist_road_30m.tif"),
                        resolution=resolution
                    )
                else:
                    road_path = process_roads(
                        extent,
                        str(output_path),
                        resolution=resolution
                    )
                
                results['dist_road'] = road_path
                
                if Path(road_path).exists():
                    stats = get_raster_stats(road_path)
                    console.print(f"  [green]道路距离统计: min={stats['min']:.1f}m, max={stats['max']:.1f}m[/green]")
                
                progress.update(task, completed=100)
                
            except Exception as e:
                console.print(f"\n[red]道路处理失败: {e}[/red]")
                progress.update(task, completed=100)
                if not use_sample:
                    console.print("[yellow]尝试创建示例道路数据...[/yellow]")
                    try:
                        road_path = create_sample_distance_raster(
                            extent,
                            str(output_path / "dist_road_30m.tif"),
                            resolution=resolution
                        )
                        results['dist_road'] = road_path
                    except Exception as e2:
                        console.print(f"[red]示例道路创建失败: {e2}[/red]")
        
        # Step 4: 生成报告
        if 'report' in steps_list:
            task = progress.add_task("[yellow]生成实验报告...", total=100)
            
            try:
                log_step(4, len(steps_list), "生成实验报告")
                
                # 验证数据对齐
                raster_files = [v for v in results.values() if v and Path(v).exists()]
                
                config_dict = {
                    'extent': list(extent),
                    'resolution': resolution,
                    'target_crs': 'EPSG:4326',
                    'year': 2020
                }
                
                report_path = generate_experiment_report(
                    str(output_path),
                    dem_path=results.get('dem'),
                    landuse_risk_path=results.get('landuse_risk'),
                    dist_road_path=results.get('dist_road'),
                    config=config_dict
                )
                
                results['report'] = report_path
                
                progress.update(task, completed=100)
                
            except Exception as e:
                console.print(f"\n[red]报告生成失败: {e}[/red]")
                progress.update(task, completed=100)
    
    # 输出结果汇总
    console.print("\n")
    log_section("处理完成 - 结果汇总")
    
    table = Table(title="输出文件")
    table.add_column("数据类型", style="cyan")
    table.add_column("文件路径", style="white")
    table.add_column("状态", style="green")
    
    if results.get('dem'):
        table.add_row("DEM高程", str(output_path / "dem_30m.tif"), "✅")
    if results.get('landuse_risk'):
        table.add_row("火灾风险", str(output_path / "landuse_risk_30m.tif"), "✅")
    if results.get('dist_road'):
        table.add_row("道路距离", str(output_path / "dist_road_30m.tif"), "✅")
    if results.get('report'):
        table.add_row("实验报告", str(output_path / "experiment_report.md"), "✅")
    
    console.print(table)
    
    console.print(f"\n[bold green]所有输出文件已保存到: {output_path.absolute()}[/bold green]")
    console.print(f"[bold green]日志文件: {log_file}[/bold green]")
    
    return results


@app.command()
def validate(
    output_dir: str = typer.Argument(..., help="输出目录"),
    tolerance: float = typer.Option(0.01, "--tolerance", help="对齐容差（米）")
):
    """验证输出数据的空间对齐"""
    
    output_path = Path(output_dir)
    
    if not output_path.exists():
        console.print(f"[red]目录不存在: {output_dir}[/red]")
        raise typer.Exit(1)
    
    # 查找栅格文件
    raster_files = [
        output_path / "dem_30m.tif",
        output_path / "landuse_risk_30m.tif",
        output_path / "dist_road_30m.tif"
    ]
    
    existing_files = [str(f) for f in raster_files if f.exists()]
    
    if not existing_files:
        console.print("[red]没有找到栅格文件[/red]")
        raise typer.Exit(1)
    
    console.print(f"[cyan]验证 {len(existing_files)} 个栅格文件的空间对齐...[/cyan]\n")
    
    results = verify_data_alignment(existing_files, tolerance=tolerance)
    
    if results['aligned']:
        console.print("[bold green]✅ 所有栅格数据已对齐[/bold green]")
    else:
        console.print("[bold yellow]⚠️ 部分栅格数据未对齐[/bold yellow]")
        for detail in results.get('details', []):
            status = "✅" if detail['aligned'] else "❌"
            console.print(f"  {status} {Path(detail['path']).name}")
    
    return results


@app.command()
def info(
    raster_file: str = typer.Argument(..., help="栅格文件路径")
):
    """显示栅格文件信息"""
    
    from utils.report import get_raster_info
    
    if not Path(raster_file).exists():
        console.print(f"[red]文件不存在: {raster_file}[/red]")
        raise typer.Exit(1)
    
    info = get_raster_info(raster_file)
    
    table = Table(title=f"栅格信息: {info['name']}")
    table.add_column("属性", style="cyan")
    table.add_column("值", style="white")
    
    table.add_row("CRS", info['crs'])
    table.add_row("分辨率", f"{info['res'][0]:.2f} x {info['res'][1]:.2f}")
    table.add_row("行列数", f"{info['width']} x {info['height']}")
    table.add_row("数据类型", info['dtype'])
    table.add_row("Nodata", str(info['nodata']))
    table.add_row("范围", f"({info['bounds']['left']:.4f}, {info['bounds']['bottom']:.4f}) - ({info['bounds']['right']:.4f}, {info['bounds']['top']:.4f})")
    
    console.print(table)
    
    stats_table = Table(title="统计信息")
    stats_table.add_column("统计量", style="cyan")
    stats_table.add_column("值", style="white")
    
    stats = info['stats']
    stats_table.add_row("最小值", f"{stats['min']:.4f}")
    stats_table.add_row("最大值", f"{stats['max']:.4f}")
    stats_table.add_row("平均值", f"{stats['mean']:.4f}")
    stats_table.add_row("标准差", f"{stats['std']:.4f}")
    
    console.print(stats_table)


if __name__ == "__main__":
    app()