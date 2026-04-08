#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
长期植被指数(NetCDF)数据分析示例
基于首尔大学环境学院提供的数据格式说明
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os

def create_sample_longterm_vi_data():
    """创建示例长期植被指数数据"""
    print("创建示例长期植被指数数据...")
    
    # 模拟数据参数
    lat_size = 3600  # 纬度方向 0.05度分辨率
    lon_size = 7200  # 经度方向 0.05度分辨率
    time_steps = 516  # 1982-2024年，月度数据 (43年 * 12个月)
    
    print(f"数据维度: 时间={time_steps}, 纬度={lat_size}, 经度={lon_size}")
    print(f"总数据点: {time_steps * lat_size * lon_size:,}")
    
    # 创建示例数据
    print("生成示例植被指数数据...")
    
    # 时间维度 (月度数据，1982年1月开始)
    start_date = datetime(1982, 1, 1)
    dates = [start_date + timedelta(days=30*i) for i in range(time_steps)]
    
    # 空间维度 (全球范围，-90到90纬度，-180到180经度)
    lats = np.linspace(-90, 90, lat_size)
    lons = np.linspace(-180, 180, lon_size)
    
    # 创建示例VI数据 (模拟NDVI-like数据，范围-1到1，缩放因子0.01)
    print("生成空间模式...")
    
    # 基础植被指数模式 (纬度效应)
    lat_pattern = np.cos(np.radians(lats)).reshape(-1, 1)
    lat_pattern = np.repeat(lat_pattern, lon_size, axis=1)
    
    # 时间趋势 (全球绿化趋势)
    time_trend = np.linspace(0, 0.1, time_steps).reshape(-1, 1, 1)
    
    # 随机噪声
    np.random.seed(42)  # 确保可重复性
    
    print("组合数据组件...")
    vi_data = np.zeros((time_steps, lat_size, lon_size))
    
    for t in range(time_steps):
        if t % 50 == 0:
            print(f"  处理时间步 {t+1}/{time_steps}")
        
        # 基础模式 + 时间趋势 + 噪声
        base_pattern = lat_pattern * (0.3 + 0.2 * np.sin(2*np.pi*t/12))  # 季节性变化
        trend_component = time_trend[t] * lat_pattern
        noise = np.random.normal(0, 0.05, (lat_size, lon_size))
        
        vi_data[t] = base_pattern + trend_component + noise
        
        # 应用缩放因子和限制范围
        vi_data[t] = np.clip(vi_data[t], -1, 1)
    
    # 应用填充值 (模拟海洋和无效区域)
    print("应用填充值和陆地掩膜...")
    
    # 创建简单的陆地掩膜 (纬度在-60到60度之间，避开极地)
    land_mask = (lats >= -60) & (lats <= 60)
    land_mask = land_mask.reshape(-1, 1)
    land_mask = np.repeat(land_mask, lon_size, axis=1)
    
    # 应用掩膜
    vi_data[:, ~land_mask] = -9999  # 填充值
    
    # 应用缩放因子 (实际存储为整数，乘以100)
    vi_data_int = np.where(vi_data == -9999, -9999, (vi_data * 100).astype(np.int16))
    
    print("数据创建完成!")
    print(f"数据范围: {np.min(vi_data[vi_data != -9999]):.3f} to {np.max(vi_data[vi_data != -9999]):.3f}")
    print(f"有效数据点: {np.sum(vi_data != -9999):,}")
    
    return vi_data_int, dates, lats, lons

def analyze_temporal_trends(vi_data, dates):
    """分析时间趋势"""
    print("分析时间趋势...")
    
    # 计算全球平均值 (忽略填充值)
    valid_data = vi_data[vi_data != -9999]
    if len(valid_data) > 0:
        global_mean = np.mean(valid_data)
        print(f"全球平均VI: {global_mean:.3f}")
    
    # 计算月度平均值
    monthly_means = []
    years = []
    
    for i, date in enumerate(dates):
        if i % 12 == 0:  # 每年
            year_data = vi_data[i:i+12]
            year_mean = np.mean(year_data[year_data != -9999])
            monthly_means.append(year_mean)
            years.append(date.year)
    
    return monthly_means, years

def visualize_results(vi_data, dates, lats, lons, monthly_means, years):
    """可视化结果"""
    print("创建可视化...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 全球平均VI时间序列
    ax1.plot(years, monthly_means, 'b-', linewidth=2)
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Global Mean VI')
    ax1.set_title('Global Mean Vegetation Index Trend (1982-2024)')
    ax1.grid(True, alpha=0.3)
    
    # 添加趋势线
    z = np.polyfit(years, monthly_means, 1)
    p = np.poly1d(z)
    ax1.plot(years, p(years), "r--", alpha=0.8, label=f'Trend: {z[0]:.4f}/year')
    ax1.legend()
    
    # 2. 空间分布 (选择2020年7月作为示例)
    july_2020_idx = None
    for i, date in enumerate(dates):
        if date.year == 2020 and date.month == 7:
            july_2020_idx = i
            break
    
    if july_2020_idx is not None:
        july_data = vi_data[july_2020_idx].astype(float)
        july_data[july_data == -9999] = np.nan
        
        im = ax2.imshow(july_data, extent=[lons[0], lons[-1], lats[0], lats[-1]], 
                       aspect='auto', cmap='RdYlGn', vmin=-0.5, vmax=0.8)
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        ax2.set_title('Global VI Distribution (July 2020)')
        plt.colorbar(im, ax=ax2, label='VI value')
    
    # 3. 纬度分布
    lat_means = []
    for i, lat in enumerate(lats):
        lat_data = vi_data[:, i, :]
        lat_mean = np.mean(lat_data[lat_data != -9999])
        lat_means.append(lat_mean)
    
    ax3.plot(lats, lat_means, 'g-', linewidth=2)
    ax3.set_xlabel('Latitude')
    ax3.set_ylabel('Mean VI')
    ax3.set_title('Vegetation Index vs Latitude')
    ax3.grid(True, alpha=0.3)
    
    # 4. 季节性变化
    seasonal_means = np.zeros(12)
    for month in range(12):
        month_data = []
        for i in range(month, len(dates), 12):
            if i < len(vi_data):
                month_data.extend(vi_data[i][vi_data[i] != -9999])
        if len(month_data) > 0:
            seasonal_means[month] = np.mean(month_data)
    
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    ax4.plot(months, seasonal_means, 'orange', linewidth=2, marker='o')
    ax4.set_xlabel('Month')
    ax4.set_ylabel('Mean VI')
    ax4.set_title('Seasonal Variation of Global VI')
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('longterm_vi_analysis.png', dpi=300, bbox_inches='tight')
    print("可视化结果已保存为: longterm_vi_analysis.png")
    
    return fig

def main():
    """主函数"""
    print("=" * 60)
    print("长期植被指数(Long-term VI)数据分析")
    print("基于首尔大学环境学院数据格式")
    print("=" * 60)
    
    # 创建示例数据
    vi_data, dates, lats, lons = create_sample_longterm_vi_data()
    
    # 分析时间趋势
    monthly_means, years = analyze_temporal_trends(vi_data, dates)
    
    # 可视化结果
    fig = visualize_results(vi_data, dates, lats, lons, monthly_means, years)
    
    print("\n分析完成!")
    print("主要发现:")
    print(f"- 数据覆盖 {len(dates)} 个月 ({dates[0].year}-{dates[-1].year})")
    print(f"- 空间分辨率: {lats[1]-lats[0]:.3f}° x {lons[1]-lons[0]:.3f}°")
    print(f"- 全球平均VI趋势: {monthly_means[-1] - monthly_means[0]:.4f} (43年变化)")
    print("- 可视化结果: longterm_vi_analysis.png")
    
    return fig

if __name__ == "__main__":
    main()
