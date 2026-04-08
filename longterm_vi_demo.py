#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
长期植被指数(Long-term VI)数据分析和可视化演示
基于首尔大学环境学院数据格式: https://www.environment.snu.ac.kr/data/longterm-vi
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']  # 设置中文字体

def create_demo_longterm_vi_data():
    """创建演示用的长期植被指数数据 (小规模版本)"""
    print("创建演示长期植被指数数据...")
    
    # 减小数据规模用于演示
    lat_size = 180    # 减小到1度分辨率
    lon_size = 360    # 减小到1度分辨率  
    time_steps = 120  # 10年数据 (1982-1991)
    
    print(f"演示数据维度: 时间={time_steps}, 纬度={lat_size}, 经度={lon_size}")
    
    # 创建时间和空间坐标
    start_date = datetime(1982, 1, 1)
    dates = [start_date + timedelta(days=30*i) for i in range(time_steps)]
    lats = np.linspace(-90, 90, lat_size)
    lons = np.linspace(-180, 180, lon_size)
    
    # 创建植被指数数据
    print("生成植被指数数据...")
    vi_data = np.zeros((time_steps, lat_size, lon_size))
    
    # 纬度模式 (赤道附近植被更茂盛)
    lat_effect = np.cos(np.radians(lats)).reshape(-1, 1)
    lat_effect = np.repeat(lat_effect, lon_size, axis=1)
    
    # 时间趋势 (全球绿化趋势)
    time_trend = np.linspace(0, 0.05, time_steps).reshape(-1, 1, 1)
    
    # 季节性变化
    seasonal_cycle = np.sin(2*np.pi*np.arange(time_steps)/12).reshape(-1, 1, 1)
    
    # 生成数据
    for t in range(time_steps):
        # 基础植被模式 + 时间趋势 + 季节性 + 随机噪声
        base_vi = lat_effect * 0.4  # 基础植被指数
        trend_component = time_trend[t] * lat_effect  # 长期趋势
        seasonal_component = seasonal_cycle[t] * lat_effect * 0.1  # 季节性变化
        noise = np.random.normal(0, 0.02, (lat_size, lon_size))  # 随机噪声
        
        vi_data[t] = base_vi + trend_component + seasonal_component + noise
        
        # 限制范围并应用陆地掩膜
        vi_data[t] = np.clip(vi_data[t], -0.5, 0.8)
        
        # 模拟海洋区域 (简单处理：纬度在-60到60之间为陆地)
        ocean_mask = (lats < -60) | (lats > 60)
        ocean_mask = ocean_mask.reshape(-1, 1)
        ocean_mask = np.repeat(ocean_mask, lon_size, axis=1)
        vi_data[t][ocean_mask] = -9999  # 海洋区域设为填充值
    
    # 转换为整数格式 (乘以100存储)
    vi_data_int = np.where(vi_data == -9999, -9999, (vi_data * 100).astype(np.int16))
    
    print("数据创建完成!")
    print(f"数据范围: {np.min(vi_data[vi_data != -9999]):.3f} to {np.max(vi_data[vi_data != -9999]):.3f}")
    print(f"有效数据比例: {np.sum(vi_data != -9999)/vi_data.size*100:.1f}%")
    
    return vi_data_int, dates, lats, lons

def analyze_vegetation_trends(vi_data, dates, lats, lons):
    """分析植被指数趋势"""
    print("分析植被指数趋势...")
    
    # 计算全球年平均值
    annual_means = []
    years = []
    
    for year in range(1982, 1992):  # 1982-1991
        year_mask = [d.year == year for d in dates]
        year_data = vi_data[year_mask]
        
        if len(year_data) > 0:
            # 计算年平均 (忽略填充值)
            year_data_flat = year_data.reshape()
            valid_data = year_data_flat[year_data_flat != -9999]
            
            if len(valid_data) > 0:
                annual_mean = np.mean(valid_data) / 100  # 转换回实际值
                annual_means.append(annual_mean)
                years.append(year)
    
    return annual_means, years

def create_visualization(vi_data, dates, lats, lons, annual_means, years):
    """创建可视化图表"""
    print("创建可视化图表...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 全球年平均植被指数趋势
    ax1.plot(years, annual_means, 'b-', linewidth=2, marker='o')
    ax1.set_xlabel('年份')
    ax1.set_ylabel('全球平均植被指数')
    ax1.set_title('全球植被指数年际变化趋势 (1982-1991)')
    ax1.grid(True, alpha=0.3)
    
    # 添加趋势线
    if len(years) > 1:
        z = np.polyfit(years, annual_means, 1)
        p = np.poly1d(z)
        ax1.plot(years, p(years), "r--", alpha=0.8, 
                label=f'趋势: {z[0]:.4f}/年')
        ax1.legend()
    
    # 2. 空间分布 (选择1985年7月)
    july_1985_idx = None
    for i, date in enumerate(dates):
        if date.year == 1985 and date.month == 7:
            july_1985_idx = i
            break
    
    if july_1985_idx is not None:
        july_data = vi_data[july_1985_idx].astype(float)
        july_data[july_data == -9999] = np.nan
        
        im = ax2.imshow(july_data, extent=[lons[0], lons[-1], lats[0], lats[-1]], 
                       aspect='auto', cmap='RdYlGn', vmin=-50, vmax=80)
        ax2.set_xlabel('经度')
        ax2.set_ylabel('纬度')
        ax2.set_title('全球植被指数分布 (1985年7月)')
        plt.colorbar(im, ax=ax2, label='VI值 (×0.01)')
    
    # 3. 纬度分布
    lat_means = []
    for i, lat in enumerate(lats):
        lat_data = vi_data[:, i, :]
        lat_flat = lat_data.flatten()
        valid_data = lat_flat[lat_flat != -9999]
        
        if len(valid_data) > 0:
            lat_mean = np.mean(valid_data) / 100  # 转换回实际值
            lat_means.append(lat_mean)
        else:
            lat_means.append(np.nan)
    
    ax3.plot(lats, lat_means, 'g-', linewidth=2)
    ax3.set_xlabel('纬度')
    ax3.set_ylabel('平均植被指数')
    ax3.set_title('植被指数纬度分布')
    ax3.grid(True, alpha=0.3)
    
    # 4. 季节性变化
    monthly_means = np.zeros(12)
    month_counts = np.zeros(12)
    
    for i, date in enumerate(dates):
        month = date.month - 1  # 0-11
        month_data = vi_data[i].flatten()
        valid_data = month_data[month_data != -9999]
        
        if len(valid_data) > 0:
            monthly_means[month] += np.mean(valid_data)
            month_counts[month] += 1
    
    # 计算平均值
    for month in range(12):
        if month_counts[month] > 0:
            monthly_means[month] = (monthly_means[month] / month_counts[month]) / 100
    
    months = ['1月', '2月', '3月', '4月', '5月', '6月', 
              '7月', '8月', '9月', '10月', '11月', '12月']
    ax4.plot(months, monthly_means, 'orange', linewidth=2, marker='o')
    ax4.set_xlabel('月份')
    ax4.set_ylabel('平均植被指数')
    ax4.set_title('植被指数季节性变化')
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('longterm_vi_demo.png', dpi=300, bbox_inches='tight')
    print("可视化结果已保存为: longterm_vi_demo.png")
    
    return fig

def main():
    """主函数"""
    print("=" * 60)
    print("长期植被指数(Long-term VI)数据分析演示")
    print("数据来源: 首尔大学环境学院")
    print("=" * 60)
    
    # 创建演示数据
    vi_data, dates, lats, lons = create_demo_longterm_vi_data()
    
    # 分析趋势
    annual_means, years = analyze_vegetation_trends(vi_data, dates, lats, lons)
    
    # 创建可视化
    fig = create_visualization(vi_data, dates, lats, lons, annual_means, years)
    
    print("\n分析结果摘要:")
    print(f"- 数据时间范围: {dates[0].year}-{dates[-1].year}年")
    print