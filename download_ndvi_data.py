#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
首尔国立大学生态传感 AI 实验室 NDVI 数据集下载脚本
数据源：https://www.environment.snu.ac.kr/data/longterm-vi
时间范围：1982-2024 年月度 NDVI 数据（0.05°分辨率 NetCDF 格式）
研究区域：吉林省、北朝鲜、俄罗斯滨海边疆区
"""

import os
import sys
import time
import requests
from pathlib import Path
from urllib.parse import urljoin, urlparse
import re

# 配置
BASE_URL = "https://www.environment.snu.ac.kr"
DATA_URL = "https://www.environment.snu.ac.kr/data/longterm-vi"
DOWNLOAD_DIR = Path("data/longterm-vi")
CHUNK_SIZE = 8192
TIMEOUT = 30

# 创建下载目录
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

def get_session():
    """创建带重试的会话"""
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        'Connection': 'keep-alive',
    })
    return session

def parse_download_links(html_content):
    """从 HTML 中解析下载链接"""
    links = []
    
    # 匹配常见的文件扩展名
    patterns = [
        r'href=["\']([^"\']*\.nc[^"\']*)["\']',
        r'href=["\']([^"\']*\.NC[^"\']*)["\']',
        r'href=["\']([^"\']*netcdf[^"\']*)["\']',
        r'href=["\']([^"\']*NetCDF[^"\']*)["\']',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, html_content, re.IGNORECASE)
        for match in matches:
            if match not in links:
                links.append(match)
    
    # 也查找可能的直接下载链接
    direct_patterns = [
        r'data-url=["\']([^"\']*)["\']',
        r'download=["\']([^"\']*)["\']',
    ]
    
    for pattern in direct_patterns:
        matches = re.findall(pattern, html_content, re.IGNORECASE)
        for match in matches:
            if match not in links and (match.endswith('.nc') or 'ndvi' in match.lower()):
                links.append(match)
    
    return links

def download_file(session, url, save_path):
    """下载单个文件，支持断点续传"""
    if save_path.exists():
        existing_size = save_path.stat().st_size
        if existing_size > 0:
            print(f"  ⏸️  发现未完成的文件，已下载 {existing_size / 1024 / 1024:.2f} MB")
            headers = {'Range': f'bytes={existing_size}-'}
            mode = 'ab'
    else:
        existing_size = 0
        headers = {}
        mode = 'wb'
    
    try:
        response = session.get(url, headers=headers, stream=True, timeout=TIMEOUT)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0)) + existing_size
        
        with open(save_path, mode) as f:
            downloaded = existing_size
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    # 每 10MB 显示一次进度
                    if downloaded % (10 * 1024 * 1024) < CHUNK_SIZE:
                        progress = (downloaded / total_size * 100) if total_size > 0 else 0
                        print(f"  📥 进度：{downloaded / 1024 / 1024:.2f}/{total_size / 1024 / 1024:.2f} MB ({progress:.1f}%)", end='\r')
        
        print(f"\n  ✅ 下载完成：{save_path.name} ({total_size / 1024 / 1024:.2f} MB)")
        return True
        
    except Exception as e:
        print(f"\n  ❌ 下载失败：{e}")
        return False

def check_direct_nc_files(session):
    """检查是否有直接的 NC 文件下载链接"""
    # 常见的 NDVI 数据文件名模式
    possible_filenames = [
        "NDVI_1982_2024_monthly_0.05deg.nc",
        "longterm_vi_1982_2024.nc",
        "AVHRR_NDVI_1982_2024.nc",
        "VI_NDVI_monthly_global.nc",
        "NDVI_0.05deg_1982-2024.nc",
    ]
    
    found_files = []
    
    for filename in possible_filenames:
        test_url = f"{DATA_URL}/{filename}"
        try:
            response = session.head(test_url, timeout=10)
            if response.status_code == 200:
                size = int(response.headers.get('content-length', 0))
                print(f"✅ 找到直接下载链接：{filename} ({size / 1024 / 1024:.2f} MB)")
                found_files.append((filename, test_url, size))
        except:
            pass
    
    return found_files

def main():
    print("=" * 60)
    print("🌍 首尔国立大学 NDVI 数据集下载工具")
    print("📊 数据源：https://www.environment.snu.ac.kr/data/longterm-vi")
    print("📁 保存目录：", DOWNLOAD_DIR.absolute())
    print("=" * 60)
    
    session = get_session()
    
    # 1. 首先尝试直接访问数据页面
    print("\n🔍 步骤 1: 访问数据页面...")
    try:
        response = session.get(DATA_URL, timeout=TIMEOUT)
        response.raise_for_status()
        print(f"✅ 页面访问成功 (状态码：{response.status_code})")
        
        # 保存页面 HTML 以便分析
        html_path = DOWNLOAD_DIR / "page_source.html"
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print(f"📄 页面源码已保存到：{html_path}")
        
    except Exception as e:
        print(f"❌ 页面访问失败：{e}")
        print("\n💡 提示：该网站可能需要特殊网络环境或登录验证")
        print("建议手动访问网站下载数据，然后放到 data/longterm-vi/ 目录")
        return
    
    # 2. 解析下载链接
    print("\n🔍 步骤 2: 解析下载链接...")
    links = parse_download_links(response.text)
    
    if links:
        print(f"📎 找到 {len(links)} 个潜在下载链接:")
        for i, link in enumerate(links[:10], 1):  # 只显示前 10 个
            full_url = urljoin(DATA_URL, link)
            print(f"  {i}. {full_url}")
        
        if len(links) > 10:
            print(f"  ... 还有 {len(links) - 10} 个链接")
    else:
        print("⚠️ 未在页面中找到明显的下载链接")
    
    # 3. 尝试直接下载 NC 文件
    print("\n🔍 步骤 3: 尝试直接下载 NC 文件...")
    direct_files = check_direct_nc_files(session)
    
    if direct_files:
        print(f"\n📥 开始下载 {len(direct_files)} 个文件...")
        for filename, url, size in direct_files:
            save_path = DOWNLOAD_DIR / filename
            print(f"\n下载：{filename}")
            download_file(session, url, save_path)
    else:
        print("\n⚠️ 未找到直接的 NC 文件下载链接")
        print("\n💡 建议操作:")
        print("1. 手动访问 https://www.environment.snu.ac.kr/data/longterm-vi")
        print("2. 查找并下载 NDVI 数据集（可能是 NetCDF 格式）")
        print("3. 将下载的文件放到:", DOWNLOAD_DIR.absolute())
        print("\n📋 支持的文件格式:")
        print("   - .nc (NetCDF)")
        print("   - .NC (NetCDF)")
        print("   - 包含 'NDVI' 或 'vi' 关键字的数据文件")
    
    # 4. 提供替代数据源信息
    print("\n" + "=" * 60)
    print("🔄 如果无法下载，可考虑以下替代数据源:")
    print("=" * 60)
    print("""
1. NASA Earthdata (SRTM DEM 数据)
   https://earthdata.nasa.gov/
   
2. USGS EarthExplorer
   https://earthexplorer.usgs.gov/
   
3. Globeland30 (土地利用数据)
   http://www.globallandcover.com/
   
4. OpenStreetMap (道路数据)
   https://www.openstreetmap.org/
   
5. NOAA AVHRR NDVI 数据
   https://www.ncdc.noaa.gov/cdr/vegetation-index-ndvi-avhrr
""")
    
    print("\n✅ 下载脚本执行完成")
    print(f"📂 请检查目录：{DOWNLOAD_DIR.absolute()}")

if __name__ == "__main__":
    main()