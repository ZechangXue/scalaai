"""
分析ndjson文件中不同视频case的IMA、IMV和Ureter标注分布

使用方法:
    python analyze_video_distribution.py
    或
    python analyze_video_distribution.py --input "Export  project - DS-AR-Lap - 11_7_2025.ndjson"
"""

import json
from collections import defaultdict
import argparse


def analyze_ndjson(ndjson_path):
    """
    分析ndjson文件中的标注分布
    
    Args:
        ndjson_path: ndjson文件路径
    """
    
    video_stats = defaultdict(lambda: {
        'total_frames': 0,
        'ima_count': 0,
        'imv_count': 0,
        'ureter_count': 0,
        'ima_only': 0,
        'imv_only': 0,
        'ureter_only': 0,
        'ima_imv': 0,
        'ima_ureter': 0,
        'imv_ureter': 0,
        'all_three': 0,
        'none': 0
    })
    
    total_count = 0
    
    print(f"正在读取文件: {ndjson_path}")
    print()
    
    with open(ndjson_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            
            # 获取文件名
            filename = data['data_row']['external_id']
            
            # 提取视频名称 (例如: Lap-AR-1-1_001640.png -> Lap-AR-1-1)
            video_name = filename.rsplit('_', 1)[0]
            
            video_stats[video_name]['total_frames'] += 1
            total_count += 1
            
            # 检查标注
            has_ima = False
            has_imv = False
            has_ureter = False
            
            projects = data.get('projects', {})
            for project_id, project_data in projects.items():
                labels = project_data.get('labels', [])
                for label in labels:
                    annotations = label.get('annotations', {})
                    objects = annotations.get('objects', [])
                    
                    for obj in objects:
                        name = obj.get('name', '').lower()
                        value = obj.get('value', '').lower()
                        
                        if 'ima' in name or 'ima' in value:
                            has_ima = True
                        if 'imv' in name or 'imv' in value:
                            has_imv = True
                        if 'ureter' in name or 'ureter' in value:
                            has_ureter = True
            
            # 统计各类别
            if has_ima:
                video_stats[video_name]['ima_count'] += 1
            if has_imv:
                video_stats[video_name]['imv_count'] += 1
            if has_ureter:
                video_stats[video_name]['ureter_count'] += 1
            
            # 组合统计
            if has_ima and has_imv and has_ureter:
                video_stats[video_name]['all_three'] += 1
            elif has_ima and has_imv:
                video_stats[video_name]['ima_imv'] += 1
            elif has_ima and has_ureter:
                video_stats[video_name]['ima_ureter'] += 1
            elif has_imv and has_ureter:
                video_stats[video_name]['imv_ureter'] += 1
            elif has_ima:
                video_stats[video_name]['ima_only'] += 1
            elif has_imv:
                video_stats[video_name]['imv_only'] += 1
            elif has_ureter:
                video_stats[video_name]['ureter_only'] += 1
            else:
                video_stats[video_name]['none'] += 1
    
    # 打印结果
    print('=' * 100)
    print('数据分布分析报告 - 按视频/Case统计')
    print('=' * 100)
    print()
    print(f'总帧数: {total_count}')
    print(f'视频数量: {len(video_stats)}')
    print()
    
    # 基本统计表格
    print('=' * 100)
    print(f'{"视频名称":<40} {"总帧数":>8} {"IMA":>8} {"IMV":>8} {"Ureter":>8}')
    print('-' * 100)
    
    # 按视频名称排序
    sorted_videos = sorted(video_stats.items())
    
    total_ima = 0
    total_imv = 0
    total_ureter = 0
    
    for video_name, stats in sorted_videos:
        total_ima += stats['ima_count']
        total_imv += stats['imv_count']
        total_ureter += stats['ureter_count']
        
        print(f'{video_name:<40} {stats["total_frames"]:>8} '
              f'{stats["ima_count"]:>8} {stats["imv_count"]:>8} {stats["ureter_count"]:>8}')
    
    print('-' * 100)
    print(f'{"总计":<40} {total_count:>8} {total_ima:>8} {total_imv:>8} {total_ureter:>8}')
    print('=' * 100)
    print()
    
    # 打印百分比统计
    print('标注百分比统计:')
    print('-' * 100)
    for video_name, stats in sorted_videos:
        ima_pct = stats['ima_count'] / stats['total_frames'] * 100
        imv_pct = stats['imv_count'] / stats['total_frames'] * 100
        ureter_pct = stats['ureter_count'] / stats['total_frames'] * 100
        
        print(f'{video_name}:')
        print(f'  IMA:    {stats["ima_count"]:4d} / {stats["total_frames"]:4d} ({ima_pct:5.1f}%)')
        print(f'  IMV:    {stats["imv_count"]:4d} / {stats["total_frames"]:4d} ({imv_pct:5.1f}%)')
        print(f'  Ureter: {stats["ureter_count"]:4d} / {stats["total_frames"]:4d} ({ureter_pct:5.1f}%)')
        print()
    
    print()
    
    # 打印标注组合统计
    print('=' * 100)
    print('标注组合详细统计:')
    print('=' * 100)
    for video_name, stats in sorted_videos:
        print(f'\n{video_name} (总计: {stats["total_frames"]} 帧):')
        print(f'  - 仅IMA:          {stats["ima_only"]:4d} 帧 ({stats["ima_only"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - 仅IMV:          {stats["imv_only"]:4d} 帧 ({stats["imv_only"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - 仅Ureter:       {stats["ureter_only"]:4d} 帧 ({stats["ureter_only"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - IMA + IMV:      {stats["ima_imv"]:4d} 帧 ({stats["ima_imv"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - IMA + Ureter:   {stats["ima_ureter"]:4d} 帧 ({stats["ima_ureter"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - IMV + Ureter:   {stats["imv_ureter"]:4d} 帧 ({stats["imv_ureter"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - 三者都有:       {stats["all_three"]:4d} 帧 ({stats["all_three"]/stats["total_frames"]*100:5.1f}%)')
        print(f'  - 无标注:         {stats["none"]:4d} 帧 ({stats["none"]/stats["total_frames"]*100:5.1f}%)')
    
    print()
    print('=' * 100)
    print('分析完成!')
    print('=' * 100)
    
    return video_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='分析ndjson文件中的视频标注分布')
    parser.add_argument(
        '--input',
        type=str,
        default='Export  project - DS-AR-Lap - 11_7_2025.ndjson',
        help='ndjson文件路径 (默认: Export  project - DS-AR-Lap - 11_7_2025.ndjson)'
    )
    
    args = parser.parse_args()
    
    try:
        analyze_ndjson(args.input)
    except FileNotFoundError:
        print(f"错误: 找不到文件 '{args.input}'")
        print("请确保文件存在于当前目录")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


