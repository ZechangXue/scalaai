"""
比较两个ndjson文件，找出具体哪些图像的标注被修改了
"""
import json
from collections import defaultdict

def compare_ndjson_files(old_file, new_file):
    """比较两个ndjson文件的差异"""
    
    print("=" * 80)
    print("比较ndjson文件差异")
    print("=" * 80)
    
    # 读取旧文件
    print(f"\n读取旧文件: {old_file}")
    old_data = {}
    with open(old_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            external_id = item['data_row']['external_id']
            old_data[external_id] = item
    
    # 读取新文件
    print(f"读取新文件: {new_file}")
    new_data = {}
    with open(new_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            external_id = item['data_row']['external_id']
            new_data[external_id] = item
    
    print(f"\n旧版本: {len(old_data)} 张图片")
    print(f"新版本: {len(new_data)} 张图片")
    
    # 找出新增和删除的图片
    old_ids = set(old_data.keys())
    new_ids = set(new_data.keys())
    
    added = new_ids - old_ids
    removed = old_ids - new_ids
    common = old_ids & new_ids
    
    print(f"\n新增图片: {len(added)}")
    if added:
        for img_id in sorted(added):
            print(f"  + {img_id}")
    
    print(f"\n删除图片: {len(removed)}")
    if removed:
        for img_id in sorted(removed):
            print(f"  - {img_id}")
    
    # 比较标注是否有变化
    print(f"\n共同图片: {len(common)}")
    print("\n检查标注变化...")
    
    modified = []
    for img_id in sorted(common):
        old_item = old_data[img_id]
        new_item = new_data[img_id]
        
        # 获取标注数据
        old_annotations = None
        new_annotations = None
        
        try:
            old_labels = old_item['projects']['cmg2bj7o20d7z071edroe5t48']['labels']
            if old_labels:
                old_annotations = old_labels[0].get('annotations', {})
        except (KeyError, IndexError):
            pass
        
        try:
            new_labels = new_item['projects']['cmg2bj7o20d7z071edroe5t48']['labels']
            if new_labels:
                new_annotations = new_labels[0].get('annotations', {})
        except (KeyError, IndexError):
            pass
        
        # 比较标注
        old_json = json.dumps(old_annotations, sort_keys=True)
        new_json = json.dumps(new_annotations, sort_keys=True)
        
        if old_json != new_json:
            modified.append(img_id)
            
            # 统计标注的对象数量
            old_obj_count = len(old_annotations.get('objects', [])) if old_annotations else 0
            new_obj_count = len(new_annotations.get('objects', [])) if new_annotations else 0
            
            # 获取标注的类别名称
            old_classes = set()
            new_classes = set()
            
            if old_annotations and 'objects' in old_annotations:
                for obj in old_annotations['objects']:
                    old_classes.add(obj.get('name', 'Unknown'))
            
            if new_annotations and 'objects' in new_annotations:
                for obj in new_annotations['objects']:
                    new_classes.add(obj.get('name', 'Unknown'))
            
            print(f"\n  修改: {img_id}")
            print(f"    旧标注: {old_obj_count} 个对象 [{', '.join(sorted(old_classes))}]")
            print(f"    新标注: {new_obj_count} 个对象 [{', '.join(sorted(new_classes))}]")
    
    print("\n" + "=" * 80)
    print("总结")
    print("=" * 80)
    print(f"总图片数: {len(new_data)}")
    print(f"新增图片: {len(added)}")
    print(f"删除图片: {len(removed)}")
    print(f"修改标注: {len(modified)}")
    print("=" * 80)
    
    if modified:
        print(f"\n修改的图片列表 (共 {len(modified)} 张):")
        for img_id in modified:
            print(f"  - {img_id}")
    
    return {
        'added': list(added),
        'removed': list(removed),
        'modified': modified
    }


if __name__ == "__main__":
    old_file = "Export  project - DS-AR-Lap - 11_7_2025.ndjson"
    new_file = "Export  project - DS-AR-Lap - 11_13_2025.ndjson"
    
    result = compare_ndjson_files(old_file, new_file)
    
    print("\n" + "=" * 80)
    if result['added'] or result['removed'] or result['modified']:
        print("结论: 数据集有变化，建议重新生成数据并重新训练模型")
    else:
        print("结论: 数据集完全相同，无需更新")
    print("=" * 80)

