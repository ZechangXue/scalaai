"""
修复视频文件以支持更好的随机帧访问
通过重新编码并设置合适的关键帧间隔，使OpenCV的cap.set()更可靠
"""
import subprocess
import os
from pathlib import Path

def check_ffmpeg():
    """检查ffmpeg是否可用"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, 
                              text=True,
                              timeout=5)
        return result.returncode == 0
    except:
        return False

def get_video_info(video_path):
    """获取视频信息"""
    cmd = [
        'ffprobe',
        '-v', 'quiet',
        '-print_format', 'json',
        '-show_streams',
        video_path
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            import json
            info = json.loads(result.stdout)
            for stream in info.get('streams', []):
                if stream.get('codec_type') == 'video':
                    return {
                        'codec': stream.get('codec_name'),
                        'width': stream.get('width'),
                        'height': stream.get('height'),
                        'fps': eval(stream.get('r_frame_rate', '30/1'))
                    }
    except:
        pass
    return None

def fix_video_for_seeking(input_path, output_path=None, keyframe_interval=1, target_fps=30):
    """
    重新编码视频以支持可靠的随机帧访问
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径（如果为None，则添加_fixed后缀）
        keyframe_interval: 关键帧间隔（1表示每帧都是关键帧，最可靠但文件更大）
        target_fps: 目标帧率（默认30fps）
    """
    input_path = Path(input_path)
    
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_fixed{input_path.suffix}"
    else:
        output_path = Path(output_path)
    
    # 如果输出文件已存在，跳过
    if output_path.exists():
        print(f"⏭️  跳过（已存在）: {output_path.name}")
        return str(output_path)
    
    print(f"\n🔧 处理: {input_path.name}")
    
    # 获取视频信息
    info = get_video_info(str(input_path))
    if info:
        print(f"   原始: {info['codec']} {info['width']}x{info['height']} @ {info['fps']:.2f}fps")
    
    # ffmpeg命令：重新编码为H.264，设置关键帧间隔和帧率
    # -g 设置GOP大小（关键帧间隔）
    # -keyint_min 设置最小关键帧间隔
    # -sc_threshold 0 禁用场景切换检测（确保固定关键帧间隔）
    # -r 设置输出帧率
    # -vsync cfr 使用恒定帧率模式
    cmd = [
        'ffmpeg',
        '-i', str(input_path),
        '-c:v', 'libx264',          # H.264编码
        '-preset', 'medium',         # 编码速度/质量平衡
        '-crf', '23',                # 质量（18-28，越小质量越好）
        '-r', str(target_fps),       # 输出帧率
        '-vsync', 'cfr',             # 恒定帧率模式
        '-g', str(keyframe_interval), # GOP大小（关键帧间隔）
        '-keyint_min', str(keyframe_interval),  # 最小关键帧间隔
        '-sc_threshold', '0',        # 禁用场景切换检测
        '-pix_fmt', 'yuv420p',       # 像素格式（兼容性最好）
        '-c:a', 'copy',              # 音频直接复制
        '-y',                        # 覆盖输出文件
        str(output_path)
    ]
    
    print(f"   修复中（关键帧间隔={keyframe_interval}, 帧率={target_fps}fps）...")
    
    try:
        # 运行ffmpeg，隐藏详细输出
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5分钟超时
        )
        
        if result.returncode == 0:
            # 检查输出文件大小
            input_size = input_path.stat().st_size / (1024 * 1024)  # MB
            output_size = output_path.stat().st_size / (1024 * 1024)  # MB
            print(f"   ✅ 完成: {output_path.name}")
            print(f"   大小: {input_size:.1f}MB -> {output_size:.1f}MB")
            return str(output_path)
        else:
            print(f"   ❌ 失败: {result.stderr[:200]}")
            return None
            
    except subprocess.TimeoutExpired:
        print(f"   ❌ 超时")
        return None
    except Exception as e:
        print(f"   ❌ 错误: {e}")
        return None

def main():
    """主函数：批量处理视频"""
    print("="*80)
    print("视频修复工具 - 优化OpenCV随机帧访问")
    print("="*80)
    
    # 检查ffmpeg
    if not check_ffmpeg():
        print("\n❌ 错误: 未找到ffmpeg")
        print("请安装ffmpeg: https://ffmpeg.org/download.html")
        return
    
    print("\n✅ ffmpeg已安装\n")
    
    # 当前目录
    current_dir = Path(__file__).parent
    
    # 要处理的视频文件（前几个segment视频）
    video_files = [
        "Lap-Ar-3_IMA_segment1_09-50_to_10-05.mp4",
        "Lap-Ar-3_IMA_segment2_10-20_to_10-35.mp4",
        "Lap-Ar-3_IMA_segment3_10-35_to_10-50.mp4",
        "Lap-Ar-3_IMV_segment1_18-30_to_18-45.mp4",
        "Lap-Ar-3_IMV_segment2_18-45_to_19-00.mp4",
        "Lap-Ar-3_IMV_segment3_19-00_to_19-15.mp4",
        "Lap-AR5_segment_37-30_to_37-50.mp4",
    ]
    
    # 关键帧间隔设置
    # 1 = 每帧都是关键帧（最可靠，但文件较大）
    # 5 = 每5帧一个关键帧（平衡）
    # 10 = 每10帧一个关键帧（文件较小，但跳转可能不够精确）
    keyframe_interval = 5  # 推荐值
    
    print(f"关键帧间隔: {keyframe_interval} (每{keyframe_interval}帧一个关键帧)")
    print(f"处理文件数: {len(video_files)}")
    print("-"*80)
    
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    for video_file in video_files:
        video_path = current_dir / video_file
        
        if not video_path.exists():
            print(f"⚠️  未找到: {video_file}")
            continue
        
        result = fix_video_for_seeking(
            video_path,
            keyframe_interval=keyframe_interval,
            target_fps=30
        )
        
        if result:
            if Path(result).stat().st_size > 0:
                success_count += 1
            else:
                fail_count += 1
        elif (current_dir / f"{video_path.stem}_fixed{video_path.suffix}").exists():
            skip_count += 1
        else:
            fail_count += 1
    
    print("\n" + "="*80)
    print("处理完成")
    print("="*80)
    print(f"成功: {success_count}")
    print(f"跳过: {skip_count}")
    print(f"失败: {fail_count}")
    
    print("\n📝 使用说明:")
    print("1. 修复后的视频文件名带有 '_fixed' 后缀")
    print("2. 可以删除原视频，将修复后的视频重命名为原名称")
    print("3. 或者修改webapp代码，优先使用_fixed版本")
    print(f"4. 修复后的视频每{keyframe_interval}帧有一个关键帧，支持更可靠的随机访问")

if __name__ == "__main__":
    main()

