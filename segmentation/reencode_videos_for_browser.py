"""
重新编码视频文件为浏览器兼容的 H.264 格式
解决 mp4v 编码在浏览器中无法播放的问题
"""
import subprocess
from pathlib import Path

def reencode_video(input_path, output_path=None):
    """
    使用 ffmpeg 重新编码视频为 H.264 格式
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径（如果为 None，则覆盖原文件）
    """
    input_path = Path(input_path)
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        return False
    
    if output_path is None:
        # 覆盖原文件：先创建临时文件，然后替换
        output_path = input_path.with_suffix('.tmp.mp4')
        replace_original = True
    else:
        output_path = Path(output_path)
        replace_original = False
    
    print(f"\n🔧 重新编码: {input_path.name}")
    print(f"   输入: {input_path}")
    print(f"   输出: {output_path}")
    
    cmd = [
        'ffmpeg', '-y', '-i', str(input_path),
        '-c:v', 'libx264',           # H.264 编码
        '-preset', 'medium',         # 编码速度/质量平衡
        '-crf', '23',                # 质量（18-28，越小质量越好）
        '-pix_fmt', 'yuv420p',       # 像素格式（浏览器兼容性最好）
        '-movflags', '+faststart',   # 优化网络播放
        '-c:a', 'copy',              # 音频直接复制（如果有）
        str(output_path)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0 and output_path.exists():
            if replace_original:
                # 备份原文件
                backup_path = input_path.with_suffix('.mp4v_backup.mp4')
                input_path.rename(backup_path)
                output_path.rename(input_path)
                print(f"   ✓ 成功！原文件已备份为: {backup_path.name}")
            else:
                print(f"   ✓ 成功！")
            return True
        else:
            print(f"   ❌ 失败: {result.stderr}")
            if output_path.exists():
                output_path.unlink()
            return False
            
    except FileNotFoundError:
        print(f"   ❌ 错误: ffmpeg 未找到！请确保 ffmpeg 已安装并在系统 PATH 中")
        return False
    except Exception as e:
        print(f"   ❌ 错误: {e}")
        if output_path.exists():
            output_path.unlink()
        return False


def main():
    """主函数：重新编码 demo_outputs 目录下的所有视频"""
    demo_outputs_dir = Path(__file__).parent / 'demo_outputs'
    
    if not demo_outputs_dir.exists():
        print(f"❌ 目录不存在: {demo_outputs_dir}")
        return
    
    # 查找所有 .mp4 文件
    video_files = list(demo_outputs_dir.glob('*.mp4'))
    
    if not video_files:
        print(f"ℹ️  未找到视频文件: {demo_outputs_dir}")
        return
    
    print(f"📁 找到 {len(video_files)} 个视频文件")
    print("=" * 60)
    
    success_count = 0
    for video_file in video_files:
        if reencode_video(video_file):
            success_count += 1
    
    print("=" * 60)
    print(f"✅ 完成！成功重新编码 {success_count}/{len(video_files)} 个视频")
    print("\n💡 提示：如果原文件已备份（.mp4v_backup.mp4），可以删除备份文件以节省空间")


if __name__ == '__main__':
    main()
