"""临时脚本：处理单个视频片段"""
from pathlib import Path
from fix_videos_for_seeking import fix_video_for_seeking

if __name__ == "__main__":
    video_path = Path("Lap-Ar-3_segment_10-01_to_20-00.mp4")
    result = fix_video_for_seeking(video_path, keyframe_interval=5, target_fps=30)
    if result:
        print(f"\n✅ 处理完成: {result}")
    else:
        print("\n❌ 处理失败")

