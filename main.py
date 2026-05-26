from utils import *


if __name__ == '__main__':
    VIDEO_PATH = "Input.mp4"  # 替换为实际视频路径
    OUTPUT_PATH = "Output.mp4"
    # 添加下车线参数
    process_video(VIDEO_PATH, OUTPUT_PATH, (300, 0, 660 - 320, 600),
                  up_line_y=150, down_line_y=None)
