import os.path
import warnings
import torch
from ultralytics import YOLO
from torchreid.reid.utils import FeatureExtractor

# -------------------------- 初始化配置 --------------------------
warnings.filterwarnings('ignore')

device_ = "cuda" if torch.cuda.is_available() else "cpu"


# OSNet ReID特征提取器
OSnet_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Models", "osnet_x1_0_imagenet.pth")
extractor = FeatureExtractor(
    model_name='osnet_x1_0',
    device=device_,
    model_path=OSnet_path  # 替换为实际权重路径
)


# YOLOv8行人检测
YOLO_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Models", "yolo_best.pt")

yolo_model = YOLO(YOLO_path)

DEVICE = torch.device(device_)
yolo_model.to(DEVICE)

# 跟踪参数
MAX_AGE = 200
N_INIT = 4
MAX_HISTORY_LENGTH = 20
IDstorage_path="ID.json"