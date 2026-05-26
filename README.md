# 乘客上下车识别与跟踪系统
基于 YOLO + OSNet + 卡尔曼滤波 实现的公交/地铁乘客上下车检测、ReID 跟踪、越线计数系统

## 功能介绍
- 检测：使用 CrowdHuman数据集标注乘客[**上半身**]然后训练YOLO
- 行人检测：使用 YOLO 模型检测视频中的乘客 : [**上半身**]
- 行人重识别：OSNet 提取特征，实现乘客跨帧稳定跟踪
- 多目标跟踪：结合卡尔曼滤波与匈牙利算法
- 上下车计数：自动识别上车、下车行为并统计人数
- ID 管理：临时ID / 正式ID 自动切换，支持特征入库

## 项目结构
- passenger_reid
  - Class (各个类实现文件)
    - _base_.py
    - CustomReIDTracker.py (跟踪器类)
    - FixedIDManager.py    (乘客识别信息管理类)
    - Track.py             (轨迹类 卡尔曼滤波)
  - Models (各个网络模型的权重文件)
    - osnet_x1_0_imagenet.pth
    - yolo_best.pt
  - Effect (测试效果图片)
  - Train  (训练代码集)
  - config.py(配置文件, 包含网络权重文件路径、数据集路径、保存结果路径等)
  - main.py(主程序)
  - utils.py(工具函数)
  - Others


## 环境安装
```bash
pip install -r requirements.txt
```

## 运行方式
1. 配置 config.py 中的视频路径、模型路径
2. 运行主程序

```bash
python main.py
```

## 核心依赖
- opencv-python
- ultralytics
- torch
- torchreid
- filterpy
- numpy
- scipy
- ...

## 实现效果
- YOLO训练效果图:
  - ![图片](Effect/results.png)
- 训练数据集 
  - ![图片](Effect/train_batch0.jpg)
- 效果对比图 标注:预测
  - ![图片](Effect/val_batch0_labels.jpg)
  - ![图片](Effect/val_batch0_pred.jpg)
- 乘客实时检测与跟踪
- 上下车人数自动统计
- 稳定 ID 分配，支持遮挡场景
- 输出带跟踪框与人数统计的视频
- ![图片](Effect/Effect1.png)
- ![图片](Effect/Effect2.png)
