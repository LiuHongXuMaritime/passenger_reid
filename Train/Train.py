from ultralytics import YOLO
# 训练配置自己改
model = YOLO(r'D:\project\AI1\all_project\artificial_intelligence\作业\乘客识别\train_yolo\CrowdHuman\data\runs\detect\yolo11s_train_PR\weights\last.pt')

if __name__ == '__main__':
    # YOLOv8训练命令（结合上述配置）
    model.train(
        data="yolo11s_train_PR.yaml",
        epochs=75,  # 训练轮次（足够收敛，配合早停避免过拟合）
        lr0=0.01,  # 初始学习率
        lrf=0.01,  # 最终学习率
        weight_decay=0.0005,  # 权重衰减（防止过拟合）
        device=0,
        batch=-1,
        # GPU编号（多卡用0,1））
        plots=True,
        name='yolo11s_train_PR',
        save=True,
        resume=True,
    )
