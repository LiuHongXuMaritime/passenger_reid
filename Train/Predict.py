from ultralytics import YOLO
# 训练配置自己改
model = YOLO(
    r'D:\project\AI1\all_project\artificial_intelligence\作业\乘客识别\train_yolo\CrowdHuman\data\runs\detect\yolo11s_train_PR\weights\best.pt')

if __name__ == '__main__':
    model.predict(
        source="images/train/284193,16095000387f683d.jpg",
        save=True,
    )
