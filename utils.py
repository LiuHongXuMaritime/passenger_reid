from Class._base_ import *
from Class.CustomReIDTracker import CustomReIDTracker
from Class.FixedIDManager import FixedIDManager
from config import *

fixed_id_manager = FixedIDManager(storage_path=IDstorage_path)
# -------------------------- 工具函数 --------------------------
def extract_reid_feature(frame, bbox, img_w, img_h):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)
    if (x2 - x1) < 30 or (y2 - y1) < 50:
        return None

    person_img = cv2.resize(frame[y1:y2, x1:x2], (128, 256))
    person_img = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB) / 255.0
    person_img = torch.from_numpy(person_img.transpose(2, 0, 1)).float().to(DEVICE).unsqueeze(0)

    with torch.no_grad():
        feat = extractor(person_img).cpu().numpy().flatten()

    norm = np.linalg.norm(feat)
    if norm == 0:
        return None
    return feat / norm


def is_track_crossed_up_line(track_history, line_y, track_id, counted_ids):
    """检查轨迹是否跨越上车线（仅判断一次，方向为上→下）"""
    if track_id in counted_ids or len(track_history) < 2:
        return False

    # 遍历轨迹点，检查是否有连续两个点跨越线上车线（上→下）
    for i in range(1, len(track_history)):
        prev_y = track_history[i - 1][1]
        curr_y = track_history[i][1]
        if prev_y <= line_y < curr_y:
            return True
    return False


def is_track_crossed_down_line(track_history, line_y, track_id, counted_ids):
    """检查轨迹是否跨越下车线（仅判断一次，方向为下→上）"""
    if track_id in counted_ids or len(track_history) < 2:
        return False

    # 遍历轨迹点，检查是否有连续两个点跨越线下车线（下→上）
    for i in range(1, len(track_history)):
        prev_y = track_history[i - 1][1]
        curr_y = track_history[i][1]
        if prev_y >= line_y and curr_y < line_y:
            return True
    return False


def process_video(video_path, output_path="track_output_single_id.mp4", roi=(0, 0, None, None),
                  up_line_y=200, down_line_y=None,mode="up"):
    """
    处理视频：上下车乘客识别 + 轨迹计数 + 库内状态标注
    :param mode:
    :param video_path: 输入视频路径
    :param output_path: 输出视频路径
    :param roi: ROI区域 (x_start, y_start, width, height)
    :param up_line_y: 上车线y坐标
    :param down_line_y: 下车线y坐标，默认为None则自动计算
    """
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 解析ROI参数
    x_start, y_start, roi_w, roi_h = roi
    roi_w = orig_w - x_start if roi_w is None else roi_w
    roi_h = orig_h - y_start if roi_h is None else roi_h
    x_end = min(x_start + roi_w, orig_w)
    y_end = min(y_start + roi_h, orig_h)

    # 自动计算下车线位置（如果未指定）
    if down_line_y is None:
        down_line_y = y_end - 50  # 默认在ROI底部上方50像素处

    # 视频写入配置
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

    # 初始化跟踪器
    tracker = CustomReIDTracker(fixed_id_manager)
    track_history = {}
    id_mapping = {}  # 临时ID→正式ID的映射 {temp_id: formal_id}

    # 上下车计数核心变量
    up_counted_ids = set()  # 记录已上车的ID
    down_counted_ids = set()  # 记录已下车的ID
    up_passenger_count = 0  # 上车总人数
    down_passenger_count = 0  # 下车总人数

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()
        # 绘制ROI区域
        cv2.rectangle(display_frame, (x_start, y_start), (x_end, y_end), (255, 255, 0), 2)
        cv2.putText(display_frame, "ROI Area", (x_start, y_start - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # 绘制上车线（红色实线）
        if mode=="up":
            cv2.line(display_frame, (x_start, up_line_y), (x_end, up_line_y), (0, 0, 255), 3, cv2.LINE_AA)
            cv2.putText(display_frame, "Boarding Line", (x_start, up_line_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 绘制下车线（绿色实线）
        if mode=="down":
            cv2.line(display_frame, (x_start, down_line_y), (x_end, down_line_y), (0, 255, 0), 3, cv2.LINE_AA)
            cv2.putText(display_frame, "Alighting Line", (x_start, down_line_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # ROI区域YOLO检测
        cropped_frame = frame[y_start:y_end, x_start:x_end]
        results = yolo_model(cropped_frame, classes=0, conf=0.3, iou=0.4, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                conf = float(box.conf[0])
                if (x2 - x1) < 30 or (y2 - y1) < 50:
                    continue

                feat = extract_reid_feature(cropped_frame, (x1, y1, x2, y2), cropped_frame.shape[1],
                                            cropped_frame.shape[0])
                if feat is not None:
                    abs_bbox = (x1 + x_start, y1 + y_start, x2 + x_start, y2 + y_start)
                    detections.append({'bbox': abs_bbox, 'score': conf, 'feature': feat})

        # 更新跟踪器
        outputs = tracker.update(detections)

        # 构建快速查找表
        track_dict = {t.track_id: t for t in tracker.tracks}

        # -------------------------- 核心逻辑：轨迹越线+临时ID转正 --------------------------
        if len(outputs) > 0:
            for output in outputs:
                x1, y1, x2, y2, _, track_id = map(int, output)
                # 更新轨迹（处理ID映射：如果是已转正的ID，用正式ID存储轨迹）
                actual_id = id_mapping.get(track_id, track_id)
                if actual_id not in track_history:
                    track_history[actual_id] = []
                track_history[actual_id].append(((x1 + x2) // 2, (y1 + y2) // 2))
                track_history[actual_id] = track_history[actual_id][-MAX_HISTORY_LENGTH:]

                # 检查轨迹是否跨越上车线（上→下）
                if mode =="up" and is_track_crossed_up_line(track_history[actual_id], up_line_y, actual_id, up_counted_ids):
                    up_passenger_count += 1
                    up_counted_ids.add(actual_id)

                    # 如果是临时ID，转正并更新映射
                    if fixed_id_manager.is_temp_id(actual_id):
                        formal_id = fixed_id_manager.assign_formal_id(actual_id)
                        if formal_id:
                            id_mapping[actual_id] = formal_id
                            # 轨迹历史替换为正式ID
                            track_history[formal_id] = track_history.pop(actual_id)
                            up_counted_ids.remove(actual_id)
                            up_counted_ids.add(formal_id)
                            print(f"临时ID:{actual_id} 上车转正为正式ID:{formal_id}！上车总数：{up_passenger_count}")
                    else:
                        print(f"正式ID:{actual_id} 上车！上车总数：{up_passenger_count}")

                # 检查轨迹是否跨越下车线（下→上）

                if mode =="down" and is_track_crossed_down_line(track_history[actual_id], down_line_y, actual_id, down_counted_ids):
                    down_passenger_count += 1
                    down_counted_ids.add(actual_id)

                    # 如果是临时ID，也需要转正（下车也可以触发转正）
                    if fixed_id_manager.is_temp_id(actual_id):
                        formal_id = fixed_id_manager.assign_formal_id(actual_id)
                        if formal_id:
                            id_mapping[actual_id] = formal_id
                            # 轨迹历史替换为正式ID
                            track_history[formal_id] = track_history.pop(actual_id)
                            down_counted_ids.remove(actual_id)
                            down_counted_ids.add(formal_id)
                            print(f"临时ID:{actual_id} 下车转正为正式ID:{formal_id}！下车总数：{down_passenger_count}")
                    else:
                        print(f"正式ID:{actual_id} 下车！下车总数：{down_passenger_count}")
        # -------------------------------------------------------------------------------

        # 可视化跟踪结果 + 上下车状态标注
        if len(outputs) > 0:
            for output in outputs:
                x1, y1, x2, y2, _, track_id = map(int, output)
                # 处理ID映射（显示正式ID）
                display_id = id_mapping.get(track_id, track_id)

                # 绘制框颜色：
                # 已上车（蓝色）、已下车（青色）、临时ID（橙色）、正式未计数（绿色）、丢失（红色）
                if display_id in up_counted_ids:
                    color = (255, 0, 0)  # 已上车（蓝色）
                elif display_id in down_counted_ids:
                    color = (255, 255, 0)  # 已下车（青色）
                elif fixed_id_manager.is_temp_id(display_id):
                    color = (0, 165, 255)  # 临时ID（橙色）
                else:
                    track = track_dict.get(track_id)
                    color = (0, 255, 0) if (track and track.time_since_update == 0) else (0, 0, 255)

                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

                # 标注ID和上下车状态
                id_text = f"ID:{display_id}"
                cv2.putText(display_frame, id_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # 上下车状态
                if display_id in up_counted_ids:
                    status_text = "have_been_up"
                    status_color = (255, 0, 0)
                elif display_id in down_counted_ids:
                    status_text = "have_been_down"
                    status_color = (255, 255, 0)
                else:
                    status_text = "have_never_been"
                    status_color = (0, 255, 255)

                cv2.putText(display_frame, status_text, (x1, y1 - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

                # 绘制轨迹（用显示ID的轨迹）
                display_track_id = id_mapping.get(track_id, track_id)
                history = track_history.get(display_track_id, [])
                if len(history) > 1:
                    points = np.array(history, dtype=np.int32)
                    cv2.polylines(display_frame, [points], False, color, 2)

        # 显示计数结果
        cv2.putText(display_frame, f"Up: {up_passenger_count} Down: {down_passenger_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

        # 定期清理旧轨迹数据
        if len(track_history) > 500:
            active_ids = set(id_mapping.values())
            active_ids.update(id_mapping.keys())
            to_remove = [k for k in track_history if k not in active_ids][:100]
            for k in to_remove:
                del track_history[k]

        # 保存和显示
        out.write(display_frame)
        show_frame = cv2.resize(display_frame, (int(orig_w * 0.8), int(orig_h * 0.8)))
        cv2.imshow("Passenger Tracking - Up/Down Detection", show_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 资源释放
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"视频处理完成！")
    print(f"上车乘客数：{up_passenger_count}")
    print(f"下车乘客数：{down_passenger_count}")
    print(f"正式入库的乘客ID：{list(fixed_id_manager.id_database.keys())}")
