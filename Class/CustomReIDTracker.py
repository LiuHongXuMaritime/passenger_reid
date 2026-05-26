import numpy as np
from Class.Track import Track
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity
from PassengerReid.config import MAX_AGE

# -------------------------- 跟踪器类 --------------------------
class CustomReIDTracker:
    def __init__(self, fixed_id_manager):
        self.tracks = []
        self.fixed_id_manager = fixed_id_manager
        self.feature_cache = {}  # 缓存特征以减少重复计算

    def _iou(self, box1, box2):
        x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
        x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = (box1[2] - box1[0]) * (box1[3] - box1[1]) + (box2[2] - box2[0]) * (box2[3] - box2[1]) - inter
        return inter / union if union > 0 else 0

    def _compute_distance_matrix(self, detections, tracks):
        det_feats = np.array([d['feature'] for d in detections])
        track_feats = np.array([t.feature for t in tracks])
        cos_dist = 1 - cosine_similarity(det_feats, track_feats)
        iou_dist = np.zeros((len(detections), len(tracks)))
        for i, det in enumerate(detections):
            for j, track in enumerate(tracks):
                iou_dist[i, j] = 1 - self._iou(det['bbox'], track.bbox)
        return 0.7 * cos_dist + 0.3 * iou_dist

    def _process_single_box(self, bbox, score, feature):
        """处理未匹配的检测框：分配临时ID（不入库）"""
        cache_key = tuple(map(int, bbox))
        if cache_key in self.feature_cache:
            matched_id, sim = self.fixed_id_manager.auto_match_feature(self.feature_cache[cache_key], score, False)
        else:
            matched_id, sim = self.fixed_id_manager.auto_match_feature(feature, score, False)
            self.feature_cache[cache_key] = feature

        if not matched_id:
            # 分配临时ID（负数），不写入正式数据库
            matched_id = self.fixed_id_manager.assign_temp_id(feature, score)
        else:
            # 转换为整数ID
            matched_id = int(matched_id)

        new_track = Track(bbox=bbox, score=score, feature=feature, track_id=matched_id)
        self.tracks.append(new_track)

    def update(self, detections):
        # 清除过期缓存
        if len(self.feature_cache) > 1000:
            self.feature_cache.clear()

        # 卡尔曼预测
        for track in self.tracks:
            track.predict()

        # 过滤有效跟踪器/检测框
        valid_tracks = [t for t in self.tracks if t.time_since_update <= MAX_AGE]
        valid_dets = [d for d in detections if d['score'] >= 0.3]

        # 匈牙利算法匹配
        matches, unmatched_dets, unmatched_tracks = [], list(range(len(valid_dets))), list(range(len(valid_tracks)))
        if len(valid_dets) > 0 and len(valid_tracks) > 0:
            dist_matrix = self._compute_distance_matrix(valid_dets, valid_tracks)
            det_idx, track_idx = linear_sum_assignment(dist_matrix)
            for d_idx, t_idx in zip(det_idx, track_idx):
                if dist_matrix[d_idx, t_idx] < 0.4:
                    matches.append((d_idx, t_idx))
                    unmatched_dets.remove(d_idx)
                    unmatched_tracks.remove(t_idx)

        # 更新匹配的跟踪器
        for d_idx, t_idx in matches:
            det = valid_dets[d_idx]
            track = valid_tracks[t_idx]
            track.update(det['bbox'], det['score'], det['feature'])

        # 处理未匹配检测框
        for d_idx in unmatched_dets:
            det = valid_dets[d_idx]
            self._process_single_box(det['bbox'], det['score'], det['feature'])

        # 输出最终跟踪结果
        self.tracks = [t for t in self.tracks if t.time_since_update <= MAX_AGE]
        outputs = []
        for track in self.tracks:
            if track.is_confirmed:
                x1, y1, x2, y2 = track.bbox
                outputs.append([int(x1), int(y1), int(x2), int(y2), 0, track.track_id])

        return np.array(outputs)

