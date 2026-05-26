import numpy as np
import json
import os
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from threading import Lock

# -------------------------- 固定ID管理器（新增临时ID逻辑） --------------------------
class FixedIDManager:
    def __init__(self, storage_path="fixed_track_ids.json"):
        self.storage_path = storage_path
        self.lock = Lock()
        self.id_database = self._load_database()  # 仅存储越线乘客
        self.temp_tracks = {}  # 临时存储未越线乘客 {temp_id: {"feature": ..., "confidence": ...}}
        self.MATCH_THRESHOLD = 0.85
        self.OCCLUSION_THRESHOLD = 0.85
        self.MIN_CONFIDENCE_FOR_UPDATE = 0.4
        self.temp_id_counter = -1  # 临时ID用负数，避免和正式ID冲突

    def _load_database(self):
        if not os.path.exists(self.storage_path):
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump({}, f, ensure_ascii=False, indent=4)
            return {}
        try:
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump({}, f, ensure_ascii=False, indent=4)
            return {}

    def _save_database(self):
        with self.lock:
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(self.id_database, f, ensure_ascii=False, indent=4)

    def _get_all_features(self, include_temp=False):
        """获取特征，include_temp=True时包含临时ID特征"""
        ids, features = [], []
        # 先加正式ID（越线乘客）
        for fid, data in self.id_database.items():
            ids.append(fid)
            features.append(np.array(data["feature"]))
        # 再加临时ID（未越线乘客）
        if include_temp:
            for temp_id, data in self.temp_tracks.items():
                ids.append(str(temp_id))
                features.append(np.array(data["feature"]))
        return np.array(ids), np.array(features) if features else np.array([])

    def auto_match_feature(self, new_feature, new_confidence=0.0, is_occlusion=False):
        """匹配特征：优先匹配正式ID，再匹配临时ID"""
        if not self.id_database and not self.temp_tracks:
            return None, 0.0

        current_threshold = self.OCCLUSION_THRESHOLD if is_occlusion else self.MATCH_THRESHOLD
        ids, lib_features = self._get_all_features(include_temp=True)
        if len(lib_features) == 0:
            return None, 0.0

        # 确保新特征维度正确
        if new_feature.ndim == 1:
            new_feature = new_feature.reshape(1, -1)
        elif new_feature.shape[0] != 1:
            new_feature = new_feature.reshape(1, -1)

        similarity_matrix = cosine_similarity(new_feature, lib_features)
        max_sim_idx = np.argmax(similarity_matrix)
        max_sim = similarity_matrix[0, max_sim_idx]
        matched_id = ids[max_sim_idx] if max_sim >= current_threshold else None

        # 仅更新正式ID的特征（临时ID不更新）
        if matched_id and new_confidence >= self.MIN_CONFIDENCE_FOR_UPDATE:
            if matched_id in self.id_database:  # 正式ID才更新
                old_data = self.id_database[matched_id]
                if new_confidence > float(old_data.get("last_confidence", 0.0)):
                    self.id_database[matched_id]["feature"] = new_feature.flatten().tolist()
                    self.id_database[matched_id]["last_update"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self.id_database[matched_id]["last_confidence"] = str(new_confidence)
                    self._save_database()
            elif int(matched_id) < 0:  # 临时ID，更新临时存储
                self.temp_tracks[int(matched_id)]["feature"] = new_feature.flatten().tolist()
                self.temp_tracks[int(matched_id)]["last_confidence"] = new_confidence

        return matched_id, max_sim

    def assign_temp_id(self, new_feature, new_confidence=0.0):
        """分配临时ID（未越线乘客）"""
        self.temp_id_counter -= 1
        temp_id = self.temp_id_counter
        self.temp_tracks[temp_id] = {
            "feature": new_feature.tolist(),
            "confidence": new_confidence,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return temp_id

    def assign_formal_id(self, temp_id):
        """临时ID转正（越线后）：将临时ID的特征写入正式数据库"""
        if temp_id not in self.temp_tracks:
            return None

        # 获取临时ID的特征和置信度
        temp_data = self.temp_tracks[temp_id]
        # 分配正式ID
        existing_ids = [int(fid) for fid in self.id_database.keys()] if self.id_database else []
        formal_id = str(max(existing_ids) + 1) if existing_ids else "1"
        while formal_id in self.id_database:
            formal_id = str(int(formal_id) + 1)

        # 写入正式数据库
        self.id_database[formal_id] = {
            "feature": temp_data["feature"],
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_confidence": str(temp_data["confidence"])
        }
        # 删除临时ID
        del self.temp_tracks[temp_id]
        self._save_database()
        return int(formal_id)

    def delete_id(self, fid):
        fid = str(fid)
        if fid in self.id_database:
            del self.id_database[fid]
            self._save_database()
            return True
        return False

    def get_id_info(self, fid):
        return self.id_database.get(str(fid), None)

    def is_id_in_database(self, fid):
        """判断是否是正式入库的ID（越线乘客）"""
        return str(fid) in self.id_database

    def is_temp_id(self, fid):
        """判断是否是临时ID（未越线乘客）"""
        try:
            return int(fid) < 0
        except ValueError:
            return False
