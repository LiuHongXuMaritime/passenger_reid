import numpy as np
from filterpy.kalman import KalmanFilter
from config import N_INIT
# -------------------------- 跟踪对象类 --------------------------
class Track:
    def __init__(self, bbox, score, feature, track_id):
        self.track_id = track_id
        self.bbox = bbox
        self.score = score
        self.feature = feature
        self.confidence = score
        self.time_since_update = 0
        self.hits = 1
        self.age = 1
        self.kalman_filter = self._init_kalman_filter()

        x1, y1, x2, y2 = bbox
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        self.kalman_filter.x[:4] = np.array([[cx], [cy], [w], [h]])

    def _init_kalman_filter(self):
        kf = KalmanFilter(7, 4)
        kf.F = np.array([[1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0, 0],
                         [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1]])
        kf.H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])
        kf.Q[-1, -1] *= 0.01
        kf.Q[4:, 4:] *= 0.01
        kf.R[2:, 2:] *= 10.0
        return kf

    def predict(self):
        if (self.kalman_filter.x[6] + self.kalman_filter.x[2]) <= 0:
            self.kalman_filter.x[6] *= 0.0
        self.kalman_filter.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hits = 0
        self.time_since_update += 1

    def update(self, bbox, score, feature):
        self.time_since_update = 0
        self.hits += 1
        self.score = score
        self.feature = feature
        self.confidence = score
        cx, cy, w, h = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, bbox[2] - bbox[0], bbox[3] - bbox[1]
        self.kalman_filter.update(np.array([[cx], [cy], [w], [h]]))
        cx, cy, w, h = self.kalman_filter.x[:4].flatten()
        self.bbox = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    @property
    def is_confirmed(self):
        return self.hits >= N_INIT

