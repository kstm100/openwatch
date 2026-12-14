"""학습한 케라스 모델과 같은 계산을 numpy로 한다 (텐서플로 없이 깃허브 Actions에서 빠르게 실행).
가중치는 docs/models/*.bin — 웹페이지와 같은 파일을 쓴다."""
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

MODELS = Path(__file__).resolve().parent.parent / "docs" / "models"
LSTM_SHAPES = [(6, 256), (64, 256), (256,), (64, 128), (32, 128), (128,), (32, 16), (16,), (16, 1), (1,)]
CNN_SHAPES = [(3, 3, 3, 32), (32,), (3, 3, 32, 64), (64,), (3, 3, 64, 128), (128,), (3, 3, 128, 128), (128,), (128, 3), (3,)]


def _split(arr, shapes):
    out, o = [], 0
    for sh in shapes:
        n = int(np.prod(sh)); out.append(arr[o:o + n].reshape(sh)); o += n
    assert o == arr.size, "가중치 크기가 맞지 않음"
    return out


def _sig(x):
    return 1 / (1 + np.exp(-x))


class LSTM:
    def __init__(self):
        self.w = _split(np.fromfile(MODELS / "lstm.bin", dtype="<f4"), LSTM_SHAPES)

    @staticmethod
    def _layer(seq, W, U, b, n):
        h, c, outs = np.zeros(n), np.zeros(n), []
        for x in seq:
            z = x @ W + h @ U + b
            i, f, g, o = _sig(z[:n]), _sig(z[n:2 * n]), np.tanh(z[2 * n:3 * n]), _sig(z[3 * n:])
            c = f * c + i * g; h = o * np.tanh(c); outs.append(h)
        return np.array(outs)

    def score(self, now: datetime, release: datetime) -> float:
        W1, U1, b1, W2, U2, b2, D1, d1, D2, d2 = self.w
        seq = np.array([features(now - timedelta(hours=23 - k), release) for k in range(24)])
        h = self._layer(self._layer(seq, W1, U1, b1, 64), W2, U2, b2, 32)[-1]
        return float(_sig(np.maximum(0, h @ D1 + d1) @ D2 + d2)[0])


def features(t: datetime, release: datetime):
    hour = t.hour + t.minute / 60
    dow = t.weekday()
    dday = (release - t).total_seconds() / 86400
    return [math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
            min(45, max(-5, dday)) / 30, 1.0 if dow >= 5 else 0.0]


def _conv(x, K, b):
    H, W, C = x.shape
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    cols = np.stack([p[dy:dy + H, dx:dx + W, :] for dy in range(3) for dx in range(3)], axis=2)  # H,W,9,C
    y = cols.reshape(H * W, 9 * C) @ K.reshape(9 * C, -1) + b
    return np.maximum(0, y).reshape(H, W, -1)


def _pool(x):
    H, W, C = x.shape
    return x.reshape(H // 2, 2, W // 2, 2, C).max(axis=(1, 3))


class CNN:
    """소형 CNN 5개(씨앗만 다름) 앙상블. 출력: [오픈 전, 오픈, 오류] 확률."""

    def __init__(self):
        self.nets = [[w.astype(np.float32) for w in _split(np.fromfile(MODELS / f"cnn_s{s}.bin", dtype="<f2"), CNN_SHAPES)]
                     for s in range(5)]

    @staticmethod
    def load(path) -> np.ndarray:
        # 학습 때(keras load_img)와 같은 최근접 보간
        return np.asarray(Image.open(path).convert("RGB").resize((160, 160), Image.NEAREST), dtype=np.float32)

    def predict(self, path) -> list:
        x0 = self.load(path) / 255.0
        probs = []
        for w in self.nets:
            x = _pool(_conv(x0, w[0], w[1]))
            x = _pool(_conv(x, w[2], w[3]))
            x = _pool(_conv(x, w[4], w[5]))
            x = _conv(x, w[6], w[7]).mean(axis=(0, 1))
            z = x @ w[8] + w[9]
            e = np.exp(z - z.max()); probs.append(e / e.sum())
        return [float(v) for v in np.mean(probs, axis=0)]
