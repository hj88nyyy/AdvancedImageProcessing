"""이미지 변형 (계획서 STEP A-5, 3.3).

모든 변형은 전처리된 128×128, [0, 1] float64 이미지에 '독립적으로' 적용한다.
(변형끼리 누적하지 않음) 출력도 같은 형태·자료형이며, 이후 features.py로 16×16 / 32×32 특징을 뽑는다.

| 조건명            | 설정                                                        |
|-------------------|-------------------------------------------------------------|
| identity          | 변형 없음                                                   |
| brightness_plus   | +0.10 후 [0, 1] clipping                                     |
| brightness_minus  | −0.10 후 [0, 1] clipping                                     |
| noise_002         | Gaussian noise σ=0.02 후 clipping                            |
| noise_005         | Gaussian noise σ=0.05 후 clipping                            |
| blur_2            | Gaussian blur 25×25, σ=2                                     |
| blur_4            | Gaussian blur 25×25, σ=4                                     |
| shift_4           | 오른쪽으로 4 px 수평 이동, 반사 경계                         |
| shift_8           | 오른쪽으로 8 px 수평 이동, 반사 경계                         |
| rotation_5        | 이미지 중심 기준 반시계 5°, 선형 보간, 반사 경계             |

계획서에 명시되지 않아 정한 사항
  - 반사 경계: 모든 변형에서 BORDER_REFLECT_101 (edge 특징의 border 설정과 동일. numpy의 mode='reflect')
  - Blur border: 위와 동일하게 BORDER_REFLECT_101
  - Noise seed: (config.SEED, image_id)로 결정 → 처리 순서·실행 횟수와 무관하게 재현.
    noise_002와 noise_005는 같은 표준정규 패턴 z에 σ만 곱해 사용하므로 두 조건은 강도만 다르다.
  - 이동 방향: 오른쪽(+x). 회전 방향: OpenCV 기준 양의 각도(화면상 반시계).
  - 회전 중심: ((W−1)/2, (H−1)/2) — 픽셀 좌표계의 정확한 중심
"""

from __future__ import annotations

import zlib
from typing import Callable

import cv2
import numpy as np

import config

# 계획서 순서 그대로
DISTORTION_NAMES = (
    "identity",
    "brightness_plus",
    "brightness_minus",
    "noise_002",
    "noise_005",
    "blur_2",
    "blur_4",
    "shift_4",
    "shift_8",
    "rotation_5",
)

BORDER = cv2.BORDER_REFLECT_101
BORDER_NAME = "BORDER_REFLECT_101"
BLUR_KSIZE = 25

# manifest.json에 기록되는 파라미터
PARAMS: dict[str, dict] = {
    "identity": {},
    "brightness_plus": {"delta": +0.10, "clip": [0.0, 1.0]},
    "brightness_minus": {"delta": -0.10, "clip": [0.0, 1.0]},
    "noise_002": {"sigma": 0.02, "clip": [0.0, 1.0], "seed": "default_rng([SEED, image_seed(image_id)])"},
    "noise_005": {"sigma": 0.05, "clip": [0.0, 1.0], "seed": "default_rng([SEED, image_seed(image_id)])"},
    "blur_2": {"sigma": 2.0, "ksize": BLUR_KSIZE, "border": BORDER_NAME},
    "blur_4": {"sigma": 4.0, "ksize": BLUR_KSIZE, "border": BORDER_NAME},
    "shift_4": {"dx": 4, "direction": "right", "border": BORDER_NAME},
    "shift_8": {"dx": 8, "direction": "right", "border": BORDER_NAME},
    "rotation_5": {"angle_deg": 5.0, "direction": "counter-clockwise", "center": "((W-1)/2, (H-1)/2)",
                   "interp": "INTER_LINEAR", "border": BORDER_NAME},
}

DistortionFn = Callable[[np.ndarray, str], np.ndarray]


# ---------------------------------------------------------------------------
# 기본 연산 (테스트와 재사용을 위해 파라미터를 직접 받는 형태)
# ---------------------------------------------------------------------------
def image_seed(image_id: str) -> int:
    """이미지 ID → 정수 seed. BSDS500 ID는 숫자이므로 그대로, 그 외에는 CRC32.

    Python 내장 hash()는 실행마다 값이 바뀌므로 사용하지 않는다.
    """
    s = str(image_id)
    return int(s) if s.isdigit() else zlib.crc32(s.encode("utf-8"))


def standard_normal_pattern(image_id: str, shape: tuple[int, ...]) -> np.ndarray:
    """이미지마다 고정된 N(0, 1) 패턴. noise_002/noise_005가 공유한다."""
    rng = np.random.default_rng([config.SEED, image_seed(image_id)])
    return rng.standard_normal(shape)


def adjust_brightness(img: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(img + delta, 0.0, 1.0)


def add_gaussian_noise(img: np.ndarray, sigma: float, image_id: str) -> np.ndarray:
    z = standard_normal_pattern(image_id, img.shape)
    return np.clip(img + sigma * z, 0.0, 1.0)


def gaussian_blur(img: np.ndarray, sigma: float, ksize: int = BLUR_KSIZE) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=BORDER)


def shift_horizontal(img: np.ndarray, dx: int) -> np.ndarray:
    """오른쪽으로 dx 픽셀 이동. 왼쪽에 생기는 빈 영역은 반사(REFLECT_101)로 채운다.

    정수 이동이므로 보간 없이 정확히 계산한다: out[:, x] = img[:, x − dx]
    """
    if dx < 0:
        raise ValueError("dx는 0 이상이어야 합니다 (오른쪽 이동)")
    if dx == 0:
        return img.copy()
    padded = np.pad(img, ((0, 0), (dx, 0)), mode="reflect")  # numpy 'reflect' == OpenCV REFLECT_101
    return np.ascontiguousarray(padded[:, : img.shape[1]])


def rotate(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=BORDER)


# ---------------------------------------------------------------------------
# 조건명 → 함수 (img, image_id) → img
# ---------------------------------------------------------------------------
REGISTRY: dict[str, DistortionFn] = {
    "identity": lambda img, iid: img.copy(),
    "brightness_plus": lambda img, iid: adjust_brightness(img, PARAMS["brightness_plus"]["delta"]),
    "brightness_minus": lambda img, iid: adjust_brightness(img, PARAMS["brightness_minus"]["delta"]),
    "noise_002": lambda img, iid: add_gaussian_noise(img, PARAMS["noise_002"]["sigma"], iid),
    "noise_005": lambda img, iid: add_gaussian_noise(img, PARAMS["noise_005"]["sigma"], iid),
    "blur_2": lambda img, iid: gaussian_blur(img, PARAMS["blur_2"]["sigma"]),
    "blur_4": lambda img, iid: gaussian_blur(img, PARAMS["blur_4"]["sigma"]),
    "shift_4": lambda img, iid: shift_horizontal(img, PARAMS["shift_4"]["dx"]),
    "shift_8": lambda img, iid: shift_horizontal(img, PARAMS["shift_8"]["dx"]),
    "rotation_5": lambda img, iid: rotate(img, PARAMS["rotation_5"]["angle_deg"]),
}


def available() -> list[str]:
    return [n for n in DISTORTION_NAMES if n in REGISTRY]


def apply(name: str, img: np.ndarray, image_id: str) -> np.ndarray:
    """변형 적용. 입력 이미지는 수정하지 않는다."""
    if name not in REGISTRY:
        raise NotImplementedError(f"알 수 없는 변형: '{name}'. 사용 가능: {available()}")
    if img.dtype != np.float64 or img.ndim != 2:
        raise ValueError(f"128×128 float64 grayscale 이미지가 필요합니다 (받은 값: {img.dtype}, {img.shape})")
    out = REGISTRY[name](img, image_id)
    if out.shape != img.shape or out.dtype != np.float64:
        raise ValueError(f"{name}: 출력 형태가 입력과 달라졌습니다 ({out.shape}, {out.dtype})")
    # blur·회전은 가중치 합이 1이라 이론상 [0, 1]을 유지하지만 부동소수점 반올림으로
    # 1e-16 수준의 초과가 생길 수 있어 마지막에 한 번 더 고정한다.
    return np.clip(out, 0.0, 1.0)


def describe() -> dict:
    """manifest.json용 변형 설정."""
    return {"order": list(DISTORTION_NAMES), "params": PARAMS, "seed": config.SEED}
