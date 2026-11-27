"""Pixel 및 Edge 특징 추출 (계획서 STEP A-3).

입력: preprocess_image() 결과 또는 그 변형 영상 (128×128, float64, [0, 1])
출력: 행 우선 순서로 펼친 float64 벡터 (16×16 → 256, 32×32 → 1,024), 값 범위 [0, 1]
"""

from __future__ import annotations

import cv2
import numpy as np

import config

EDGE_NORM = 4.0 * np.sqrt(2.0)
_BORDER = cv2.BORDER_REFLECT_101


def _check_input(img: np.ndarray) -> None:
    if img.dtype != np.float64 or img.ndim != 2:
        raise ValueError(f"128×128 float64 grayscale 이미지가 필요합니다 (받은 값: {img.dtype}, {img.shape})")


def _downsample(img: np.ndarray, res: int) -> np.ndarray:
    return cv2.resize(img, (res, res), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Pixel
# ---------------------------------------------------------------------------
def pixel_feature(img: np.ndarray, res: int) -> np.ndarray:
    _check_input(img)
    return _downsample(img, res).reshape(-1).astype(np.float64)  # 행 우선(C order)


# ---------------------------------------------------------------------------
# Edge
# ---------------------------------------------------------------------------
def edge_map(img: np.ndarray) -> np.ndarray:
    """128×128 정규화 edge magnitude 맵. 값 범위 [0, 1].

    Gaussian(3×3, σ=0.8) → Sobel(3×3, CV_64F) → sqrt(Gx²+Gy²) / (4√2)
    """
    _check_input(img)
    k = config.EDGE_GAUSSIAN_KSIZE
    s = config.EDGE_GAUSSIAN_SIGMA
    blurred = cv2.GaussianBlur(img, (k, k), sigmaX=s, sigmaY=s, borderType=_BORDER)
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=config.EDGE_SOBEL_KSIZE,
                   scale=1, delta=0, borderType=_BORDER)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=config.EDGE_SOBEL_KSIZE,
                   scale=1, delta=0, borderType=_BORDER)
    return np.sqrt(gx * gx + gy * gy) / EDGE_NORM


def edge_feature(img: np.ndarray, res: int) -> np.ndarray:
    return _downsample(edge_map(img), res).reshape(-1).astype(np.float64)


# ---------------------------------------------------------------------------
# 공통 인터페이스
# ---------------------------------------------------------------------------
EXTRACTORS = {
    "pixel": pixel_feature,
    "edge": edge_feature,
}


def extract(img: np.ndarray, feature_type: str, res: int) -> np.ndarray:
    return EXTRACTORS[feature_type](img, res)


def extract_all(img: np.ndarray,
                feature_types=config.FEATURE_TYPES,
                resolutions=config.RESOLUTIONS) -> dict[tuple[str, int], np.ndarray]:
    """{(feature_type, res): vector}. edge 맵은 한 번만 계산해 두 해상도에 재사용한다."""
    out: dict[tuple[str, int], np.ndarray] = {}
    emap = edge_map(img) if "edge" in feature_types else None
    for ft in feature_types:
        for res in resolutions:
            if ft == "edge":
                out[(ft, res)] = _downsample(emap, res).reshape(-1).astype(np.float64)
            else:
                out[(ft, res)] = extract(img, ft, res)
    return out
