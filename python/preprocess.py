"""공통 이미지 전처리 (계획서 STEP A-2).

원본 로딩 → Grayscale → 정사각형 Center Crop → 128×128 Resize → float64 → /255
결과는 [0, 1] 범위의 128×128 float64 배열이며, 이미지 변형과 특징 추출은 모두 이 배열에서 시작한다.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import config


def load_gray(path: Path) -> np.ndarray:
    """컬러로 읽은 뒤 cvtColor로 grayscale 변환 (uint8).

    IMREAD_GRAYSCALE은 JPEG 디코더 내부 변환을 쓸 수 있어 cvtColor 결과와 미세하게 다를 수 있으므로,
    변환 경로를 명시적으로 고정한다.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def center_crop_square(img: np.ndarray) -> np.ndarray:
    """짧은 변 길이의 정사각형으로 중앙 crop. BSDS500(481×321)은 321×321이 된다."""
    h, w = img.shape[:2]
    s = min(h, w)
    top = (h - s) // 2
    left = (w - s) // 2
    return img[top:top + s, left:left + s]


def preprocess_image(path: Path, size: int = config.BASE_SIZE) -> np.ndarray:
    """파일 경로 → [0, 1] 범위의 size×size float64 grayscale 이미지."""
    gray = load_gray(path)
    square = center_crop_square(gray)
    resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    img = resized.astype(np.float64) / 255.0
    return np.ascontiguousarray(img)
