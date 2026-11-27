"""특징 벡터 JSON 입출력 (계획서 6. 공통 데이터 전달 형식).

파일 1개 = 벡터 1개:
    features/{reference|query}/{feature_type}_{resolution}/{image_id}__{distortion}.json

    {
        "image_id": "100075",
        "distortion": "identity",
        "feature_type": "pixel",
        "resolution": 16,
        "dimension": 256,
        "values": [...]
    }

Python json은 float를 repr(최단 왕복 표현)로 쓰므로 Go의 encoding/json으로 읽으면 float64가 비트 단위로 같다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np

ROLES = ("reference", "query")
SCHEMA_KEYS = ("image_id", "distortion", "feature_type", "resolution", "dimension", "values")


def subdir(root: Path, role: str, feature_type: str, resolution: int) -> Path:
    if role not in ROLES:
        raise ValueError(f"role은 {ROLES} 중 하나여야 합니다: {role}")
    return Path(root) / role / f"{feature_type}_{resolution}"


def vector_path(root: Path, role: str, image_id: str, distortion: str,
                feature_type: str, resolution: int) -> Path:
    return subdir(root, role, feature_type, resolution) / f"{image_id}__{distortion}.json"


def write_vector(root: Path, role: str, image_id: str, distortion: str,
                 feature_type: str, resolution: int, values: np.ndarray) -> Path:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size != resolution * resolution:
        raise ValueError(f"벡터 길이 {values.size} != {resolution}×{resolution}")
    record = {
        "image_id": str(image_id),
        "distortion": distortion,
        "feature_type": feature_type,
        "resolution": int(resolution),
        "dimension": int(values.size),
        "values": values.tolist(),
    }
    path = vector_path(root, role, image_id, distortion, feature_type, resolution)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
    return path


def read_vector(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    rec["values"] = np.asarray(rec["values"], dtype=np.float64)
    return rec


def iter_vectors(root: Path, role: str, feature_type: str, resolution: int) -> Iterator[dict]:
    folder = subdir(root, role, feature_type, resolution)
    for path in sorted(folder.glob("*.json")):
        rec = read_vector(path)
        rec["_path"] = path
        yield rec


def validate_record(rec: dict, role: str, feature_type: str, resolution: int) -> list[str]:
    """스키마 및 값 범위 검사. 문제 목록을 반환한다 (비어 있으면 통과)."""
    errs: list[str] = []
    name = rec.get("_path", rec.get("image_id"))
    keys = tuple(k for k in rec if not k.startswith("_"))
    if set(keys) != set(SCHEMA_KEYS):
        errs.append(f"{name}: 키 불일치 {keys}")
        return errs
    v = rec["values"]
    if rec["feature_type"] != feature_type or rec["resolution"] != resolution:
        errs.append(f"{name}: 폴더({feature_type}_{resolution})와 내용"
                    f"({rec['feature_type']}_{rec['resolution']}) 불일치")
    if rec["dimension"] != resolution * resolution or v.size != rec["dimension"]:
        errs.append(f"{name}: dimension={rec['dimension']}, len(values)={v.size}, 기대값={resolution**2}")
    if not np.all(np.isfinite(v)):
        errs.append(f"{name}: NaN/Inf 포함")
    elif v.min() < 0.0 or v.max() > 1.0:
        errs.append(f"{name}: 값 범위 [{v.min():.6g}, {v.max():.6g}] 가 [0, 1]을 벗어남")
    if role == "reference" and rec["distortion"] != "identity":
        errs.append(f"{name}: reference에는 identity만 있어야 함 ({rec['distortion']})")
    return errs


def write_manifest(root: Path, manifest: dict) -> Path:
    path = Path(root) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
    return path
