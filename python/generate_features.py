"""특징 벡터 생성 및 JSON 저장 (계획서 STEP A-4, A-5).

1차 마일스톤 (기본값): 개발용 초기 5장의 원본에서 16×16, 32×32 Pixel/Edge 특징 생성
    python generate_features.py --clean

개발용 5장 + 10가지 변형 (B 연동 테스트용):
    python generate_features.py --clean --distortions all

전체 실험 (평가 100장 × 10변형, Reference 120장):
    python generate_features.py --clean --query-subset eval --reference-subset reference --distortions all

생성 결과:
    features/reference/{pixel,edge}_{16,32}/{image_id}__identity.json
    features/query/{pixel,edge}_{16,32}/{image_id}__{distortion}.json
    features/manifest.json   (전처리 설정, 라이브러리 버전, 사용한 ID 목록)
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import config
import dataset
import distortions
import feature_io
from features import extract_all
from preprocess import preprocess_image


def parse_distortions(arg: str) -> list[str]:
    if arg == "all":
        names = list(distortions.DISTORTION_NAMES)
    else:
        names = [s.strip() for s in arg.split(",") if s.strip()]
    missing = [n for n in names if n not in distortions.REGISTRY]
    if missing:
        sys.exit(f"아직 구현되지 않은 변형: {missing}  (구현됨: {distortions.available()})")
    return names


def clean_output(root: Path) -> None:
    for role in feature_io.ROLES:
        shutil.rmtree(root / role, ignore_errors=True)
    (root / "manifest.json").unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="특징 벡터 생성 → features/*.json")
    ap.add_argument("--splits", type=Path, default=config.SPLITS_PATH)
    ap.add_argument("--images-dir", type=Path, default=None,
                    help="splits.json의 images_dir 대신 사용할 경로")
    ap.add_argument("--query-subset", default="dev_initial",
                    help="dev_initial | dev | eval | he | reference | 쉼표로 구분한 ID")
    ap.add_argument("--reference-subset", default="dev_initial",
                    help="dev_initial | dev | eval | he | reference | 쉼표로 구분한 ID")
    ap.add_argument("--distortions", default="identity",
                    help="'all' 또는 쉼표로 구분한 변형 이름 (기본: identity)")
    ap.add_argument("--out", type=Path, default=config.FEATURES_DIR)
    ap.add_argument("--clean", action="store_true",
                    help="기존 features/reference, features/query 를 지우고 새로 생성")
    args = ap.parse_args()

    splits = dataset.load_splits(args.splits)
    images_dir = args.images_dir or Path(splits["images_dir"])
    query_ids = dataset.resolve_subset(splits, args.query_subset)
    ref_ids = dataset.resolve_subset(splits, args.reference_subset)
    dist_names = parse_distortions(args.distortions)

    if args.clean:
        clean_output(args.out)

    n_written = 0
    timings_ms: list[float] = []

    # Reference: 변형 없는 원본
    for image_id in ref_ids:
        img = preprocess_image(dataset.image_path(images_dir, image_id))
        for (ft, res), vec in extract_all(img).items():
            feature_io.write_vector(args.out, "reference", image_id, "identity", ft, res, vec)
            n_written += 1

    # Query: 원본 및 변형
    for image_id in query_ids:
        t0 = time.perf_counter()
        base = preprocess_image(dataset.image_path(images_dir, image_id))
        timings_ms.append((time.perf_counter() - t0) * 1e3)
        for name in dist_names:
            img = distortions.apply(name, base, image_id)
            for (ft, res), vec in extract_all(img).items():
                feature_io.write_vector(args.out, "query", image_id, name, ft, res, vec)
                n_written += 1

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema": list(feature_io.SCHEMA_KEYS),
        "layout": "{role}/{feature_type}_{resolution}/{image_id}__{distortion}.json",
        "config": config.as_dict(),
        "versions": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "splits_seed": splits["seed"],
        "query_subset": args.query_subset,
        "reference_subset": args.reference_subset,
        "query_ids": query_ids,
        "reference_ids": ref_ids,
        # 동형암호 실험용 부분집합 (splits.json에서 그대로 복사, 결과 확인 전에 확정됨)
        "he_ids": list(splits["he"]),
        "he_ids_in_query": [i for i in splits["he"] if i in set(query_ids)],
        "distortions": dist_names,
        "distortion_config": distortions.describe(),
        "counts": {
            "query_vectors_per_feature": len(query_ids) * len(dist_names),
            "reference_vectors_per_feature": len(ref_ids),
            "files_written": n_written,
        },
        "preprocess_ms_median": float(np.median(timings_ms)) if timings_ms else None,
    }
    feature_io.write_manifest(args.out, manifest)

    print(f"query     : {len(query_ids)}장 × 변형 {len(dist_names)}종 ({', '.join(dist_names)})")
    print(f"reference : {len(ref_ids)}장")
    print(f"파일      : {n_written}개 → {args.out}")


if __name__ == "__main__":
    main()
