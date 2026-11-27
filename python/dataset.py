"""BSDS500 로딩 및 실험 이미지 선정 (계획서 STEP A-1, 3.2).

사용법:
    python dataset.py                       # data/ 아래에서 BSDS500 images 폴더 자동 탐색
    python dataset.py --images-dir <경로>   # 직접 지정

결과로 data/splits.json 이 생성된다. 이후 모든 스크립트는 이 파일만 읽는다.
HE 부분집합을 최종 결과 확인 전에 확정하기 위해, 기존 splits.json은 --force 없이 덮어쓰지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import config

SPLIT_DIRS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 200, "val": 100, "test": 200}


# ---------------------------------------------------------------------------
# 경로 탐색
# ---------------------------------------------------------------------------
def find_images_dir(root: Path) -> Path:
    """root 아래에서 train/ 과 test/ 를 가진 'images' 폴더를 찾는다.

    공식 압축(BSR_bsds500.tgz)은 BSR/BSDS500/data/images/{train,val,test} 구조다.
    """
    root = Path(root)
    candidates = [root] + sorted(p for p in root.rglob("images") if p.is_dir())
    for cand in candidates:
        if (cand / "train").is_dir() and (cand / "test").is_dir():
            return cand
    raise FileNotFoundError(
        f"{root} 아래에서 BSDS500 images 폴더(train/, test/ 포함)를 찾지 못했습니다. "
        "--images-dir 로 직접 지정하세요."
    )


def list_ids(images_dir: Path, split: str) -> list[str]:
    """split 폴더의 이미지 ID(파일명 stem) 목록. 정렬된 순서로 반환한다."""
    folder = Path(images_dir) / split
    return sorted(p.stem for p in folder.glob("*.jpg"))


def image_path(images_dir: Path, image_id: str) -> Path:
    """이미지 ID로 실제 파일 경로를 찾는다. BSDS500의 ID는 split 간에 겹치지 않는다."""
    for split in SPLIT_DIRS:
        p = Path(images_dir) / split / f"{image_id}.jpg"
        if p.is_file():
            return p
    raise FileNotFoundError(f"이미지 {image_id}.jpg 를 {images_dir} 에서 찾을 수 없습니다.")


# ---------------------------------------------------------------------------
# 선정
# ---------------------------------------------------------------------------
def _choose(rng: np.random.Generator, ids: list[str], n: int) -> list[str]:
    if len(ids) < n:
        raise ValueError(f"{n}장을 뽑아야 하는데 후보가 {len(ids)}장뿐입니다.")
    picked = rng.choice(np.array(ids), size=n, replace=False)
    return sorted(str(x) for x in picked)


def select_splits(images_dir: Path, seed: int = config.SEED) -> dict:
    images_dir = Path(images_dir)
    counts = {s: len(list_ids(images_dir, s)) for s in SPLIT_DIRS}
    for s, n in counts.items():
        if n != EXPECTED_COUNTS[s]:
            print(f"[경고] {s}: {n}장 (BSDS500 기준 {EXPECTED_COUNTS[s]}장)", file=sys.stderr)

    # 선정 순서를 바꾸면 결과가 달라지므로 이 순서를 유지할 것
    rng = np.random.default_rng(seed)
    dev = _choose(rng, list_ids(images_dir, "train"), config.N_DEV)
    eval_ = _choose(rng, list_ids(images_dir, "test"), config.N_EVAL)
    he = _choose(rng, eval_, config.N_HE)
    dev_initial = _choose(rng, dev, config.N_DEV_INITIAL)

    return {
        "seed": seed,
        "images_dir": str(images_dir),
        "source_counts": counts,
        "dev": dev,                    # 20장, Training Set
        "dev_initial": dev_initial,    # 5장, 초기 Python–Go 연동 테스트용
        "eval": eval_,                 # 100장, Test Set
        "he": he,                      # 10장, eval의 부분집합 (동형암호 실험)
        "reference": sorted(dev + eval_),  # 120장, Reference DB
    }


def load_splits(path: Path = config.SPLITS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        splits = json.load(f)
    # images_dir는 splits.json을 만든 PC의 절대경로다. 다른 PC(예: Linux 서버)에서 그 경로가 없으면
    # data/ 아래의 BSDS500 images 폴더를 대신 쓴다 (메모리에서만 바꾸고 splits.json은 그대로 둔다).
    if not Path(splits["images_dir"]).is_dir():
        try:
            splits["images_dir"] = str(find_images_dir(config.DATA_DIR))
        except FileNotFoundError:
            pass  # 이미지가 필요 없는 스크립트(plaintext_experiment.py 등)는 그대로 진행한다
    return splits


def resolve_subset(splits: dict, subset: str) -> list[str]:
    """'dev_initial', 'dev', 'eval', 'he', 'reference' 또는 쉼표로 구분한 ID 목록."""
    if subset in splits and isinstance(splits[subset], list):
        return list(splits[subset])
    ids = [s.strip() for s in subset.split(",") if s.strip()]
    unknown = [i for i in ids if i not in splits["reference"]]
    if unknown:
        raise ValueError(f"Reference DB에 없는 ID: {unknown}")
    return ids


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="BSDS500 실험 이미지 선정 → splits.json")
    ap.add_argument("--images-dir", type=Path, default=None,
                    help="BSDS500 images 폴더 (train/val/test 포함). 생략 시 data/ 아래 자동 탐색")
    ap.add_argument("--out", type=Path, default=config.SPLITS_PATH)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--force", action="store_true", help="기존 splits.json 덮어쓰기")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} 가 이미 있습니다. 선정 결과를 바꾸려면 --force 를 붙이세요.")

    images_dir = args.images_dir or find_images_dir(config.DATA_DIR)
    splits = select_splits(images_dir, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)

    print(f"images_dir : {images_dir}")
    print(f"dev        : {len(splits['dev'])}장  (initial {len(splits['dev_initial'])}장: {splits['dev_initial']})")
    print(f"eval       : {len(splits['eval'])}장  (HE {len(splits['he'])}장)")
    print(f"reference  : {len(splits['reference'])}장")
    print(f"저장       : {args.out}")


if __name__ == "__main__":
    main()
