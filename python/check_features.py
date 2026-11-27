"""생성된 특징 벡터 검증 (1차 마일스톤 확인용).

    python check_features.py

수행 내용
  1. 스키마/차원/값 범위 [0, 1] 검사
  2. 이미지에서 특징을 다시 계산해 JSON 값과 비트 단위로 일치하는지 확인 (JSON 왕복 정밀도 검증)
  3. 모든 Query × Reference 평문 MSE 계산 → results/dev_plaintext_mse.csv
     (팀원 B가 Go 평문 MSE / CKKS MSE와 교차 검증할 기준값)
  4. identity Query의 자기 자신 MSE == 0, Top-1 == 자기 자신 확인
  5. 특징 시각화 → results/figures/dev_features.png

MSE(x, y) = (1/d) Σ (x_i − y_i)²
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import config
import dataset
import distortions
import feature_io
from features import edge_map, extract_all
from preprocess import preprocess_image


def mse(x: np.ndarray, y: np.ndarray) -> float:
    d = x.size
    diff = x - y
    return float(np.dot(diff, diff) / d)


def load_group(root: Path, role: str, ft: str, res: int, errors: list[str]) -> tuple[list[dict], int]:
    """검사를 통과한 레코드만 반환한다 (이후 MSE 계산에서 형태 오류로 멈추지 않도록)."""
    recs, n_total = [], 0
    for rec in feature_io.iter_vectors(root, role, ft, res):
        n_total += 1
        errs = feature_io.validate_record(rec, role, ft, res)
        if errs:
            errors.extend(errs)
        else:
            recs.append(rec)
    return recs, n_total


def save_figure(query_ids: list[str], images_dir: Path, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["Preprocessed 128", "Pixel 16", "Pixel 32", "Edge map 128", "Edge 16", "Edge 32"]
    n = len(query_ids)
    fig, axes = plt.subplots(n, len(cols), figsize=(2.0 * len(cols), 2.1 * n), squeeze=False)
    for r, image_id in enumerate(query_ids):
        img = preprocess_image(dataset.image_path(images_dir, image_id))
        emap = edge_map(img)
        feats = extract_all(img)
        evmax = max(float(emap.max()), 1e-12)  # edge는 값이 작아 행마다 표시 범위만 늘림
        panels = [
            (img, 1.0),
            (feats[("pixel", 16)].reshape(16, 16), 1.0),
            (feats[("pixel", 32)].reshape(32, 32), 1.0),
            (emap, evmax),
            (feats[("edge", 16)].reshape(16, 16), evmax),
            (feats[("edge", 32)].reshape(32, 32), evmax),
        ]
        for c, (arr, vmax) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        axes[r][0].set_ylabel(image_id, fontsize=9)
    fig.suptitle("Edge panels display-scaled per row (max edge value shown as white)", fontsize=8, y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def save_distortion_figure(image_id: str, dist_names: list[str], images_dir: Path, out_path: Path) -> None:
    """한 이미지에 대한 변형별 영상/특징 비교. edge 행은 identity의 최댓값을 공통 표시 상한으로 사용."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = preprocess_image(dataset.image_path(images_dir, image_id))
    evmax = max(float(edge_map(base).max()), 1e-12)
    row_titles = ["Image 128", "Edge map 128", "Pixel 16", "Edge 16"]
    fig, axes = plt.subplots(len(row_titles), len(dist_names),
                             figsize=(1.6 * len(dist_names), 1.75 * len(row_titles)), squeeze=False)
    for c, name in enumerate(dist_names):
        img = distortions.apply(name, base, image_id)
        feats = extract_all(img, resolutions=(16,))
        panels = [
            (img, 1.0),
            (edge_map(img), evmax),
            (feats[("pixel", 16)].reshape(16, 16), 1.0),
            (feats[("edge", 16)].reshape(16, 16), evmax),
        ]
        for r, (arr, vmax) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=8)
            if c == 0:
                ax.set_ylabel(row_titles[r], fontsize=8)
    fig.suptitle(f"Image {image_id}: distortions (edge rows share the identity edge-map max as white)",
                 fontsize=8, y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="특징 벡터 검증 및 평문 MSE 기준값 생성")
    ap.add_argument("--features", type=Path, default=config.FEATURES_DIR)
    ap.add_argument("--splits", type=Path, default=config.SPLITS_PATH)
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--out-csv", type=Path, default=config.RESULTS_DIR / "dev_plaintext_mse.csv")
    ap.add_argument("--figure", type=Path, default=config.FIGURES_DIR / "dev_features.png")
    ap.add_argument("--dist-figure", type=Path, default=config.FIGURES_DIR / "dev_distortions.png")
    ap.add_argument("--no-recompute", action="store_true", help="이미지 재계산 비교 생략")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    splits = dataset.load_splits(args.splits)
    images_dir = args.images_dir or Path(splits["images_dir"])

    errors: list[str] = []
    rows: list[tuple] = []
    query_ids_seen: set[str] = set()
    dists_seen: set[str] = set()
    self_mse: dict[tuple[str, str, int], list[float]] = {}  # (distortion, ft, res) → 자기 원본과의 MSE
    base_cache: dict[str, np.ndarray] = {}
    n_files = 0
    max_recompute_diff = 0.0
    self_zero_fail = 0
    top1_total = top1_hit = 0

    def base_image(image_id: str) -> np.ndarray:
        if image_id not in base_cache:
            base_cache[image_id] = preprocess_image(dataset.image_path(images_dir, image_id))
        return base_cache[image_id]

    for ft in config.FEATURE_TYPES:
        for res in config.RESOLUTIONS:
            refs, n_r = load_group(args.features, "reference", ft, res, errors)
            qs, n_q = load_group(args.features, "query", ft, res, errors)
            n_files += n_r + n_q
            if not refs or not qs:
                errors.append(f"{ft}_{res}: reference {len(refs)}개, query {len(qs)}개 — 비어 있음")
                continue

            # (2) 재계산 비교: JSON에 저장된 값이 float64 그대로인지 확인
            if not args.no_recompute:
                for rec in refs + qs:
                    base = base_image(rec["image_id"])
                    img = distortions.apply(rec["distortion"], base, rec["image_id"])
                    fresh = extract_all(img, feature_types=(ft,), resolutions=(res,))[(ft, res)]
                    if not np.array_equal(fresh, rec["values"]):
                        diff = float(np.max(np.abs(fresh - rec["values"])))
                        max_recompute_diff = max(max_recompute_diff, diff)
                        errors.append(f"{rec['_path']}: 재계산 값과 불일치 (max diff {diff:.3g})")

            # (3) 평문 MSE
            for q in qs:
                query_ids_seen.add(q["image_id"])
                dists_seen.add(q["distortion"])
                scores = [(r["image_id"], mse(q["values"], r["values"])) for r in refs]
                for ref_id, s in scores:
                    rows.append((ft, res, q["image_id"], q["distortion"], ref_id, s))
                # (4) 자기 자신 비교
                own = [s for rid, s in scores if rid == q["image_id"]]
                if own:
                    self_mse.setdefault((q["distortion"], ft, res), []).append(own[0])
                if q["distortion"] == "identity":
                    if own and own[0] != 0.0:
                        self_zero_fail += 1
                        errors.append(f"{ft}_{res} {q['image_id']}: identity 자기 MSE = {own[0]!r} (0 이어야 함)")
                if any(rid == q["image_id"] for rid, _ in scores):
                    top1_total += 1
                    best = min(scores, key=lambda t: t[1])[0]
                    top1_hit += int(best == q["image_id"])

    # CSV: repr로 써서 float64 손실 없이 B에게 전달
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature_type", "resolution", "query_id", "distortion", "reference_id", "mse"])
        for ft, res, qid, dist, rid, s in rows:
            w.writerow([ft, res, qid, dist, rid, repr(s)])

    dist_order = [d for d in distortions.DISTORTION_NAMES if d in dists_seen]
    if not args.no_figure and query_ids_seen:
        save_figure(sorted(query_ids_seen)[:5], images_dir, args.figure)
        if len(dist_order) > 1:
            save_distortion_figure(sorted(query_ids_seen)[0], dist_order, images_dir, args.dist_figure)

    # 요약
    print(f"검사한 파일        : {n_files}개")
    print(f"MSE 쌍             : {len(rows)}개 → {args.out_csv}")
    if not args.no_recompute:
        print(f"재계산 일치        : {'OK' if max_recompute_diff == 0 else f'불일치 (max {max_recompute_diff:.3g})'}")
    print(f"identity 자기 MSE=0: {'OK' if self_zero_fail == 0 else f'{self_zero_fail}건 실패'}")
    if top1_total:
        print(f"Top-1 (자기 자신)  : {top1_hit}/{top1_total}")
    if not args.no_figure and query_ids_seen:
        print(f"시각화             : {args.figure}" + (f", {args.dist_figure}" if len(dist_order) > 1 else ""))

    if len(dist_order) > 1:
        combos = [(ft, res) for ft in config.FEATURE_TYPES for res in config.RESOLUTIONS]
        print("\n자기 원본과의 평균 MSE (변형별)")
        print(f"  {'distortion':<17}" + "".join(f"{ft + '_' + str(res):>12}" for ft, res in combos))
        for d in dist_order:
            vals = [np.mean(self_mse.get((d, ft, res), [np.nan])) for ft, res in combos]
            print(f"  {d:<17}" + "".join(f"{v:>12.3e}" for v in vals))

    if errors:
        print(f"\n문제 {len(errors)}건:", file=sys.stderr)
        for e in errors[:30]:
            print("  - " + e, file=sys.stderr)
        sys.exit(1)
    print("\n모든 검사 통과")


if __name__ == "__main__":
    main()
