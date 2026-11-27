"""평문 MSE 검색 실험 (계획서 STEP A-6).

    python plaintext_experiment.py

입력: features/ (generate_features.py 전체 실험 출력), data/splits.json
처리: 특징·해상도 조합마다 모든 Query × 모든 Reference의 MSE를 계산하고,
      MSE가 가장 작은 Reference를 검색 결과(Top-1)로 선정한다.

MSE(x, y) = (1/d) Σ (x_i − y_i)²
  - ‖x‖² + ‖y‖² − 2x·y 전개식은 쓰지 않는다. 동일 이미지의 MSE가 정확히 0이 되지 않고
    (상쇄 오차 ~1e-17), 팀원 B의 Go/CKKS 교차검증 기준값이 흔들리기 때문이다.
  - 차이를 직접 계산하고, 메모리를 위해 Query를 묶음 단위로 나눠 처리한다.

출력 (results/)
  plaintext_results.csv     모든 (Query, Reference) 쌍의 MSE                 전체 실험 480,000행
  plaintext_results_he.csv  위 파일에서 HE 부분집합 Query만 (B의 RQ1 기준값)  48,000행
  plaintext_retrieval.csv   Query별 검색 결과 요약                           4,000행

plaintext_retrieval.csv 열
  genuine_mse              실제 원본 Reference와의 MSE
  best_impostor_id / _mse  실제 원본을 제외한 가장 가까운 Reference
  top1_id/_mse, top2_id/_mse  MSE 오름차순 1·2위 Reference
  true_rank                실제 원본의 순위 (1 = 정답). 동점은 불리하게 센다
  correct                  true_rank == 1  (genuine_mse < best_impostor_mse)
  margin                   best_impostor_mse − genuine_mse   (양수면 정답)
  ratio                    genuine_mse / best_impostor_mse   (1 미만이면 정답. 특징 간 척도 차이가 없는 지표)
  top12_gap                top2_mse − top1_mse  (CKKS 오차로 1·2위가 뒤바뀔 수 있는 사례 판단용)
  is_he                    HE 실험 부분집합 원본인지
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

import config
import dataset
import distortions
import feature_io

COMBOS = [(ft, res) for ft in config.FEATURE_TYPES for res in config.RESOLUTIONS]

PAIR_COLUMNS = ["feature_type", "resolution", "query_id", "distortion", "reference_id", "mse", "is_genuine"]
RETRIEVAL_COLUMNS = [
    "feature_type", "resolution", "query_id", "distortion", "is_he",
    "genuine_mse", "best_impostor_id", "best_impostor_mse",
    "top1_id", "top1_mse", "top2_id", "top2_mse",
    "true_rank", "correct", "margin", "ratio", "top12_gap",
]


# ---------------------------------------------------------------------------
# 로딩
# ---------------------------------------------------------------------------
def load_matrix(root: Path, role: str, ft: str, res: int) -> tuple[list[str], list[str], np.ndarray]:
    """(image_id 목록, distortion 목록, N×d 행렬). 순서: image_id, 계획서의 변형 순서."""
    recs, errors = [], []
    for rec in feature_io.iter_vectors(root, role, ft, res):
        errs = feature_io.validate_record(rec, role, ft, res)
        if errs:
            errors.extend(errs)
        else:
            recs.append(rec)
    if errors:
        print("\n".join(errors[:20]), file=sys.stderr)
        sys.exit(f"{role}/{ft}_{res}: 검사 실패 {len(errors)}건. check_features.py로 먼저 확인하세요.")
    if not recs:
        sys.exit(f"{role}/{ft}_{res}: 특징 파일이 없습니다 ({feature_io.subdir(root, role, ft, res)})")

    order = {name: i for i, name in enumerate(distortions.DISTORTION_NAMES)}
    recs.sort(key=lambda r: (r["image_id"], order.get(r["distortion"], len(order))))
    ids = [r["image_id"] for r in recs]
    dists = [r["distortion"] for r in recs]
    mat = np.vstack([r["values"] for r in recs])
    return ids, dists, mat


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------
def pairwise_mse(Q: np.ndarray, R: np.ndarray, chunk: int = 50) -> np.ndarray:
    """모든 Query × Reference MSE (len(Q) × len(R)). 차이를 직접 제곱해 합산한다."""
    if Q.shape[1] != R.shape[1]:
        raise ValueError(f"차원 불일치: query {Q.shape[1]}, reference {R.shape[1]}")
    d = Q.shape[1]
    out = np.empty((Q.shape[0], R.shape[0]), dtype=np.float64)
    for s in range(0, Q.shape[0], chunk):
        diff = Q[s:s + chunk, None, :] - R[None, :, :]
        out[s:s + chunk] = (diff * diff).sum(axis=2) / d
    return out


def summarize_query(row: np.ndarray, true_j: int, ref_ids: list[str]) -> dict:
    """한 Query의 MSE 행(Reference 전체)에서 검색 결과 요약."""
    genuine = float(row[true_j])
    impostor = row.copy()
    impostor[true_j] = np.inf
    k = int(np.argmin(impostor))
    best_imp = float(impostor[k])
    order = np.argsort(row, kind="stable")
    t1, t2 = int(order[0]), int(order[1])
    rank = 1 + int(np.sum(impostor <= genuine))  # 동점이면 정답으로 치지 않음
    return {
        "genuine_mse": genuine,
        "best_impostor_id": ref_ids[k],
        "best_impostor_mse": best_imp,
        "top1_id": ref_ids[t1],
        "top1_mse": float(row[t1]),
        "top2_id": ref_ids[t2],
        "top2_mse": float(row[t2]),
        "true_rank": rank,
        "correct": int(rank == 1),
        "margin": best_imp - genuine,
        "ratio": genuine / best_imp if best_imp > 0 else float("inf"),
        "top12_gap": float(row[t2] - row[t1]),
    }


def fmt(v) -> str:
    """float는 repr로 저장해 float64 손실이 없게 한다."""
    return repr(float(v)) if isinstance(v, (float, np.floating)) else str(v)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="평문 MSE 검색 실험 → results/plaintext_*.csv")
    ap.add_argument("--features", type=Path, default=config.FEATURES_DIR)
    ap.add_argument("--splits", type=Path, default=config.SPLITS_PATH)
    ap.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    ap.add_argument("--chunk", type=int, default=50, help="한 번에 계산할 Query 수 (메모리 조절)")
    args = ap.parse_args()

    splits = dataset.load_splits(args.splits)
    he_set = set(splits["he"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pair_f = open(args.out_dir / "plaintext_results.csv", "w", newline="", encoding="utf-8")
    he_f = open(args.out_dir / "plaintext_results_he.csv", "w", newline="", encoding="utf-8")
    pair_w, he_w = csv.writer(pair_f), csv.writer(he_f)
    pair_w.writerow(PAIR_COLUMNS)
    he_w.writerow(PAIR_COLUMNS)

    retrieval: list[dict] = []
    query_keys_ref: list[tuple[str, str]] | None = None
    n_pairs = n_he_pairs = 0
    t_mse = 0.0

    for ft, res in COMBOS:
        ref_ids, _, R = load_matrix(args.features, "reference", ft, res)
        q_ids, q_dists, Q = load_matrix(args.features, "query", ft, res)

        # 모든 조합이 같은 Query 집합을 써야 특징·해상도 간 짝지은 비교가 가능하다
        keys = list(zip(q_ids, q_dists))
        if query_keys_ref is None:
            query_keys_ref = keys
        elif keys != query_keys_ref:
            sys.exit(f"{ft}_{res}: Query 집합이 다른 조합과 다릅니다. 특징을 다시 생성하세요.")
        ref_index = {rid: j for j, rid in enumerate(ref_ids)}
        missing = sorted(set(q_ids) - set(ref_index))
        if missing:
            sys.exit(f"{ft}_{res}: Reference DB에 없는 Query 원본 {missing[:5]}...")

        t0 = time.perf_counter()
        M = pairwise_mse(Q, R, args.chunk)
        t_mse += time.perf_counter() - t0

        for i, (qid, dist) in enumerate(keys):
            row = M[i]
            is_he = qid in he_set
            for j, rid in enumerate(ref_ids):
                rec = [ft, res, qid, dist, rid, fmt(row[j]), int(rid == qid)]
                pair_w.writerow(rec)
                if is_he:
                    he_w.writerow(rec)
            n_pairs += len(ref_ids)
            n_he_pairs += len(ref_ids) if is_he else 0
            retrieval.append({"feature_type": ft, "resolution": res, "query_id": qid,
                              "distortion": dist, "is_he": int(is_he),
                              **summarize_query(row, ref_index[qid], ref_ids)})

        print(f"{ft}_{res}: query {len(q_ids)} × reference {len(ref_ids)} (d={Q.shape[1]})")

    pair_f.close()
    he_f.close()

    with open(args.out_dir / "plaintext_retrieval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(RETRIEVAL_COLUMNS)
        for r in retrieval:
            w.writerow([fmt(r[c]) for c in RETRIEVAL_COLUMNS])

    # ---- 요약 출력 ----
    print(f"\nMSE 쌍        : {n_pairs:,}개 → {args.out_dir / 'plaintext_results.csv'}")
    print(f"HE 부분집합   : {n_he_pairs:,}개 → {args.out_dir / 'plaintext_results_he.csv'}")
    print(f"Query 요약    : {len(retrieval):,}개 → {args.out_dir / 'plaintext_retrieval.csv'}")
    print(f"MSE 계산 시간 : {t_mse:.2f} s (NumPy 벡터화, 파일 I/O 제외)")

    dist_order = [d for d in distortions.DISTORTION_NAMES if any(r["distortion"] == d for r in retrieval)]
    print("\nTop-1 Retrieval Accuracy")
    print(f"  {'distortion':<17}" + "".join(f"{ft + '_' + str(res):>10}" for ft, res in COMBOS))
    for d in dist_order + ["all"]:
        cells = []
        for ft, res in COMBOS:
            sel = [r["correct"] for r in retrieval
                   if r["feature_type"] == ft and r["resolution"] == res and (d == "all" or r["distortion"] == d)]
            cells.append(f"{np.mean(sel):>10.3f}")
        print(f"  {d:<17}" + "".join(cells))

    bad_identity = [r for r in retrieval if r["distortion"] == "identity" and r["genuine_mse"] != 0.0]
    if bad_identity:
        sys.exit(f"identity Query {len(bad_identity)}개의 자기 MSE가 0이 아닙니다.")


if __name__ == "__main__":
    main()
