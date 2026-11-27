"""평문 실험 통계 분석 및 그래프 (계획서 STEP A-7).

    python analysis.py

입력: results/plaintext_retrieval.csv (plaintext_experiment.py 출력), data/splits.json,
      BSDS500 이미지 (실패 사례 그림에만 필요. 없으면 그 그림만 건너뜀)

통계 원칙 (계획서 A-7: 동일 원본에서 파생된 점수를 모두 독립 표본으로 취급하지 않는다)
  - 표본 단위는 평가 원본 100장이다. 변형 하나당 원본마다 Query가 1개이므로 변형별 값은 원본 간에 독립이다.
  - 변형별 Top-1          : Wilson 95% 구간 (n = 원본 100)
  - 여러 변형을 묶은 값(all): 원본 단위 cluster bootstrap 95% 구간 (원본을 복원 추출, 원본의 10개 Query를 통째로 사용)
  - 변형별 평균 MSE       : 원본 단위 bootstrap 95% 구간
  - 특징·해상도 간 비교는 같은 Query끼리 짝지어 비교한다.
      변형별 — exact McNemar (결과가 엇갈린 Query만 사용), all — 원본 단위 paired bootstrap
    여러 비교를 동시에 하므로 p-value는 다중비교 보정 전 값이다.
  - Pixel과 Edge는 MSE 척도가 달라 절대 MSE로 우열을 정하지 않는다.
    대신 Top-1, 정답 순위, ratio = 정답 MSE / 가장 가까운 오답 MSE (1 미만이면 검색 성공)를 쓴다.

출력 (results/)
  analysis_genuine_mse.csv     변형별 정답 MSE 평균·표준편차·사분위·95% 구간, ratio 중앙값
  analysis_top1.csv            특징×해상도×변형별 Top-1, 95% 구간, 정답 순위
  analysis_top1_paired.csv     Pixel vs Edge, 16 vs 32 짝지은 비교
  analysis_rank_stability.csv  1·2위 점수 차가 2ε 이하인 Query 수 (CKKS 최대 오차 ε에서 순위가 뒤바뀔 수 있음)
  analysis_failures.csv        검색 실패 Query 전체
  figures/fig_mse_boxplot.png    변형별 정답 MSE 분포와 '가장 가까운 다른 이미지'의 MSE
  figures/fig_mse_strength.png   변형 강도에 따른 MSE와 ratio 변화
  figures/fig_top1_accuracy.png  특징·해상도·변형별 Top-1
  figures/fig_failure_cases.png  검색 실패 사례
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
import dataset
import distortions

COMBOS = [(ft, res) for ft in config.FEATURE_TYPES for res in config.RESOLUTIONS]
DIST_ORDER = list(distortions.DISTORTION_NAMES)
STRENGTH_FAMILIES = [  # (제목, x축 이름, [(변형, 강도)])
    ("Gaussian noise", "noise sigma", [("identity", 0.0), ("noise_002", 0.02), ("noise_005", 0.05)]),
    ("Gaussian blur", "blur sigma (px)", [("identity", 0.0), ("blur_2", 2.0), ("blur_4", 4.0)]),
    ("Horizontal shift", "shift (px)", [("identity", 0.0), ("shift_4", 4.0), ("shift_8", 8.0)]),
]
# CKKS 최대 절대 오차 후보 ε. 1·2위 차이가 2ε 이하이면 암호문에서 순위가 뒤바뀔 수 있다 (계획서 목표 ε = 1e-4)
CKKS_EPS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
LOG_FLOOR = 1e-10

# ---------------------------------------------------------------------------
# 그래프 스타일: 밝은 배경, 얇은 마크, 옅은 격자. 범주 색은 고정 순서 4개 + 시리즈마다 다른 마커
# ---------------------------------------------------------------------------
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLORS = {("pixel", 16): "#2a78d6", ("pixel", 32): "#eb6834", ("edge", 16): "#1baf7a", ("edge", 32): "#eda100"}
MARKERS = {("pixel", 16): "o", ("pixel", 32): "s", ("edge", 16): "^", ("edge", 32): "D"}


def combo_label(ft: str, res: int) -> str:
    return f"{ft.capitalize()} {res}x{res}"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "legend.frameon": False, "lines.linewidth": 2.0,
    })
    return plt


# ---------------------------------------------------------------------------
# 통계 도구
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int, stat=np.mean) -> tuple[float, float]:
    """x의 첫 축(원본)을 복원 추출해 stat의 95% percentile 구간."""
    x = np.asarray(x, dtype=np.float64)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = stat(x[idx], axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar_exact(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pivot(df: pd.DataFrame, ft: str, res: int, value: str) -> pd.DataFrame:
    """원본(query_id) × 변형 표."""
    sub = df[(df.feature_type == ft) & (df.resolution == res)]
    tab = sub.pivot(index="query_id", columns="distortion", values=value)
    return tab[[d for d in DIST_ORDER if d in tab.columns]]


# ---------------------------------------------------------------------------
# 표
# ---------------------------------------------------------------------------
def table_genuine_mse(df, rng, n_boot) -> pd.DataFrame:
    rows = []
    for ft, res in COMBOS:
        g, ratio = pivot(df, ft, res, "genuine_mse"), pivot(df, ft, res, "ratio")
        for d in g.columns:
            x, r = g[d].to_numpy(), ratio[d].to_numpy()
            lo, hi = bootstrap_ci(x, rng, n_boot)
            rlo, rhi = bootstrap_ci(r, rng, n_boot, stat=np.median)
            rows.append({"feature_type": ft, "resolution": res, "distortion": d, "n_originals": len(x),
                         "mean": x.mean(), "std": x.std(ddof=1), "mean_ci_low": lo, "mean_ci_high": hi,
                         "median": np.median(x), "q25": np.percentile(x, 25), "q75": np.percentile(x, 75),
                         "min": x.min(), "max": x.max(),
                         "ratio_median": np.median(r), "ratio_ci_low": rlo, "ratio_ci_high": rhi})
    return pd.DataFrame(rows)


def table_top1(df, rng, n_boot) -> pd.DataFrame:
    rows = []
    for ft, res in COMBOS:
        c, rank = pivot(df, ft, res, "correct"), pivot(df, ft, res, "true_rank")
        for d in c.columns:
            x = c[d].to_numpy().astype(int)
            lo, hi = wilson(int(x.sum()), len(x))
            rows.append({"feature_type": ft, "resolution": res, "distortion": d,
                         "n_queries": len(x), "n_originals": len(x), "n_correct": int(x.sum()),
                         "top1": x.mean(), "ci_low": lo, "ci_high": hi, "ci_method": "wilson",
                         "mean_true_rank": rank[d].mean(), "max_true_rank": int(rank[d].max())})
        per_orig = c.to_numpy().mean(axis=1)  # 원본별 10개 변형 평균 = cluster
        lo, hi = bootstrap_ci(per_orig, rng, n_boot)
        rows.append({"feature_type": ft, "resolution": res, "distortion": "all",
                     "n_queries": int(c.size), "n_originals": len(c), "n_correct": int(c.to_numpy().sum()),
                     "top1": per_orig.mean(), "ci_low": lo, "ci_high": hi, "ci_method": "cluster_bootstrap",
                     "mean_true_rank": rank.to_numpy().mean(), "max_true_rank": int(rank.to_numpy().max())})
    return pd.DataFrame(rows)


def table_paired(df, rng, n_boot) -> pd.DataFrame:
    pairs = [(("pixel", 16), ("edge", 16)), (("pixel", 32), ("edge", 32)),
             (("pixel", 16), ("pixel", 32)), (("edge", 16), ("edge", 32))]
    rows = []
    for a, b in pairs:
        ca, cb = pivot(df, *a, "correct"), pivot(df, *b, "correct")
        cb = cb.loc[ca.index, ca.columns]  # 같은 Query끼리 정렬
        name = f"{a[0]}_{a[1]} vs {b[0]}_{b[1]}"
        for d in list(ca.columns) + ["all"]:
            xa = (ca.to_numpy() if d == "all" else ca[[d]].to_numpy()).astype(int)
            xb = (cb.to_numpy() if d == "all" else cb[[d]].to_numpy()).astype(int)
            n10 = int(((xa == 1) & (xb == 0)).sum())
            n01 = int(((xa == 0) & (xb == 1)).sum())
            diff = xa.mean(axis=1) - xb.mean(axis=1)  # 원본별 차이
            if d == "all":
                lo, hi = bootstrap_ci(diff, rng, n_boot)
                p, method = float("nan"), "paired_cluster_bootstrap"
            else:
                lo, hi = bootstrap_ci(diff, rng, n_boot)
                p, method = mcnemar_exact(n10, n01), "exact_mcnemar"
            rows.append({"comparison": name, "distortion": d, "top1_a": xa.mean(), "top1_b": xb.mean(),
                         "diff_a_minus_b": diff.mean(), "diff_ci_low": lo, "diff_ci_high": hi,
                         "a_only_correct": n10, "b_only_correct": n01, "p_value": p, "test": method})
    return pd.DataFrame(rows)


def table_rank_stability(df) -> pd.DataFrame:
    rows = []
    for ft, res in COMBOS:
        sub = df[(df.feature_type == ft) & (df.resolution == res)]
        for subset, s in (("all", sub), ("he", sub[sub.is_he == 1])):
            for eps in CKKS_EPS:
                unstable = s.top12_gap <= 2 * eps
                rows.append({"feature_type": ft, "resolution": res, "subset": subset, "ckks_eps": eps,
                             "threshold_2eps": 2 * eps, "n_queries": len(s), "n_unstable": int(unstable.sum()),
                             "frac_unstable": float(unstable.mean()),
                             "min_top12_gap": float(s.top12_gap.min())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def fig_boxplot(df, out: Path) -> None:
    plt = setup_matplotlib()
    dists = [d for d in DIST_ORDER if d != "identity"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey=True)
    for ax, (ft, res) in zip(axes.flat, COMBOS):
        g = pivot(df, ft, res, "genuine_mse")
        nearest = pivot(df, ft, res, "best_impostor_mse")["identity"].to_numpy()
        data = [np.maximum(g[d].to_numpy(), LOG_FLOOR) for d in dists] + [nearest]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                        medianprops={"color": INK, "linewidth": 1.4},
                        whiskerprops={"color": INK2, "linewidth": 0.9}, capprops={"color": INK2, "linewidth": 0.9},
                        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": MUTED,
                                    "markeredgecolor": "none", "alpha": 0.6})
        for i, box in enumerate(bp["boxes"]):
            color = MUTED if i == len(dists) else COLORS[(ft, res)]
            box.set_facecolor(color + "33")
            box.set_edgecolor(color)
            box.set_linewidth(1.2)
        ax.set_yscale("log")
        ax.set_ylim(LOG_FLOOR / 3, 1)
        ax.set_xticks(range(1, len(data) + 1))
        ax.set_xticklabels(dists + ["nearest other\nimage"], rotation=40, ha="right")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_title(f"{combo_label(ft, res)}  (d={res * res})", loc="left")
        ax.axvline(len(dists) + 0.5, color=AXIS, linewidth=0.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("MSE to own original")
    fig.suptitle("Genuine MSE per distortion (100 originals) vs MSE between each original and its nearest other reference",
                 fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.005, f"Identity omitted (MSE = 0). Values below {LOG_FLOOR:.0e} are drawn at the floor: "
             "edge features are exactly brightness-invariant unless pixels clip, leaving ~1e-34 rounding residue.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_strength(df, rng, n_boot, out: Path) -> None:
    plt = setup_matplotlib()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.6))
    row_specs = [("pixel", "genuine_mse", "Pixel: mean MSE"),
                 ("edge", "genuine_mse", "Edge: mean MSE"),
                 (None, "ratio", "Median ratio\n(genuine / nearest impostor)")]
    for r, (ft_only, value, ylabel) in enumerate(row_specs):
        for c, (title, xlabel, levels) in enumerate(STRENGTH_FAMILIES):
            ax = axes[r, c]
            xs = [lv for _, lv in levels]
            for ft, res in COMBOS:
                if ft_only and ft != ft_only:
                    continue
                tab = pivot(df, ft, res, value)
                stat = np.median if value == "ratio" else np.mean
                ys, lo, hi = [], [], []
                for d, _ in levels:
                    x = tab[d].to_numpy()
                    ys.append(stat(x))
                    a, b = bootstrap_ci(x, rng, n_boot, stat=stat)
                    lo.append(a); hi.append(b)
                color = COLORS[(ft, res)]
                ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
                ax.plot(xs, ys, color=color, marker=MARKERS[(ft, res)], markersize=5.5,
                        markeredgecolor=SURFACE, markeredgewidth=1.0)
            if value == "ratio":
                ax.axhline(1.0, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
                ax.text(xs[-1], 1.0, "retrieval fails above 1 ", ha="right", va="bottom", fontsize=7.5, color=INK2)
            ax.set_xticks(xs)
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
            if r == 0:
                ax.set_title(title, loc="left")
            if r == 2:
                ax.set_xlabel(xlabel)
            if c == 0:
                ax.set_ylabel(ylabel)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    handles = [Line2D([], [], color=COLORS[k], marker=MARKERS[k], markersize=5.5, label=combo_label(*k)) for k in COMBOS]
    fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=8.5, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("Effect of distortion strength (0 = identity); bands = 95% bootstrap CI over 100 originals",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_top1(top1: pd.DataFrame, out: Path) -> None:
    plt = setup_matplotlib()
    groups = DIST_ORDER + ["all"]
    offsets = np.linspace(-0.27, 0.27, len(COMBOS))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (off, (ft, res)) in enumerate(zip(offsets, COMBOS)):
        sub = top1[(top1.feature_type == ft) & (top1.resolution == res)].set_index("distortion").loc[groups]
        x = np.arange(len(groups)) + off
        y = sub.top1.to_numpy()
        err = np.vstack([y - sub.ci_low.to_numpy(), sub.ci_high.to_numpy() - y])
        color = COLORS[(ft, res)]
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=color, elinewidth=1.0, capsize=0, alpha=0.8)
        ax.plot(x, y, linestyle="none", marker=MARKERS[(ft, res)], markersize=6, color=color,
                markeredgecolor=SURFACE, markeredgewidth=1.0, label=combo_label(ft, res))
        # 'all' 묶음에만 값 표시. 이웃 점의 라벨과 겹치지 않도록 위·아래를 번갈아 둔다
        ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(0, 9 if i % 2 == 0 else -16),
                    textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
    ax.axvline(len(groups) - 1.5, color=AXIS, linewidth=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("Top-1 retrieval accuracy")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
    ax.set_title("Top-1 accuracy (1,000 queries vs 120 references). Per distortion: Wilson 95% CI, n = 100; "
                 "'all': cluster bootstrap over originals", loc="left", fontsize=9, pad=26)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def pick_failures(df: pd.DataFrame, per_combo: int = 2) -> pd.DataFrame:
    picked = []
    for ft, res in COMBOS:
        f = df[(df.feature_type == ft) & (df.resolution == res) & (df.correct == 0)].sort_values("ratio", ascending=False)
        seen = set()
        for _, row in f.iterrows():
            if row.distortion in seen:
                continue
            picked.append(row)
            seen.add(row.distortion)
            if len(seen) == per_combo:
                break
    return pd.DataFrame(picked)


def fig_failures(df, images_dir: Path, out: Path) -> bool:
    from features import extract_all
    from preprocess import preprocess_image
    plt = setup_matplotlib()
    cases = pick_failures(df)
    if cases.empty:
        return False
    cols = ["Query (distorted)", "Query feature", "Retrieved (wrong)", "Its feature", "True original", "Its feature"]
    fig, axes = plt.subplots(len(cases), len(cols), figsize=(1.75 * len(cols), 1.95 * len(cases)), squeeze=False)
    cache: dict[str, np.ndarray] = {}

    def base(iid: str) -> np.ndarray:
        if iid not in cache:
            cache[iid] = preprocess_image(dataset.image_path(images_dir, iid))
        return cache[iid]

    for r, (_, case) in enumerate(cases.iterrows()):
        ft, res = case.feature_type, int(case.resolution)
        q_img = distortions.apply(case.distortion, base(case.query_id), case.query_id)
        w_img, t_img = base(str(case.top1_id)), base(case.query_id)
        feats = [extract_all(im, feature_types=(ft,), resolutions=(res,))[(ft, res)].reshape(res, res)
                 for im in (q_img, w_img, t_img)]
        fmax = 1.0 if ft == "pixel" else max(float(max(f.max() for f in feats)), 1e-12)
        panels = [(q_img, 1.0, ""), (feats[0], fmax, ""),
                  (w_img, 1.0, f"{case.top1_id}"), (feats[1], fmax, f"MSE {case.top1_mse:.2e}"),
                  (t_img, 1.0, f"{case.query_id}"), (feats[2], fmax, f"MSE {case.genuine_mse:.2e}")]
        for c, (arr, vmax, xlabel) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlabel(xlabel, fontsize=7.5, labelpad=2)
            if r == 0:
                ax.set_title(cols[c], fontsize=8.5)
        axes[r][0].set_ylabel(f"{combo_label(ft, res)}\n{case.query_id} · {case.distortion}\nrank {int(case.true_rank)}",
                              fontsize=7.5)
    fig.suptitle("Retrieval failures (most severe per feature/resolution; edge panels scaled to the row max)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="평문 실험 통계 분석 및 그래프")
    ap.add_argument("--retrieval", type=Path, default=config.RESULTS_DIR / "plaintext_retrieval.csv")
    ap.add_argument("--splits", type=Path, default=config.SPLITS_PATH)
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    if not args.retrieval.exists():
        sys.exit(f"{args.retrieval} 가 없습니다. plaintext_experiment.py를 먼저 실행하세요.")
    df = pd.read_csv(args.retrieval, dtype={"query_id": str, "top1_id": str, "top2_id": str,
                                            "best_impostor_id": str})
    n_orig = df.query_id.nunique()
    rng = np.random.default_rng(config.SEED)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    genuine = table_genuine_mse(df, rng, args.n_boot)
    top1 = table_top1(df, rng, args.n_boot)
    paired = table_paired(df, rng, args.n_boot)
    stability = table_rank_stability(df)
    failures = df[df.correct == 0].sort_values(["feature_type", "resolution", "distortion", "ratio"],
                                               ascending=[True, True, True, False])

    genuine.to_csv(args.out_dir / "analysis_genuine_mse.csv", index=False)
    top1.to_csv(args.out_dir / "analysis_top1.csv", index=False)
    paired.to_csv(args.out_dir / "analysis_top1_paired.csv", index=False)
    stability.to_csv(args.out_dir / "analysis_rank_stability.csv", index=False)
    failures.to_csv(args.out_dir / "analysis_failures.csv", index=False)

    if not args.no_figure:
        fig_boxplot(df, fig_dir / "fig_mse_boxplot.png")
        fig_strength(df, rng, args.n_boot, fig_dir / "fig_mse_strength.png")
        fig_top1(top1, fig_dir / "fig_top1_accuracy.png")
        splits = dataset.load_splits(args.splits)
        images_dir = args.images_dir or Path(splits["images_dir"])
        if images_dir.is_dir():
            fig_failures(df, images_dir, fig_dir / "fig_failure_cases.png")
        else:
            print(f"[건너뜀] 실패 사례 그림: 이미지 폴더 {images_dir} 가 없습니다", file=sys.stderr)

    # ---- 요약 ----
    print(f"평가 원본 {n_orig}장, Query {len(df) // len(COMBOS):,}개 × 특징·해상도 {len(COMBOS)}종\n")
    t = top1.pivot_table(index="distortion", columns=["feature_type", "resolution"], values="top1")
    t = t.loc[DIST_ORDER + ["all"], [c for c in COMBOS]]
    print("Top-1 accuracy")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nTop-1 all, 95% cluster bootstrap CI")
    for _, r in top1[top1.distortion == "all"].iterrows():
        print(f"  {r.feature_type}_{r.resolution:<3}: {r.top1:.3f}  [{r.ci_low:.3f}, {r.ci_high:.3f}]")
    print("\n짝지은 비교 (all, 원본 단위 paired bootstrap)")
    for _, r in paired[paired.distortion == "all"].iterrows():
        print(f"  {r.comparison:<22}: diff {r.diff_a_minus_b:+.3f}  [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}]")
    st = stability[(stability.subset == "he") & (stability.ckks_eps == 1e-4)]
    print("\nHE 부분집합에서 CKKS 오차 ε=1e-4 가정 시 1·2위가 뒤바뀔 수 있는 Query (top12_gap ≤ 2e-4)")
    for _, r in st.iterrows():
        print(f"  {r.feature_type}_{r.resolution:<3}: {r.n_unstable}/{r.n_queries}  (min gap {r.min_top12_gap:.2e})")
    print(f"\n검색 실패 {len(failures)}건 → {args.out_dir / 'analysis_failures.csv'}")
    print(f"표 → {args.out_dir}\\analysis_*.csv" + ("" if args.no_figure else f",  그림 → {fig_dir}\\fig_*.png"))


if __name__ == "__main__":
    main()
