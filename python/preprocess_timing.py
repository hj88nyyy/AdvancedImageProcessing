"""클라이언트 전처리·특징 추출 시간 측정 (계획서 STEP B-8 'Preprocessing' 항목, 팀원 B에게 전달).

    python preprocess_timing.py              # Windows
    python preprocess_timing.py --cpu 11     # Linux 서버: 한가한 코어 하나에 고정

B의 암호문 측정 방식과 같게 맞춘다.
  - 대표 이미지: HE 부분집합 10장 (splits.json)
  - 특징·해상도별로 이미지마다 3회 warm-up 후 30회 반복 → 300개 표본의 Median, P95
  - 단일 스레드: cv2.setNumThreads(1)

측정값 안정화 (2026-11-25 서버에서 같은 측정의 total 중앙값이 1.06~1.63 ms로 흔들려 추가)
  - pre-warm: 측정 전에 같은 작업을 --prewarm-sec초 동안 돌린다. 측정 시작 후 약 1초간은 CPU 속도·캐시가
    덜 올라와 1.5~2배 느렸는데, 이미지마다 3회 warm-up(수 ms)으로는 이 구간을 넘기지 못했다.
  - 순서: 반복 → 이미지 → 특징·해상도 순으로 번갈아 잰다. 조합별로 몰아서 재면 시간에 따른 변화가
    먼저 잰 조합에만 쌓여 조합 간 비교가 왜곡된다 (이전 방식에서 Pixel 16이 Edge 32보다 느리게 나옴).
  - --cpu: 한 코어에 고정해 코어 간 이동을 막고, 메모리도 그 코어의 NUMA 노드에 잡히게 한다 (Linux 전용).
    하이퍼스레딩 짝 코어까지 한가한 코어를 고른다.
  결과: 같은 측정을 반복했을 때 total 중앙값의 실행 간 차이 ±15~20% → ±2.5%

측정 구간 (1회 = 클라이언트가 Query 이미지 하나를 처리해 특징 벡터를 얻는 경로)
  preprocess : 파일 읽기 + JPEG 디코딩 + grayscale + center crop + 128×128 resize + [0, 1] 정규화
  feature    : 특징 추출 (edge는 Gaussian·Sobel·magnitude 포함) + 16/32 축소 + flatten
  total      : preprocess + feature (같은 반복 안에서 잰 값의 합)
변형 적용 시간은 실험용 Query를 합성하는 단계라 클라이언트 비용에 넣지 않는다.
warm-up 이후 파일은 OS 캐시에 있으므로 preprocess에는 디스크 지연이 거의 포함되지 않는다.

출력 (results/)
  preprocess_runtime.csv       feature_type, resolution, stage, n, median_ms, p95_ms, mean_ms, min_ms, max_ms
  preprocess_runtime_raw.csv   모든 측정값 (seq = 측정 순서)
  preprocess_runtime_env.json  측정 환경 (CPU, OS, 라이브러리 버전, 스레드 수, 고정 코어, pre-warm, 측정 순서)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import config
import dataset
from features import extract
from preprocess import preprocess_image

STAGES = ("preprocess", "feature", "total")


def cpu_name() -> str:
    """CPU 모델명. Linux의 platform.processor()는 'x86_64'만 돌려주므로 /proc/cpuinfo를 먼저 읽는다."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def read_sysfs(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="클라이언트 전처리·특징 추출 시간 측정")
    ap.add_argument("--splits", type=Path, default=config.SPLITS_PATH)
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--subset", default="he", help="측정할 이미지 (dataset.resolve_subset 형식, 기본 HE 10장)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=30)
    ap.add_argument("--prewarm-sec", type=float, default=3.0, help="측정 전에 같은 작업을 미리 돌리는 시간(초)")
    ap.add_argument("--cpu", type=int, default=None, help="이 CPU 코어 하나에 고정 (Linux 전용)")
    ap.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    args = ap.parse_args()

    if args.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            sys.exit("--cpu 는 Linux에서만 지원합니다.")
        if os.sched_getaffinity(0) != {args.cpu}:
            # 이미 import한 모듈의 메모리는 시작할 때 있던 코어의 NUMA 노드에 잡혀 있다. 고정한 상태로 프로세스를
            # 처음부터 다시 시작해 모든 메모리가 그 코어의 노드에 잡히게 한다. 고정만 하고 다시 시작하지 않았을 때는
            # 실행마다 total 중앙값이 ±15% 달랐고, 다시 시작하면 ±2.5%였다 (2소켓 서버, 2026-11-25).
            os.sched_setaffinity(0, {args.cpu})
            os.execv(sys.executable, [sys.executable, *sys.argv])
    cv2.setNumThreads(1)
    splits = dataset.load_splits(args.splits)
    images_dir = args.images_dir or Path(splits["images_dir"])
    ids = dataset.resolve_subset(splits, args.subset)
    paths = {iid: dataset.image_path(images_dir, iid) for iid in ids}
    combos = [(ft, res) for ft in config.FEATURE_TYPES for res in config.RESOLUTIONS]
    load_before = os.getloadavg() if hasattr(os, "getloadavg") else None

    sink = 0.0  # 결과를 소비해 최적화로 계산이 생략되지 않게 함

    def run_once(iid: str, ft: str, res: int) -> tuple[float, float]:
        nonlocal sink
        t0 = time.perf_counter_ns()
        img = preprocess_image(paths[iid])
        t1 = time.perf_counter_ns()
        vec = extract(img, ft, res)
        t2 = time.perf_counter_ns()
        sink += float(vec[0])
        return (t1 - t0) / 1e6, (t2 - t1) / 1e6

    # pre-warm: CPU 속도·캐시가 안정될 때까지 같은 작업을 돌린다 (기록하지 않음)
    t_end = time.perf_counter() + args.prewarm_sec
    while time.perf_counter() < t_end:
        for iid in ids:
            for ft, res in combos:
                run_once(iid, ft, res)

    # 반복 → 이미지 → 특징·해상도 순으로 번갈아 측정. 각 (조합, 이미지)는 warm-up 후 repeat회 기록된다
    raw: list[tuple] = []
    seq = 0
    for rep in range(args.warmup + args.repeat):
        for iid in ids:
            for ft, res in combos:
                pre, feat = run_once(iid, ft, res)
                if rep >= args.warmup:
                    raw.append((ft, res, iid, rep - args.warmup, pre, feat, pre + feat, seq))
                    seq += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "preprocess_runtime_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature_type", "resolution", "image_id", "rep", "preprocess_ms", "feature_ms", "total_ms",
                    "seq"])
        w.writerows(sorted(raw, key=lambda r: (combos.index((r[0], r[1])), ids.index(r[2]), r[3])))

    summary = []
    for ft, res in combos:
        rows = [r for r in raw if r[0] == ft and r[1] == res]
        for k, stage in enumerate(STAGES):
            v = np.array([r[4 + k] for r in rows])
            summary.append({"feature_type": ft, "resolution": res, "stage": stage, "n": len(v),
                            "median_ms": np.median(v), "p95_ms": np.percentile(v, 95), "mean_ms": v.mean(),
                            "min_ms": v.min(), "max_ms": v.max()})
    with open(args.out_dir / "preprocess_runtime.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in s.items()})

    env = {
        "cpu": cpu_name(), "machine": platform.machine(), "logical_cpus": os.cpu_count(),
        "os": platform.platform(), "python": platform.python_version(),
        "opencv": cv2.__version__, "numpy": np.__version__, "cv2_threads": cv2.getNumThreads(),
        "images": ids, "warmup": args.warmup, "repeat": args.repeat,
        "prewarm_sec": args.prewarm_sec,
        "order": "interleaved: rep -> image -> (feature_type, resolution)",
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpufreq_governor": read_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "energy_performance_preference":
            read_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
        "load_avg_before": list(load_before) if load_before else None,
    }
    with open(args.out_dir / "preprocess_runtime_env.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)

    print(f"이미지 {len(ids)}장 × warm-up {args.warmup} + 반복 {args.repeat}, cv2 threads = {cv2.getNumThreads()}")
    print(f"  {'feature':<10}{'stage':<12}{'median ms':>11}{'p95 ms':>10}")
    for s in summary:
        print(f"  {s['feature_type'] + '_' + str(s['resolution']):<10}{s['stage']:<12}"
              f"{s['median_ms']:>11.3f}{s['p95_ms']:>10.3f}")
    print(f"→ {args.out_dir / 'preprocess_runtime.csv'}  (checksum {sink:.6f})")


if __name__ == "__main__":
    main()
