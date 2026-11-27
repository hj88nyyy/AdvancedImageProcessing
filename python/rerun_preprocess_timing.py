import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


FEATURES = (("pixel", "16"), ("edge", "16"), ("pixel", "32"), ("edge", "32"))
REPEATS = 30
WARMUP = 3


def image_ids(values):
    if not isinstance(values, list) or len(values) != 10:
        return None
    if any(type(value) not in (int, str) for value in values):
        return None
    ids = [str(value).strip() for value in values]
    if len(set(ids)) != 10 or any(not (value.isascii() and value.isdigit()) for value in ids):
        return None
    return ids


def json_fields(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, child
            yield from json_fields(child)
    elif isinstance(value, list):
        for child in value:
            yield from json_fields(child)


def set_he_ids(splits, manifest, b_ids):
    a_ids = image_ids(manifest.get("he_ids"))
    if a_ids is None:
        raise SystemExit("features/manifest.json의 he_ids 10개를 확인하세요.")

    fields = [(key, values) for key, values in json_fields(splits) if image_ids(values) is not None]
    known_ids = (set(a_ids), set(b_ids))
    matches = [
        values for key, values in fields
        if key in {"he", "he_ids"} and set(image_ids(values)) in known_ids
    ]
    if not matches:
        exact = [values for _, values in fields if set(image_ids(values)) in known_ids]
        if len(exact) == 1:
            matches = exact
    if not matches:
        raise SystemExit("data/splits.json에서 A 또는 B의 HE 목록과 일치하는 필드를 찾지 못했습니다.")

    for values in matches:
        if all(type(value) is int for value in values):
            values[:] = [int(value) for value in b_ids]
        else:
            values[:] = b_ids


def find_images_dir(project, override, b_ids):
    if override is not None:
        candidates = [(project / override).resolve()]
    else:
        candidates = sorted({path.parent for path in (project / "data").rglob("images/test") if path.is_dir()})

    matching = []
    for images in candidates:
        test = images / "test"
        if not test.is_dir():
            continue
        raw_ids = {
            path.stem for path in test.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        if set(b_ids) <= raw_ids:
            matching.append(images)

    if len(matching) == 1:
        return matching[0]
    raise SystemExit("B의 test 원본 10장이 들어 있는 BSDS500 images 폴더를 --images-dir로 지정하세요.")


def verify_measurements(path, b_ids):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        actual = Counter((row["feature_type"], row["resolution"], row["image_id"]) for row in rows)
    expected = Counter({(kind, size, image_id): REPEATS for kind, size in FEATURES for image_id in b_ids})
    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        raise SystemExit(f"측정 범위 확인 필요: 누락 {sum(missing.values())}행, 초과 {sum(extra.values())}행 ({path})")
    return sum(actual.values())


def main():
    parser = argparse.ArgumentParser(description="A의 전처리 시간 측정을 B의 HE 원본 10장으로 재실행")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--images-dir", type=Path, help="BSDS500의 images 폴더")
    args = parser.parse_args()

    project = Path.cwd()
    script = project / "python" / "preprocess_timing.py"
    if not script.is_file():
        raise SystemExit("PrivateImageSimilarity 프로젝트 루트에서 실행하세요.")
    if hasattr(os, "sched_getaffinity") and args.cpu not in os.sched_getaffinity(0):
        raise SystemExit(f"현재 서버 세션에서 cpu{args.cpu}를 사용할 수 없습니다.")

    results = project / "results"
    b_ids = image_ids((results / "he_eval_ids.txt").read_text(encoding="utf-8-sig").splitlines())
    if b_ids is None:
        raise SystemExit("results/he_eval_ids.txt에서 중복 없는 숫자 ID 10개를 확인하세요.")
    splits = json.loads((project / "data" / "splits.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((project / "features" / "manifest.json").read_text(encoding="utf-8-sig"))
    set_he_ids(splits, manifest, b_ids)
    images = find_images_dir(project, args.images_dir, b_ids)

    out = Path(tempfile.mkdtemp(prefix="preprocess_runtime_he_eval.", dir=results))
    run_splits = out / "splits_he_eval.json"
    run_splits.write_text(json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"cpu{args.cpu}, B 원본 ID {', '.join(b_ids)}", flush=True)
    print(f"결과 폴더: {out.relative_to(project)}", flush=True)
    subprocess.run([
        sys.executable, str(script),
        "--splits", str(run_splits), "--images-dir", str(images), "--subset", "he",
        "--warmup", str(WARMUP), "--repeat", str(REPEATS), "--prewarm-sec", "3",
        "--cpu", str(args.cpu), "--out-dir", str(out),
    ], cwd=project, check=True)

    count = verify_measurements(out / "preprocess_runtime_raw.csv", b_ids)
    print(f"검증 완료: B 원본 10장, 특징별 300행, 총 {count}행")
    print(f"요약 CSV: {(out / 'preprocess_runtime.csv').relative_to(project)}")


if __name__ == "__main__":
    main()
