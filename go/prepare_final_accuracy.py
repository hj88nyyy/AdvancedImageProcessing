import argparse
import random
import re
from pathlib import Path


FEATURES = ("pixel_16", "edge_16", "pixel_32", "edge_32")
DISTORTIONS = {
    "identity", "brightness_plus", "brightness_minus", "noise_002", "noise_005",
    "blur_2", "blur_4", "shift_4", "shift_8", "rotation_5",
}
SEED = 2026


def find_test_images(project, override):
    if override is not None:
        return (project / override).resolve()

    data = project / "data"
    standard = data / "BSR" / "BSDS500" / "data" / "images" / "test"
    if standard.is_dir():
        return standard

    candidates = sorted(path for path in data.rglob("images/test") if path.is_dir())
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        print("발견한 test 폴더: " + ", ".join(str(path) for path in candidates))
    raise SystemExit("BSDS500 test 이미지 폴더를 확인해 --test-images에 지정하세요.")


def read_feature_names(folder):
    if not folder.is_dir():
        raise SystemExit(f"특징 폴더가 없습니다: {folder}")

    grouped = {}
    for path in sorted(folder.glob("*.json")):
        match = re.fullmatch(r"([0-9]+)__(.+)", path.stem)
        if match is None:
            raise SystemExit(f"이미지ID__변형.json 파일명 확인 필요: {path}")
        image_id, condition = match.groups()
        grouped.setdefault(image_id, set()).add(condition)
    return grouped


def verify_feature_folders(project, test_ids):
    expected_queries = None
    expected_references = None
    for feature in FEATURES:
        queries = read_feature_names(project / "features" / "query" / feature)
        references = read_feature_names(project / "features" / "reference" / feature)
        eval_ids = set(queries) & test_ids
        ref_ids = set(references)
        print(f"{feature}: test 쿼리 원본 {len(eval_ids)}장, 기준 {len(ref_ids)}장", flush=True)

        if len(eval_ids) != 100 or len(ref_ids) != 120:
            raise SystemExit(f"{feature}: 평가용 원본 100장과 기준 원본 120장이 필요합니다.")
        if eval_ids != ref_ids & test_ids:
            raise SystemExit(f"{feature}: 평가용 쿼리 원본과 test 기준 원본의 ID가 다릅니다.")
        for image_id, conditions in references.items():
            if conditions != {"identity"}:
                raise SystemExit(f"{feature}: 기준 {image_id}에는 identity 파일 한 개가 필요합니다.")
        for image_id in sorted(eval_ids):
            conditions = queries[image_id]
            if conditions != DISTORTIONS:
                missing = ", ".join(sorted(DISTORTIONS - conditions)) or "없음"
                extra = ", ".join(sorted(conditions - DISTORTIONS)) or "없음"
                raise SystemExit(f"{feature}/{image_id}: 누락 변형 {missing}, 추가 변형 {extra}")
        if expected_queries is not None and (expected_queries != eval_ids or expected_references != ref_ids):
            raise SystemExit(f"{feature}: 다른 특징 설정과 쿼리 또는 기준 ID 집합이 다릅니다.")
        expected_queries, expected_references = eval_ids, ref_ids
    return expected_queries


def save_selection(project, eval_ids):
    output = project / "results" / "he_eval_ids.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = sorted(random.Random(SEED).sample(sorted(eval_ids), 10))
    try:
        with output.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(selected) + "\n")
    except FileExistsError:
        selected = output.read_text(encoding="utf-8").split()
        if len(selected) != 10 or len(set(selected)) != 10 or not set(selected) <= eval_ids:
            raise SystemExit(f"기존 목록의 평가용 원본 ID 10개를 확인하세요: {output}")
        print(f"기존 평가 목록 사용: {output}")
    else:
        print(f"평가 목록 저장 (seed={SEED}): {output}")
    print("선택된 원본 ID: " + ", ".join(selected))
    print("비교 예정: 4 특징 × 100 쿼리 × 120 기준 = 48,000건")


def main():
    parser = argparse.ArgumentParser(description="CKKS 최종 실험 데이터 확인 및 원본 10장 선택")
    parser.add_argument("--project-root", type=Path, default=Path(".."))
    parser.add_argument("--test-images", type=Path, help="BSDS500 test 폴더 경로 (프로젝트 기준 또는 절대 경로)")
    args = parser.parse_args()

    project = args.project_root.resolve()
    test_folder = find_test_images(project, args.test_images)
    test_ids = {
        path.stem for path in test_folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    } if test_folder.is_dir() else set()
    if len(test_ids) != 200:
        raise SystemExit(f"BSDS500 test 이미지 200장을 확인하세요 (현재 {len(test_ids)}장): {test_folder}")

    eval_ids = verify_feature_folders(project, test_ids)
    save_selection(project, eval_ids)


if __name__ == "__main__":
    main()
