"""프로젝트 공통 설정.

모든 실험 파라미터를 한 곳에 모아 두고, manifest.json에도 그대로 기록한다.
값을 바꾸면 features/를 다시 생성해야 한다.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 경로
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FEATURES_DIR = PROJECT_ROOT / "features"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
SPLITS_PATH = DATA_DIR / "splits.json"

# ---------------------------------------------------------------------------
# 데이터 선정 (계획서 3.2)
# ---------------------------------------------------------------------------
SEED = 2026
N_DEV = 20            # Training Set에서 선정
N_EVAL = 100          # Test Set에서 선정
N_HE = 10             # 평가용 100장 중 동형암호 실험용
N_DEV_INITIAL = 5     # 초기 개발(파이프라인 연동)용

# ---------------------------------------------------------------------------
# 전처리 (계획서 STEP A-2)
# ---------------------------------------------------------------------------
BASE_SIZE = 128
# 계획서에 128×128 리사이즈 보간법이 명시되어 있지 않아 INTER_AREA로 고정한다.
BASE_RESIZE_INTERP = "INTER_AREA"

# ---------------------------------------------------------------------------
# 특징 (계획서 STEP A-3)
# ---------------------------------------------------------------------------
RESOLUTIONS = (16, 32)
FEATURE_TYPES = ("pixel", "edge")
FEATURE_RESIZE_INTERP = "INTER_AREA"

EDGE_GAUSSIAN_KSIZE = 3
EDGE_GAUSSIAN_SIGMA = 0.8
EDGE_SOBEL_KSIZE = 3
EDGE_BORDER = "BORDER_REFLECT_101"
# 입력이 [0, 1]일 때 3×3 Sobel의 |Gx|, |Gy| 최댓값은 4 → magnitude 상계 4√2
EDGE_NORM_DENOM_EXPR = "4*sqrt(2)"


def as_dict() -> dict:
    """manifest.json에 기록할 설정값."""
    return {
        "seed": SEED,
        "base_size": BASE_SIZE,
        "base_resize_interp": BASE_RESIZE_INTERP,
        "resolutions": list(RESOLUTIONS),
        "feature_types": list(FEATURE_TYPES),
        "feature_resize_interp": FEATURE_RESIZE_INTERP,
        "edge": {
            "gaussian_ksize": EDGE_GAUSSIAN_KSIZE,
            "gaussian_sigma": EDGE_GAUSSIAN_SIGMA,
            "sobel_ksize": EDGE_SOBEL_KSIZE,
            "sobel_ddepth": "CV_64F",
            "sobel_scale": 1,
            "sobel_delta": 0,
            "border": EDGE_BORDER,
            "normalization": f"sqrt(Gx^2+Gy^2) / ({EDGE_NORM_DENOM_EXPR})",
        },
        "value_range": [0.0, 1.0],
        "flatten_order": "row-major",
        "dtype": "float64",
    }
