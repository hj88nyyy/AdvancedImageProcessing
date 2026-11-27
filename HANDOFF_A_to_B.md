# A → B 결과 전달 (보고서·발표자료용)

작성일 2026-11-26. 경로는 모두 프로젝트 루트(`/home/paiclab/Documents/lhj/PrivateImageSimilarity/`) 기준이야.
더 자세한 설명은 `README.md`에 있어.

---

## 0. 먼저 확인할 것: HE 10장이 A와 B에서 서로 달라

| | 선정 방법 | 10장 |
|---|---|---|
| A (`features/manifest.json`의 `he_ids`) | `numpy.random.default_rng(2026)`, `dataset.py` | 181021, 187058, 207049, 257098, 335088, 372019, 48025, 49024, 69000, 80085 |
| B (`results/he_eval_ids.txt`) | `random.Random(2026)`, `go/prepare_final_accuracy.py` | 120003, 130066, 163096, 196062, 279005, 289011, 334025, 372019, 41006, 45000 |

두 목록에서 겹치는 건 372019 한 장뿐이야. B의 48,000쌍은 B 목록 기준이라서 아래 두 가지가 영향을 받아.

- `results/plaintext_results_he.csv`와 `analysis_rank_stability.csv`의 `subset=he` 행은 **A 목록 기준이야.** B 결과와 비교할 때는 이 파일 대신 `plaintext_results.csv`(전체 480,000쌍)에서 B의 10장을 골라 쓰거나, B 결과에 있는 `go_plain_mse`를 쓰면 돼.
- 기존 `results/preprocess_runtime.csv`는 A 목록 10장으로 잰 값이야. **B 목록 10장으로 cpu11에서 다시 잰 `results/preprocess_runtime_he_b_quiet.m_h8ki5n/`을 써.** 보고서 표 4에 들어간 값이야 (5번 항목 참고).

보고서에는 **B 목록(`he_eval_ids.txt`)을 HE 10장으로** 쓰면 될 것 같아.

### B 결과와 A 평문 결과 대조 (2026-11-26 확인)

- B `results/accuracy_eval/encrypted_results.csv`의 48,000쌍이 모두 A의 `plaintext_results.csv`에 있어. Go 평문 MSE(`go_plain_mse`)와 A Python MSE의 차이는 최대 1.6e-15야 (pixel_32 기준, 나머지 특징은 3.9e-16 이하). 합산 순서에서 생기는 정상 범위야.
- B 목록 10장 기준 A 평문 Top-1은 Pixel 16 0.98, Pixel 32 1.00, Edge 16 0.86, Edge 32 0.84야. B `accuracy_summary.csv`의 `plaintext_top1_accuracy`와 같아.
- Edge 32의 `top1_agreement` = 0.99에서 불일치 1건은 **372019 / blur_4**야.
  - 평문 1·2위 MSE 차이가 8.05e-8이야. 전체 4,000 Query 중 가장 작은 값이고, CKKS 최대 오차 1.21e-6보다 작아서 순위가 뒤바뀌었어 (평문 Top-1 112056 → CKKS Top-1 2092).
  - 평문에서도 오답인 Query라서 Top-1 정확도(0.84)는 바뀌지 않아.
- 측정한 CKKS 최대 오차 ε로 "1·2위 차이 < 2ε"인 Query를 세면 B 10장 중 2건이야.
  - Edge 16 334025 / blur_4: 차이 2.5e-6이고, 실제로는 뒤바뀌지 않았어.
  - Edge 32 372019 / blur_4: 위에서 말한 불일치 건이야.
  - 두 건 모두 평문에서 오답인 Query야. Pixel은 해당 Query가 없어 (최소 차이 2.3e-5 이상).

---

## 1. 최종 데이터셋 구성 → 실험 환경 설명

BSDS500(train 200 / val 100 / test 200)에서 seed 2026으로 비복원 추출했어. 선정 결과는 `data/splits.json`에 있어.

| 구분 | 출처 | 장수 | 용도 |
|---|---|---:|---|
| dev | train | 20 | Reference DB에만 포함 (Query 없는 distractor) |
| dev_initial | dev 중 | 5 | 초기 Python–Go 연동 테스트 (`features_dev/`) |
| eval | test | 100 | Query 원본이면서 Reference DB에 포함 |
| HE | eval 중 | 10 | 동형암호 실험 (0번 항목 참고) |
| **Reference DB** | dev + eval | **120** | identity만 저장 |

- Query는 eval 100장 × 변형 10종 = 특징마다 1,000개이고, 특징 4종(Pixel/Edge × 16/32)을 합치면 4,000개야.
- Reference는 특징마다 120개이고, 4종을 합치면 480개야. JSON 파일은 모두 4,480개야.
- 평문 비교 쌍은 1,000 × 120 × 4 = **480,000쌍**이야. HE 비교 쌍은 10 × 10 × 120 × 4 = **48,000쌍**이야.
- 특징 차원은 16×16 = 256, 32×32 = 1,024야.

## 2. 영상처리 방법 → 원본·변형 예시, 특징 추출 그림

**전처리**: `cv2.imread`(컬러) → `cvtColor` grayscale → 짧은 변 기준 중앙 정사각 crop (481×321 → 321×321) → 128×128 (`INTER_AREA`) → /255, float64 [0, 1]

**특징**
- Pixel: 128×128 → 16×16 / 32×32 (`INTER_AREA`) → row-major flatten
- Edge: Gaussian 3×3 (σ = 0.8) → Sobel 3×3 (CV_64F) → √(Gx² + Gy²) / (4√2) → 16×16 / 32×32 (`INTER_AREA`)
- 모든 경계 처리는 `BORDER_REFLECT_101`이야.

**변형 10종** (파라미터는 `features/manifest.json`의 `distortion_config`에도 있어)

| 이름 | 내용 |
|---|---|
| identity | 변형 없음 |
| brightness_plus / brightness_minus | 밝기 ±0.1, [0, 1] clipping |
| noise_002 / noise_005 | Gaussian noise σ = 0.02 / 0.05, seed = (2026, image_id) |
| blur_2 / blur_4 | Gaussian blur σ = 2 / 4, ksize 25 |
| shift_4 / shift_8 | 오른쪽으로 4 / 8 px 이동 (128×128 기준) |
| rotation_5 | 반시계 5°, 중심 회전, `INTER_LINEAR` |

**그림**

| 파일 | 내용 |
|---|---|
| `results/figures/eval_distortions.png` | 이미지 100007의 변형 10종. 행 순서는 영상 128 / Edge map 128 / Pixel 16 / Edge 16 → **원본·변형 예시** |
| `results/figures/eval_features.png` | 평가 이미지 5장. 열 순서는 전처리 128 / Pixel 16 / Pixel 32 / Edge map 128 / Edge 16 / Edge 32 → **Pixel·Edge 특징 추출 예시** |
| `results/figures/dev_distortions.png`, `dev_features.png` | 위와 같은 그림, 개발용 이미지 기준 |

## 3. 변형별 MSE 평균 ± 표준편차 → 변형 민감도 분석

정답 쌍(Query ↔ 자기 원본 Reference)의 MSE야. 평가 원본 100장 기준이고, 출처는 `results/analysis_genuine_mse.csv`야. 이 파일에는 중앙값, 사분위, 95% 구간, ratio(정답 MSE / 가장 가까운 오답 MSE)도 있어.

| 변형 | Pixel 16 | Pixel 32 | Edge 16 | Edge 32 |
|---|---:|---:|---:|---:|
| identity | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| brightness_plus | 9.61e-3 ± 8.12e-4 | 9.63e-3 ± 7.74e-4 | 1.29e-5 ± 2.88e-5 | 1.71e-5 ± 3.58e-5 |
| brightness_minus | 9.71e-3 ± 5.10e-4 | 9.72e-3 ± 4.91e-4 | 7.04e-6 ± 1.33e-5 | 9.15e-6 ± 1.66e-5 |
| noise_002 | 6.70e-6 ± 1.66e-6 | 2.53e-5 ± 1.65e-6 | 4.97e-6 ± 2.40e-6 | 9.89e-6 ± 2.31e-6 |
| noise_005 | 4.31e-5 ± 1.22e-5 | 1.58e-4 ± 1.16e-5 | 5.68e-5 ± 2.57e-5 | 8.54e-5 ± 2.47e-5 |
| blur_2 | 2.07e-4 ± 1.15e-4 | 1.03e-3 ± 5.68e-4 | 8.85e-4 ± 5.89e-4 | 1.14e-3 ± 7.04e-4 |
| blur_4 | 1.28e-3 ± 6.60e-4 | 3.72e-3 ± 1.97e-3 | 1.82e-3 ± 1.15e-3 | 2.28e-3 ± 1.34e-3 |
| shift_4 | 3.82e-3 ± 2.19e-3 | 9.08e-3 ± 4.74e-3 | 3.49e-4 ± 2.12e-4 | 1.22e-3 ± 7.31e-4 |
| shift_8 | 1.10e-2 ± 6.41e-3 | 1.86e-2 ± 9.88e-3 | 8.36e-4 ± 5.11e-4 | 1.89e-3 ± 1.08e-3 |
| rotation_5 | 4.61e-3 ± 2.43e-3 | 9.71e-3 ± 5.08e-3 | 3.87e-4 ± 2.11e-4 | 1.21e-3 ± 6.89e-4 |

Pixel과 Edge는 MSE 척도가 달라서 두 특징의 MSE 값을 직접 비교하면 안 돼. 두 특징을 비교할 때는 Top-1, 정답 순위, ratio를 써.

**분포 그래프 (RQ2)**
- `results/figures/fig_mse_boxplot.png`: 변형별 정답 MSE 분포와 "가장 가까운 다른 이미지와의 MSE"를 함께 그린 그림
- `results/figures/fig_mse_strength.png`: 변형 강도(noise·blur·shift)에 따른 MSE와 ratio, 95% 구간

## 4. Top-1 Accuracy → 검색 성능 비교, 특징별 장단점

평문 기준이고, 1,000 Query × 120 Reference야. 출처는 `results/analysis_top1.csv`야. 변형별 값은 Wilson 95% 구간(n = 100)을, 전체 값은 원본 단위 cluster bootstrap 구간을 쓴 거야.

| 변형 | Pixel 16 | Pixel 32 | Edge 16 | Edge 32 |
|---|---:|---:|---:|---:|
| identity | 1.00 | 1.00 | 1.00 | 1.00 |
| brightness_plus | 0.97 | 1.00 | 1.00 | 1.00 |
| brightness_minus | 0.95 | 1.00 | 1.00 | 1.00 |
| noise_002 | 1.00 | 1.00 | 1.00 | 1.00 |
| noise_005 | 1.00 | 1.00 | 1.00 | 1.00 |
| blur_2 | 1.00 | 1.00 | 0.35 | 0.43 |
| blur_4 | 1.00 | 1.00 | 0.05 | 0.05 |
| shift_4 | 1.00 | 1.00 | 1.00 | 0.99 |
| shift_8 | 1.00 | 0.98 | 0.91 | 0.65 |
| rotation_5 | 1.00 | 1.00 | 1.00 | 0.99 |
| **전체 (95% CI)** | **0.992** [0.985, 0.997] | **0.998** [0.995, 1.000] | **0.831** [0.818, 0.844] | **0.811** [0.796, 0.826] |

**특징별 장단점 요약**
- **Pixel**은 밝기 변화에 MSE ≈ 0.01로 크게 반응해. 그래도 대부분 다른 이미지와의 거리보다 작아서, 16×16에서만 8건 실패했어 (구도가 비슷한 16068 ↔ 108004 등).
- **Edge**는 밝기에 거의 불변이지만 blur에 매우 약해. blur 실패 312건 중 140건이 에지가 가장 적은 Reference 2092를 Top-1로 찾았어. blur_4에서 원본의 순위 중앙값은 41~43위야.
- **해상도**: 32×32는 Pixel에서 약간 유리해 (차이 −0.006 [−0.013, 0.000], 유의하지 않음). Edge에서는 shift_8에 더 민감해져서 (0.91 → 0.65) 오히려 불리해 (+0.020 [0.009, 0.031]). 짝지은 검정 결과는 `results/analysis_top1_paired.csv`에 있어 (McNemar, paired bootstrap).

**그림**
- `results/figures/fig_top1_accuracy.png`: Top-1과 95% 구간
- `results/figures/fig_failure_cases.png`: 실패 사례 (Query, 잘못 찾은 Reference, 실제 원본). 실패 목록 368건은 `results/analysis_failures.csv`에 있어.

## 5. 전처리·특징 추출 시간 → RQ3 전체 처리 비용

요청한 세 가지부터 답할게.

- **특징 추출 시간 포함 여부**: 포함돼. 단계별로 나눠서 쟀어.
  - `preprocess`: 파일 읽기, JPEG 디코딩, grayscale, crop, 128×128 resize, [0, 1] 정규화
  - `feature`: Pixel/Edge 특징 계산
  - `total`: 같은 반복에서 잰 `preprocess` + `feature`
  - 변형 적용은 실험용 합성이라 제외했어.
- **단위**: ms, 이미지 1장 × 특징 1종 기준이야.
- **이미지 수**: **B 목록 HE 10장**(`he_eval_ids.txt`) × 30회 = 조합마다 300회야. warm-up 3회는 제외했어.

출처는 `results/preprocess_runtime_he_b_quiet.m_h8ki5n/preprocess_runtime.csv`야. 보고서 표 4와 같은 값이야. 원시 측정값 1,200행은 같은 폴더의 `_raw.csv`, 측정 환경은 `_env.json`에 있어.

| 특징 | 전처리 Median / P95 | 특징 추출 Median / P95 | 합계 Median / P95 |
|---|---:|---:|---:|
| Pixel 16 | 0.895 / 1.035 | 0.006 / 0.008 | **0.902** / 1.042 |
| Pixel 32 | 0.887 / 1.025 | 0.007 / 0.008 | **0.894** / 1.032 |
| Edge 16 | 0.883 / 1.026 | 0.094 / 0.107 | **0.976** / 1.129 |
| Edge 32 | 0.872 / 1.023 | 0.093 / 0.106 | **0.969** / 1.128 |

**측정 조건**: 2026-11-26 09:50 UTC에 이 Linux 서버(Intel Xeon Gold 5415+)에서 **cpu11** 하나에 고정하고, 단일 스레드(`cv2_threads = 1`)로 쟀어.
- 측정 전 3초 pre-warm을 했고, 네 조합을 번갈아 측정했어.
- 서버가 한가할 때 쟀어 (측정 직전 load average 0.84).
- Go 구간별 시간(`results/matched_timing.iNeXVW/go_timing.csv`)도 바로 이어서 같은 10장으로 쟀어.

**반복성**: 09:37에 같은 조건으로 한 번 더 잰 값(`results/preprocess_runtime_he_b_quiet.ot7l04qe/`)과 비교하면 합계 중앙값 차이는 1.1–2.9%야.

**이전 측정은 참고용이야**
- `results/preprocess_runtime.csv`는 A 목록을 11/25에 cpu11로 잰 값이야. 합계 중앙값이 Pixel 1.22–1.24 ms, Edge 1.30–1.31 ms로 지금보다 34–37% 느려.
  - 목록 차이로 생기는 차이는 3–7%뿐이라, 나머지는 측정 당시 서버 상태 차이로 봐 (측정 직전 load average 3.7).
- `results/preprocess_runtime_he_b/`는 B 목록을 11/26 08:41에 cpu27로 잰 값이야. 다른 프로젝트 실험이 같이 돌던 때라 실행마다 최대 ±10% 흔들렸어.
  - 다만 이 폴더 `checks/`에 있는 A·B 목록 대조 측정은 그대로 유효해. 두 목록을 한 실행에서 번갈아 재면 B 목록이 3–7% 빨라. B 목록 JPEG가 평균 63 KB로 A 목록 72 KB보다 작아서 그래.

**RQ3에서의 의미**: 전처리와 특징 추출은 쿼리당 약 0.9–1.0 ms야. 보고서 표 4 기준으로 CKKS 서버 MSE 한 건(7.2–9.8 ms)의 약 1/10이고, 인코딩·암호화(약 1.27 ms)보다도 작아.

`preprocess_runtime_windows*.csv`는 더 이전 측정이야 (Windows PC, 측정 방식도 달라). 보고서에는 쓰지 마.

## 6. 최종 결과 CSV 목록 → 결과 검증·통합

| 파일 | 내용 |
|---|---|
| `results/plaintext_results.csv` | 전체 평문 MSE 480,000행 (`is_genuine` 열 포함, float64 손실 없음) |
| `results/plaintext_results_he.csv` | A 목록 HE 10장 부분집합 48,000행 (**B 쌍과 다름**, 0번 항목 참고) |
| `results/plaintext_retrieval.csv` | Query별 요약 4,000행: 정답 MSE, Top-1/2, 정답 순위, margin, ratio, `top12_gap` |
| `results/analysis_genuine_mse.csv` | 변형별 정답 MSE 통계 (3번 항목 표의 출처) |
| `results/analysis_top1.csv` | 특징 × 해상도 × 변형별 Top-1과 95% 구간 (4번 항목 표의 출처) |
| `results/analysis_top1_paired.csv` | Pixel vs Edge, 16 vs 32 짝지은 비교 |
| `results/analysis_rank_stability.csv` | CKKS 오차 ε별로 1·2위가 뒤바뀔 수 있는 Query 수 (`he` 행은 A 목록 기준) |
| `results/analysis_failures.csv` | 검색 실패 368건 |
| `results/preprocess_runtime_he_b_quiet.m_h8ki5n/` | **B 목록** 10장 전처리 시간 (11/26 09:50, cpu11). 5번 항목 표와 보고서 표 4의 출처야 |
| `results/preprocess_runtime_he_b_quiet.ot7l04qe/` | 같은 조건의 반복 측정 (11/26 09:37, cpu11) |
| `results/preprocess_runtime_he_b/` | B 목록을 cpu27에서 잰 값 (11/26 08:41). 측정값이 흔들려서 참고용이야. `checks/`에는 A·B 목록 대조 측정이 있어 |
| `results/preprocess_runtime.csv` (+ `_raw.csv`, `_env.json`) | A 목록 10장 전처리 시간 (11/25, cpu11). 이전 값이라 참고용이야 |
| `results/dev_plaintext_mse.csv` | 개발용 5장 평문 MSE (연동 테스트 기준값) |

특징 벡터 자체는 `features/`(전체)와 `features_dev/`(개발용)에 있어. 설정, 버전, ID 목록은 `features/manifest.json`에 있어.

## 7. 실행 환경·라이브러리 버전 → 실험 재현성

| 항목 | 값 |
|---|---|
| Python | 3.12.16 |
| OpenCV | 5.1.0 (`opencv-python==5.1.0.95`) |
| NumPy | 2.5.5 |
| pandas / matplotlib | 3.1.1 / 3.11.2 (분석·그래프용) |
| 전체 고정 버전 | `requirements-lock.txt` |
| 특징 생성 PC | Windows PC (AMD Zen 4). 이 `features/`가 기준값이야 |
| 시간 측정 서버 | Linux 5.15, Intel Xeon Gold 5415+ (2소켓, 32 논리 코어). 보고서 값(B 목록)은 cpu11 고정 |
| 데이터 | BSDS500 (`BSR_bsds500.tgz`, SHA-256 `97e49d31…41af8e`) |
| seed | 2026 (이미지 선정, noise) |

서버에서 특징을 다시 만들면 OpenCV float64 `GaussianBlur`의 마지막 비트가 달라져. 특징 값은 최대 4.4e-16, MSE는 최대 1.1e-16 차이가 나지만, Top-1·정답 순위·검색 결과는 4,000개 Query 모두 같아. 그래도 기준값을 유지하려면 서버에서 `generate_features.py`로 `features/`를 덮어쓰지 마.

실행 순서는 `README.md`의 '실행 순서'에 있어.
