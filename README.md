# PrivateImageSimilarity — 팀원 A (영상처리)

전처리, Pixel/Edge 특징(16×16, 32×32), 10가지 이미지 변형, JSON 저장·검증, 평문 MSE 검색 실험(A-6), 통계 분석·그래프(A-7), 클라이언트 전처리 시간 측정까지 구현되어 있고, BSDS500 전체 실험을 실행한 결과가 `results/`에 있습니다.

## 폴더 구조

```text
PrivateImageSimilarity/
├── requirements.txt          # 최소 버전
├── requirements-lock.txt     # 실험에 실제로 사용한 정확한 버전
├── data/
│   ├── BSR/BSDS500/data/images/{train,val,test}/   # BSDS500 이미지 (git 제외)
│   └── splits.json           # 이미지 선정 결과 (dev/eval/HE/reference)
├── python/
│   ├── config.py             # 모든 실험 파라미터 (seed, 크기, edge 설정)
│   ├── dataset.py            # BSDS500 탐색, 이미지 선정 → data/splits.json
│   ├── preprocess.py         # grayscale → center crop → 128×128 → [0, 1]
│   ├── features.py           # pixel / edge 특징
│   ├── distortions.py        # 10가지 이미지 변형
│   ├── feature_io.py         # JSON 읽기/쓰기, 스키마 검사
│   ├── generate_features.py  # 특징 생성 → features/
│   ├── check_features.py     # 검증 + 평문 MSE + 시각화
│   ├── test_distortions.py   # 변형 성질 검사 (21개 항목)
│   ├── plaintext_experiment.py  # A-6: 480,000쌍 MSE, Top-1 검색
│   ├── analysis.py           # A-7: 통계, 그래프
│   └── preprocess_timing.py  # B-8용 클라이언트 전처리·특징 추출 시간
├── features/                 # 전체 실험 특징 (평가 100장 × 변형 10종, Reference 120장) → B에게 전달
│   ├── manifest.json         # 설정, 라이브러리 버전, ID 목록, he_ids
│   ├── reference/{pixel,edge}_{16,32}/{image_id}__identity.json
│   └── query/{pixel,edge}_{16,32}/{image_id}__{distortion}.json
├── features_dev/             # 개발용 5장 × 변형 10종 (B의 Python–Go 연동 테스트용, 같은 구조)
└── results/                  # 아래 '결과 파일' 참고
```

## 환경 구성

MSYS2의 `python`에는 pip·NumPy·OpenCV가 없으므로 `uv`로 별도 가상환경을 만듭니다.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
```

이번 실험 환경: Python 3.12.16, OpenCV 5.1.0, NumPy 2.5.5 (`features/manifest.json`에도 기록됨). OpenCV·NumPy 버전이 다르면 특징 값의 마지막 자릿수가 달라질 수 있으므로, 결과를 비트 단위로 재현하려면 `requirements-lock.txt`를 쓰세요. 다만 같은 버전이라도 OS·CPU가 다르면 일부 특징 값의 마지막 비트가 달라집니다 (아래 'Linux 서버' 참고).

BSDS500은 공식 페이지의 링크에서 받습니다. 예전 주소(`www.eecs...`)는 404이고 `www2` 주소가 현재 링크입니다 (70,763,455 bytes, SHA-256 `97E49D31…41AF8E`). 실험에는 `images/`만 필요합니다.

```powershell
curl.exe -L -o BSR_bsds500.tgz https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz
tar -xzf BSR_bsds500.tgz -C data BSR/BSDS500/data/images
```

### Linux 서버

`.venv/`는 Windows용이므로 Linux에서는 `.venv-linux/`를 따로 만듭니다. 아래 '실행 순서'의 명령은 `python/` 폴더에서 `../.venv-linux/bin/python`으로 바꿔 실행하면 됩니다. `splits.json`의 `images_dir`는 Windows 경로지만, 그 경로가 없으면 `data/` 아래의 BSDS500 `images` 폴더를 자동으로 찾으므로 `--images-dir` 없이 실행됩니다.

```bash
uv venv --python 3.12.16 .venv-linux
uv pip install --python .venv-linux/bin/python -r requirements-lock.txt
curl -L -o BSR_bsds500.tgz https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz
sha256sum BSR_bsds500.tgz   # 97e49d31...41af8e
tar -xzf BSR_bsds500.tgz -C data BSR/BSDS500/data/images
```

Windows와 Linux의 결과 차이 (2026-11-25, Intel Xeon Gold 5415+ 서버에서 전체를 다시 실행해 비교)

- 같은 `features/`를 입력으로 쓰면 `plaintext_*.csv`, `dev_plaintext_mse.csv`는 바이트 단위로 같고, `analysis_*.csv`는 줄바꿈(Windows CRLF, Linux LF)만 다릅니다.
- 특징을 서버에서 다시 만들면 OpenCV float64 `GaussianBlur`의 마지막 비트가 달라집니다. 이 연산을 쓰는 blur 변형과 모든 Edge 특징이 해당되며, 최대 차이는 4.4e-16입니다. 그 결과 MSE는 최대 1.1e-16 달라지지만, Top-1·정답 순위·검색된 Reference는 4,000개 Query 모두 같습니다.
- 그러므로 Windows에서 만든 `features/`를 B의 기준값으로 유지하고, 서버에서 `generate_features.py`로 덮어쓰지 마세요. 서버에서 이 `features/`를 검사할 때는 `check_features.py --no-recompute`를 씁니다. 재계산 비교는 특징을 만든 PC에서만 일치합니다.

시간 측정은 `python preprocess_timing.py --cpu 11`처럼 한가한 코어 하나에 고정해서 실행합니다. 하이퍼스레딩 짝 코어(cpu11의 짝은 cpu27)도 한가한 코어를 고르세요.

- 고정하지 않으면 같은 측정의 중앙값이 실행마다 ±15~20% 달라집니다. 이 서버는 CPU 소켓이 2개(NUMA 노드 2개)이고 CPU 절전 설정이 `powersave`이기 때문입니다.
- 스크립트는 측정 전에 3초 동안 같은 작업을 미리 돌리고, 네 조합을 번갈아 측정합니다.
- `--cpu`를 주면 그 코어에 고정한 상태로 프로세스를 처음부터 다시 시작해, 메모리도 같은 NUMA 노드에 잡히게 합니다.
- B의 CKKS 측정도 `taskset -c 11 <실행 파일>`처럼 처음부터 같은 코어에 고정해서 실행하면 측정 조건이 같아집니다.

## 실행 순서

`python/` 폴더에서 `..\.venv\Scripts\python.exe` 로 실행합니다. 괄호 안은 이 PC에서 걸린 시간입니다.

```powershell
python dataset.py                 # splits.json 생성. HE 10장도 이때 확정 (기존 파일은 --force 없이 덮어쓰지 않음)

# (a) 개발용 5장 × 변형 10종 — B 연동 테스트용 (features_dev/ 에 복사해 둠)
python generate_features.py --clean --distortions all
python test_distortions.py        # 21/21 passed
python check_features.py          # "모든 검사 통과"

# (b) 전체 실험 — 평가 100장 × 변형 10종, Reference 120장 (파일 4,480개, 15초)
python generate_features.py --clean --query-subset eval --reference-subset reference --distortions all
python check_features.py --out-csv <임시경로>.csv --figure ..\results\figures\eval_features.png --dist-figure ..\results\figures\eval_distortions.png   # 28초

python plaintext_experiment.py    # A-6 (4초)
python analysis.py                # A-7 (7초)
python preprocess_timing.py       # B-8 Preprocessing 항목
```

`generate_features.py --clean`은 `features/`를 지우고 새로 만듭니다. (b)를 실행하면 (a) 결과가 사라지므로 개발용 결과는 `features_dev/`에 따로 보관했습니다.

`splits.json`의 `images_dir`는 절대경로입니다. 다른 PC에서 실행할 때는 각 스크립트에 `--images-dir`를 붙이세요.

## 결과 파일 (`results/`)

| 파일 | 내용 |
|---|---|
| `plaintext_results.csv` | 모든 Query × Reference 평문 MSE 480,000행 (`repr`로 저장해 float64 손실 없음), `is_genuine` 열 포함 |
| `plaintext_results_he.csv` | 위 파일의 HE 부분집합 48,000행 = B의 암호문 실험과 같은 쌍 |
| `plaintext_retrieval.csv` | Query별 요약 4,000행: 정답 MSE, Top-1/2, 정답 순위, margin, ratio, `top12_gap` |
| `analysis_genuine_mse.csv` | 변형별 정답 MSE 평균·표준편차·사분위·95% 구간, ratio 중앙값 |
| `analysis_top1.csv` | 특징×해상도×변형별 Top-1과 95% 구간 |
| `analysis_top1_paired.csv` | Pixel vs Edge, 16 vs 32 짝지은 비교 (McNemar, paired bootstrap) |
| `analysis_rank_stability.csv` | CKKS 최대 오차 ε별로 1·2위가 뒤바뀔 수 있는 Query 수 |
| `analysis_failures.csv` | 검색 실패 368건 |
| `preprocess_runtime.csv` | 전처리·특징 추출 시간 Median/P95 (HE 10장 × 3 warm-up + 30회, 단일 스레드). B의 암호문 측정과 같은 CPU에서 재기 위해 Linux 서버(Intel Xeon Gold 5415+, cpu11 고정)에서 측정함. 같은 측정을 반복해도 중앙값 차이 ±2.5% 이내. 측정 환경은 `preprocess_runtime_env.json` 참고 |
| `preprocess_runtime_he_b_quiet.m_h8ki5n/` | 같은 측정을 B가 암호문 실험에 쓴 HE 10장(`he_eval_ids.txt`, manifest의 `he_ids`와 다름)으로 다시 잰 값 (2026-11-26 09:50 UTC, cpu11 고정, 서버가 한가할 때). **보고서 표 4에 쓴 값.** 09:37에 같은 조건으로 잰 `preprocess_runtime_he_b_quiet.ot7l04qe/`와 합계 중앙값 차이 1.1–2.9% |
| `preprocess_runtime_he_b/` | 같은 10장을 다른 실험이 동시에 돌던 때 cpu27에서 잰 값 (실행 간 차이 최대 약 ±10%). 참고용. `checks/`의 A·B 목록 대조 측정 결과: 같은 조건에서 B 목록이 3–7% 빠름 |
| `preprocess_runtime_windows*.csv/json` | 위 측정의 이전 버전 (Windows PC, AMD Zen 4). 이전 방식(pre-warm 없음, 조합별로 몰아서 측정, 코어 고정 없음)으로 쟀으므로 서버 측정값과 직접 비교하지 말 것 |
| `dev_plaintext_mse.csv` | 개발용 5장의 평문 MSE (B 연동 테스트 기준값) |
| `figures/fig_mse_boxplot.png` | 변형별 정답 MSE 분포 + 가장 가까운 다른 이미지와의 MSE |
| `figures/fig_mse_strength.png` | 변형 강도(noise·blur·shift)에 따른 MSE, ratio |
| `figures/fig_top1_accuracy.png` | Top-1 정확도와 95% 구간 |
| `figures/fig_failure_cases.png` | 검색 실패 사례 (Query, 잘못 찾은 Reference, 실제 원본) |
| `figures/eval_*.png`, `figures/dev_*.png` | 특징 시각화, 한 이미지의 변형 10종 |

통계는 평가 원본 100장을 표본 단위로 합니다. 변형별 Top-1은 Wilson 구간(n = 100), 여러 변형을 묶은 값은 원본 단위 cluster bootstrap 구간을 씁니다. Pixel과 Edge는 MSE 척도가 다르므로 Top-1, 정답 순위, ratio(정답 MSE / 가장 가까운 오답 MSE, 1 미만이면 검색 성공)로 비교합니다.

## 주요 결과 (평문, 1,000 Query × 120 Reference)

| 변형 | Pixel 16 | Pixel 32 | Edge 16 | Edge 32 |
|---|---:|---:|---:|---:|
| identity, noise 2종, rotation_5 | 1.000 | 1.000 | 1.000 | 0.99~1.00 |
| brightness ±0.1 | 0.95~0.97 | 1.000 | 1.000 | 1.000 |
| blur_2 / blur_4 | 1.000 | 1.000 | 0.35 / 0.05 | 0.43 / 0.05 |
| shift_4 / shift_8 | 1.000 | 1.00 / 0.98 | 1.00 / 0.91 | 0.99 / 0.65 |
| **전체 Top-1 (95% CI)** | **0.992** [0.985, 0.997] | **0.998** [0.995, 1.000] | **0.831** [0.818, 0.844] | **0.811** [0.796, 0.826] |

- Pixel은 밝기 ±0.1에 MSE ≈ 0.01로 크게 반응하지만 대부분 다른 이미지와의 거리보다 작아, 16×16에서만 8건 실패합니다 (예: 구도가 비슷한 얼룩말 16068 ↔ 호랑이 108004가 서로 바뀜).
- Edge는 밝기에 거의 불변이지만(clipping되는 픽셀이 없는 이미지는 MSE ≈ 1e-34), blur에 매우 약합니다. blur로 에지가 사라진 Query가 에지가 적은 Reference로 몰려, blur 실패 312건 중 140건이 에지 에너지가 가장 낮은 Reference 한 장(2092)을 Top-1로 찾았습니다. blur_4에서 실제 원본의 순위 중앙값은 41~43위, 최악은 119위입니다.
- 32×32는 Pixel에서 약간 유리하고(차이 −0.006 [−0.013, 0.000], 유의하지 않음), Edge에서는 shift_8에 더 민감해져(0.91 → 0.65) 전체적으로 오히려 불리합니다(+0.020 [0.009, 0.031]).

### 팀원 B에게 중요한 점

- **Edge 특징의 MSE 척도는 1e-3 수준이고 1·2위 차이는 최소 8e-8까지 작습니다.** 계획서의 최대 절대 오차 목표 1e-4를 그대로 쓰면 HE Query 중 Edge 16은 18/100, Edge 32는 17/100에서 순위가 뒤바뀔 수 있습니다 (`analysis_rank_stability.csv`). Pixel은 0/100입니다. CKKS 실제 오차를 측정한 뒤 이 표로 순위 안정성을 판단하면 됩니다.
- Edge의 brightness Query 200개 중 46개(16·32 모두 같은 Query)는 평문 MSE가 1e-34 수준이라 CKKS 결과는 사실상 근사 오차 그 자체입니다. 계획서대로 상대 오차는 평문 MSE ≥ 1e-6인 경우만 계산하세요.

## 팀원 B에게 전달할 것

- `features/` 전체 (HE 10장 목록은 `manifest.json`의 `he_ids`)
- `features_dev/` + `results/dev_plaintext_mse.csv` — 작은 규모 연동 테스트용
- `results/plaintext_results_he.csv` — HE 48,000쌍의 평문 MSE 기준값 (전체는 `plaintext_results.csv`)
- `results/plaintext_retrieval.csv` — 평문 Top-1 결과와 `top12_gap` (평문–암호문 Top-1 일치율 비교용)
- `results/preprocess_runtime_he_b_quiet.m_h8ki5n/preprocess_runtime.csv` — B-8의 Preprocessing 항목 (B의 HE 10장, cpu11)

JSON 스키마는 계획서 6장과 같습니다. Go에서는 아래 구조체로 바로 읽을 수 있습니다.

```go
type FeatureVector struct {
    ImageID     string    `json:"image_id"`
    Distortion  string    `json:"distortion"`
    FeatureType string    `json:"feature_type"`
    Resolution  int       `json:"resolution"`
    Dimension   int       `json:"dimension"`
    Values      []float64 `json:"values"`
}
```

Python `json`은 float를 최단 왕복 표현으로 쓰므로 Go의 `encoding/json`이 읽은 값은 Python 값과 비트 단위로 같습니다. 평문 MSE의 Python–Go 차이는 합산 순서에서 생기는 $10^{-16}$ 수준이어야 정상입니다. (`check_features.py`의 `np.dot`과 `plaintext_experiment.py`의 벡터화 합산도 480,000쌍에서 최대 1.1e-16 차이)

## 계획서에 명시되지 않아 정한 사항

| 항목 | 결정 |
|---|---|
| 128×128 리사이즈 보간법 | `INTER_AREA` |
| Grayscale 변환 | `IMREAD_COLOR` 후 `cvtColor(BGR2GRAY)` (JPEG 디코더 내부 변환 회피) |
| image_id | BSDS500 원래 파일 번호 (예: `100075`) |
| 파일 단위 | 벡터 1개 = JSON 1개, 파일명 `{image_id}__{distortion}.json` |
| 선정 방식 | `numpy.random.default_rng(2026)`로 dev(train 20) → eval(test 100) → HE(eval 중 10) → dev_initial(dev 중 5) 순서로 비복원 추출 |
| 1차 마일스톤 Reference | dev_initial 5장 (전체 실험에서는 120장) |
| 반사 경계 | 모든 변형에서 `BORDER_REFLECT_101` (edge 특징과 동일, numpy `mode="reflect"`) |
| Blur border | `BORDER_REFLECT_101` |
| Noise seed | `default_rng([2026, image_id])` — 처리 순서와 무관하게 재현. noise_002/005는 같은 $N(0,1)$ 패턴에 σ만 다르게 곱함 |
| 이동 방향 | 오른쪽(+x), 정수 이동이라 보간 없이 정확히 계산 |
| 회전 | 중심 $((W-1)/2,\,(H-1)/2)$, 양의 각도(화면상 반시계), `INTER_LINEAR` |
| 최종 clipping | 모든 변형 출력에 $[0, 1]$ clipping (blur·회전의 $10^{-16}$ 수준 반올림 초과 방지) |
| Top-1 동점 처리 | 정답과 오답 MSE가 같으면 실패로 셈 (실제 동점은 없음) |
| 전처리 시간 측정 구간 | 파일 읽기부터 특징 벡터까지. 변형 적용은 실험용 합성이라 제외 |

변형별 파라미터는 `features/manifest.json`의 `distortion_config`에도 기록됩니다.

## 다음 단계

1. B에게 위 파일 전달, B의 CKKS 결과(`encrypted_results.csv`)를 받으면 평문–암호문 Top-1 일치율과 `top12_gap` 기반 순위 안정성을 함께 분석
2. 보고서용 RQ2 서술: 변형별 MSE 분포, 강도 곡선, Top-1, 실패 사례 (그림·표는 `results/`에 준비됨)
