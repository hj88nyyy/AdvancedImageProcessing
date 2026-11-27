# PrivateImageSimilarity

이미지 특징 벡터(Pixel/Edge, 16×16·32×32)를 CKKS 동형암호로 암호화한 상태에서 MSE를 계산하고, 평문 MSE 검색 결과와 비교합니다.

- `python/`: 이미지 전처리, 특징 추출, 평문 MSE 검색, 통계·그래프
- `go/`: CKKS 암호문 MSE 계산, 정확도·시간·크기 측정 (Lattigo v6.2.0)

Python이 만든 특징 JSON(`features/`)을 Go가 읽어 사용합니다.

## 폴더 구조

```text
PrivateImageSimilarity/
├── requirements.txt
├── requirements-lock.txt      # 실험에 사용한 정확한 패키지 버전
├── data/
│   ├── splits.json            # 실험 이미지 선정 결과
│   └── BSR/                   # BSDS500 이미지 (직접 받기, '데이터 준비' 참고)
├── python/                    # python/ 폴더에서 실행
│   ├── dataset.py             # 이미지 선정 → data/splits.json
│   ├── generate_features.py   # 특징 생성 → features/
│   ├── test_distortions.py    # 이미지 변형 검사
│   ├── check_features.py      # 특징 파일 검사
│   ├── plaintext_experiment.py     # 평문 MSE 검색
│   ├── analysis.py            # 통계·그래프
│   ├── preprocess_timing.py   # 전처리·특징 추출 시간 측정
│   ├── rerun_preprocess_timing.py  # 위 측정을 results/he_eval_ids.txt의 10장으로 실행
│   └── config.py, preprocess.py, features.py, distortions.py, feature_io.py   # 공통 모듈
├── go/                        # go/ 폴더에서 실행
│   ├── main.go, loader.go, plaintext.go, ckks.go, server.go   # CKKS MSE 프로그램
│   ├── *_test.go              # 정확도·시간·크기 측정 테스트
│   ├── prepare_final_accuracy.py   # CKKS 실험용 10장 선정 → results/he_eval_ids.txt
│   ├── build.sh               # bin/ 다시 빌드
│   └── bin/                   # 빌드된 실행 파일 (linux-amd64/, windows-amd64/)
├── features/                  # 특징 JSON: 평가 100장 × 변형 10종, Reference 120장
├── features_dev/              # 특징 JSON: 개발용 5장 × 변형 10종
└── results/                   # 실험 결과 (CSV, 그림)
```

## 실행 환경

- Python 3.12, 패키지는 `requirements-lock.txt`
- Go 1.24 이상 (`go/bin/`의 실행 파일만 쓸 때는 필요 없음. 처음 빌드할 때 Lattigo를 자동으로 내려받으므로 인터넷 필요)

Python 가상환경은 프로젝트 루트에서 만듭니다.

```powershell
# Windows (PowerShell)
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
```

```bash
# Linux
uv venv --python 3.12 .venv-linux
uv pip install --python .venv-linux/bin/python -r requirements-lock.txt
```

`uv`가 없으면 `python -m venv .venv`로 만든 뒤 `pip install -r requirements-lock.txt`를 실행합니다.

## 데이터 준비

`data/splits.json`, `features/`, `features_dev/`, `results/he_eval_ids.txt`는 이미 들어 있습니다. 따라서 BSDS500 이미지 없이도 아래 단계는 바로 실행할 수 있습니다.

- Go 실행 파일과 테스트 전체
- `plaintext_experiment.py`, `analysis.py` (실패 사례 그림만 이미지 필요)

이미지 선정, 특징 생성·검사, 전처리 시간 측정을 하려면 아래 1번부터 진행합니다.

### 1. BSDS500 받기

프로젝트 루트에서 실행합니다. `images/` 폴더만 풉니다.

```powershell
# Windows (PowerShell)
curl.exe -L -o BSR_bsds500.tgz https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz
Get-FileHash BSR_bsds500.tgz     # 97E49D31...41AF8E
tar -xzf BSR_bsds500.tgz -C data BSR/BSDS500/data/images
```

```bash
# Linux
curl -L -o BSR_bsds500.tgz https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz
sha256sum BSR_bsds500.tgz        # 97e49d31...41af8e
tar -xzf BSR_bsds500.tgz -C data BSR/BSDS500/data/images
```

`data/BSR/BSDS500/data/images/{train,val,test}/`에 풀면 스크립트가 자동으로 찾습니다. 다른 위치에 두었다면 `--images-dir <images 폴더>`로 지정합니다 (`prepare_final_accuracy.py`는 `--test-images <test 폴더>`).

### 2. 이미지 선정 → `data/splits.json`

`python/` 폴더에서 실행합니다. 들어 있는 `splits.json`을 그대로 써도 되고, 같은 BSDS500이면 다시 만들어도 같은 결과가 나옵니다.

```bash
python dataset.py        # splits.json이 이미 있으면 멈춤. 덮어쓰려면 --force
```

seed 2026으로 train에서 20장, test에서 100장(평가용)을 뽑고, 둘을 합친 120장을 Reference로 씁니다. CKKS 실험에 쓰는 10장은 `results/he_eval_ids.txt`에 따로 있습니다 (`splits.json`의 `he`와 별개).

### 3. 특징 생성 → `features/`, `features_dev/`

들어 있는 `features/`, `features_dev/`가 모든 결과의 입력이므로 덮어쓰지 말고, 다시 만들 때는 `--out`으로 다른 폴더를 지정합니다. OS·CPU에 따라 일부 값의 마지막 자릿수가 달라질 수 있습니다.

`python/` 폴더에서 실행합니다.

```bash
# 개발용: 5장 × 변형 10종 (features_dev/와 같은 구성)
python generate_features.py --clean --distortions all --out ../features_rerun_dev

# 전체: 평가 100장 × 변형 10종, Reference 120장 (features/와 같은 구성, 약 15초)
python generate_features.py --clean --query-subset eval --reference-subset reference --distortions all --out ../features_rerun

# 검사
python test_distortions.py        # "21/21 passed"
python check_features.py --features ../features_rerun_dev --out-csv ../results/rerun/dev_plaintext_mse.csv --no-figure   # "모든 검사 통과"
```

들어 있는 `features/`, `features_dev/`를 다른 PC에서 검사할 때는 `check_features.py`에 `--no-recompute`를 붙입니다.

## 실행 방법

Python 스크립트는 `results/`의 기존 파일을 덮어쓰므로, 아래 예시는 결과를 `results/rerun/`에 저장합니다.

### Python (`python/` 폴더)

`python`은 가상환경의 인터프리터입니다 (Windows `..\.venv\Scripts\python.exe`, Linux `../.venv-linux/bin/python`).

```bash
# 평문 MSE 검색: 특징 4종 × 1,000 Query × 120 Reference
python plaintext_experiment.py --out-dir ../results/rerun

# 통계·그래프
python analysis.py --retrieval ../results/rerun/plaintext_retrieval.csv --out-dir ../results/rerun
```

출력되는 Top-1 표의 `all` 행이 `0.992 0.998 0.831 0.811`이면 정상입니다.

전처리·특징 추출 시간은 이미지가 필요합니다.

```bash
python preprocess_timing.py --out-dir ../results/rerun     # splits.json의 he 10장
```

CKKS 실험과 같은 10장(`results/he_eval_ids.txt`)으로 재려면 프로젝트 루트에서 실행합니다 (Linux 전용). 결과는 `results/preprocess_runtime_he_eval.<임의 문자>/`에 생깁니다.

```bash
.venv-linux/bin/python python/rerun_preprocess_timing.py --cpu 11
```

Linux에서 시간을 잴 때는 `--cpu <코어 번호>`로 한가한 코어 하나에 고정합니다.

### Go (`go/` 폴더)

테스트가 `../features`, `../features_dev`, `../results/he_eval_ids.txt`를 읽으므로 `go/` 폴더에서 실행합니다.

`go/bin/linux-amd64/`, `go/bin/windows-amd64/`에 빌드된 파일이 있습니다.

- `private-image-similarity` (`.exe`): 명령행 프로그램 (`go build`)
- `private-image-similarity.test` (`.test.exe`): 테스트 실행 파일 (`go test -c`)

다시 빌드하려면 다음 명령을 씁니다.

```bash
./build.sh       # Linux: linux·windows용 4개를 모두 빌드
```

```powershell
# Windows (PowerShell)
go build -trimpath -o bin\windows-amd64\private-image-similarity.exe .
go test -c -trimpath -o bin\windows-amd64\private-image-similarity.test.exe .
```

#### 명령행 프로그램

쿼리 JSON 1개를 암호화해 각 Reference JSON과의 MSE를 계산하고, 평문 MSE와 비교합니다.

```bash
# Linux
./bin/linux-amd64/private-image-similarity ../features_dev/query/pixel_16/140075__blur_2.json ../features_dev/reference/pixel_16/*.json
```

```powershell
# Windows (PowerShell)
.\bin\windows-amd64\private-image-similarity.exe ..\features_dev\query\pixel_16\140075__blur_2.json (Get-ChildItem ..\features_dev\reference\pixel_16\*.json).FullName
```

출력 예:

```text
특징 = pixel_16 (256차원)
합산 슬롯 수 = 4096
140075__identity.json  평문=0.0003639119  CKKS=0.0003636133  오차=2.986e-07
176019__identity.json  평문=0.0409669054  CKKS=0.0409672606  오차=3.552e-07
...
평문 Top-1 = 140075__identity.json (0.0003639119)
CKKS Top-1 = 140075__identity.json (0.0003636133)
Top-1 일치 = true
최대 절대 오차 = 3.552e-07
```

- 실행할 때마다 새 키를 만들므로 CKKS 값의 끝자리는 매번 달라집니다.
- 파일 경로 앞에 `-partial`을 붙이면 4,096 슬롯 전체 대신 벡터 길이만큼만 합산합니다.

#### 테스트

각 테스트는 출력 경로를 플래그로 줘야 실행되고, 없으면 SKIP됩니다. 이미 있는 경로를 주면 실패합니다.

| 테스트 | 출력 플래그 | 내용 | 들어 있는 결과 |
|---|---|---|---|
| `TestAccuracyCSV` | `-accuracy-dir <새 폴더>` | 평문·CKKS MSE 오차, Top-1 일치율. 기본은 `features_dev/` 1,000쌍 (약 15초) | `results/accuracy_dev/` |
| `TestAccuracyCSV` + `-accuracy-ids ../results/he_eval_ids.txt` | `-accuracy-dir <새 폴더>` | 위와 같음. `features/` 48,000쌍 (약 9분) | `results/accuracy_eval/` |
| `TestMatchedTimingCSV` | `-matched-timing-results <새 CSV>` | `he_eval_ids.txt` 10장의 구간별 시간 (평문 MSE, 암호화, 서버 MSE, 복호화) | `results/matched_timing/` |
| `TestSlotSumRuntimeCSV` | `-runtime-results <새 CSV>` | 서버 MSE 시간: 전체 슬롯 vs 부분 슬롯 합산 | `results/runtime_results.csv` |
| `TestStageRuntimeCSV` | `-stage-runtime <새 CSV>` | 평문 MSE, 암호화, 복호화 시간 | `results/stage_runtime_results.csv` |
| `TestCKKSResourceCSV` | `-resource-results <새 CSV>` | 키 생성 시간, 키·암호문 크기 | `results/resource_results.csv` |
| `BenchmarkSlotSum` | 없음 | 슬롯 합산 벤치마크 | — |

Linux:

```bash
mkdir -p ../results/rerun
T=./bin/linux-amd64/private-image-similarity.test

$T -test.v -test.run TestAccuracyCSV -accuracy-dir ../results/rerun/accuracy_dev
$T -test.v -test.run TestAccuracyCSV -accuracy-dir ../results/rerun/accuracy_eval -accuracy-ids ../results/he_eval_ids.txt

# 시간 측정은 코어 하나에 고정
taskset -c 11 $T -test.v -test.run TestMatchedTimingCSV -matched-timing-results ../results/rerun/go_timing.csv
taskset -c 11 $T -test.v -test.run TestSlotSumRuntimeCSV -runtime-results ../results/rerun/runtime_results.csv
taskset -c 11 $T -test.v -test.run TestStageRuntimeCSV -stage-runtime ../results/rerun/stage_runtime_results.csv
taskset -c 11 $T -test.v -test.run TestCKKSResourceCSV -resource-results ../results/rerun/resource_results.csv
$T -test.run '^$' -test.bench BenchmarkSlotSum
```

Windows (PowerShell):

```powershell
mkdir -Force ..\results\rerun
$T = ".\bin\windows-amd64\private-image-similarity.test.exe"
& $T -test.v -test.run TestAccuracyCSV -accuracy-dir ..\results\rerun\accuracy_dev
& $T -test.v -test.run TestAccuracyCSV -accuracy-dir ..\results\rerun\accuracy_eval -accuracy-ids ..\results\he_eval_ids.txt
# 나머지 테스트도 같은 플래그로 실행
```

소스에서 바로 실행할 때는 `go test`를 씁니다. `-test.` 접두사를 빼고, `go test`의 기본 제한 시간(10분) 때문에 48,000쌍 실행에는 `-timeout 0`을 붙입니다.

```bash
go test -v -run TestAccuracyCSV -accuracy-dir ../results/rerun/accuracy_dev
go test -v -run TestAccuracyCSV -timeout 0 -accuracy-dir ../results/rerun/accuracy_eval -accuracy-ids ../results/he_eval_ids.txt
go test -run '^$' -bench BenchmarkSlotSum
```

#### CKKS 실험용 10장 확인

`go/` 폴더에서 실행하며, 이미지가 필요합니다.

```bash
python prepare_final_accuracy.py
```

`features/`에 필요한 파일이 모두 있는지 검사하고, `results/he_eval_ids.txt`가 있으면 그 목록을 그대로 씁니다 (없으면 새로 선정).
