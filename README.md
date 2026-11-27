# PrivateImageSimilarity

이미지 특징 벡터를 CKKS 동형암호로 암호화한 채 서버에서 Reference와의 MSE를 계산하고, 그 검색 결과가 평문 MSE 검색과 얼마나 같은지 평가하는 프로젝트입니다.

| 폴더 | 언어 | 내용 |
|---|---|---|
| `python/` | Python 3.12 | BSDS500 전처리, Pixel/Edge 특징(16×16, 32×32), 10가지 이미지 변형, JSON 저장·검증, 평문 MSE 검색 실험(A-6), 통계 분석·그래프(A-7), 클라이언트 전처리 시간 측정 |
| `go/` | Go 1.24 | Lattigo v6 CKKS 암호문 MSE, 평문 대비 오차·Top-1 일치율, 구간별 실행 시간, 키·암호문 크기 측정 |

두 부분은 `features/`의 JSON 파일로 연결됩니다. Python이 특징 벡터를 JSON으로 저장하고, Go가 그 JSON을 읽어 암호문 실험을 합니다. BSDS500 전체 실험을 실행한 결과가 `results/`에 있습니다.

```text
BSDS500 이미지
 └─ python/dataset.py               → data/splits.json
     └─ python/generate_features.py → features/, features_dev/ (특징 JSON)
         ├─ python/plaintext_experiment.py → python/analysis.py : 평문 MSE 검색, 통계·그래프
         └─ go/ (bin/의 실행 파일·테스트 실행 파일)            : CKKS 암호문 MSE, 평문 대비 오차, 시간·크기
```

## 폴더 구조

```text
PrivateImageSimilarity/
├── README.md
├── requirements.txt          # Python 최소 버전
├── requirements-lock.txt     # 실험에 실제로 사용한 정확한 버전
├── data/
│   ├── BSR/BSDS500/data/images/{train,val,test}/   # BSDS500 이미지 (제출물에 없음, '데이터 준비' 참고)
│   └── splits.json           # 이미지 선정 결과 (dev/eval/HE/reference)
├── python/                   # 영상처리·평문 실험. python/ 폴더에서 실행
│   ├── config.py             # 모든 실험 파라미터 (seed, 크기, edge 설정)
│   ├── dataset.py            # BSDS500 탐색, 이미지 선정 → data/splits.json
│   ├── preprocess.py         # grayscale → center crop → 128×128 → [0, 1]
│   ├── features.py           # pixel / edge 특징
│   ├── distortions.py        # 10가지 이미지 변형
│   ├── feature_io.py         # JSON 읽기/쓰기, 스키마 검사
│   ├── generate_features.py  # 특징 생성 → features/
│   ├── check_features.py     # 검증 + 평문 MSE + 시각화
│   ├── test_distortions.py   # 변형 성질 검사 (21개 항목)
│   ├── plaintext_experiment.py     # A-6: 480,000쌍 MSE, Top-1 검색
│   ├── analysis.py           # A-7: 통계, 그래프
│   ├── preprocess_timing.py  # 클라이언트 전처리·특징 추출 시간
│   └── rerun_preprocess_timing.py  # 위 측정을 CKKS 실험의 HE 10장으로 실행 (프로젝트 루트에서 실행)
├── go/                       # CKKS 동형암호. go/ 폴더에서 실행
│   ├── go.mod, go.sum        # Go 1.24, Lattigo v6.2.0
│   ├── main.go               # 명령행 프로그램: 쿼리 1개 vs Reference 여러 개의 평문·CKKS MSE, Top-1
│   ├── loader.go             # 특징 JSON 읽기·검사
│   ├── plaintext.go          # 평문 MSE
│   ├── ckks.go               # 클라이언트: CKKS 파라미터·키 생성, 쿼리 인코딩·암호화, 결과 복호화
│   ├── server.go             # 서버: 뺄셈 → 제곱·재선형화 → rescale → 슬롯 합산(InnerSum)
│   ├── accuracy_test.go      # 평문 vs CKKS 오차, Top-1 일치율
│   ├── matched_timing_test.go  # HE 10장 기준 구간별 시간 (보고서 표 4)
│   ├── runtime_test.go       # 서버 MSE 시간, 전체 슬롯 vs 부분 슬롯 합산
│   ├── stage_runtime_test.go # 평문 MSE, 인코딩·암호화, 복호화 시간
│   ├── resource_test.go      # 키 생성 시간, 키·암호문 직렬화 크기
│   ├── benchmark_test.go     # 슬롯 합산 벤치마크
│   ├── prepare_final_accuracy.py   # features/ 구성 검사, HE 10장 선정 → results/he_eval_ids.txt
│   ├── build.sh              # bin/ 아래 실행 파일 4개를 다시 빌드
│   └── bin/                  # 빌드 결과물 ('Go' 참고)
│       ├── linux-amd64/      # private-image-similarity, private-image-similarity.test
│       └── windows-amd64/    # private-image-similarity.exe, private-image-similarity.test.exe
├── features/                 # 전체 실험 특징 (평가 100장 × 변형 10종, Reference 120장)
│   ├── manifest.json         # 설정, 라이브러리 버전, ID 목록, he_ids
│   ├── reference/{pixel,edge}_{16,32}/{image_id}__identity.json
│   └── query/{pixel,edge}_{16,32}/{image_id}__{distortion}.json
├── features_dev/             # 개발용 5장 × 변형 10종 (같은 구조). Go 빠른 확인·시간 측정 입력
└── results/                  # 아래 '결과 파일' 참고
```

## 실행 환경

| 항목 | 값 |
|---|---|
| Python | 3.12.16. OpenCV 5.1.0 (`opencv-python==5.1.0.95`), NumPy 2.5.5, pandas 3.1.1, matplotlib 3.11.2. 전체 고정 버전은 `requirements-lock.txt` |
| Go | 1.24.0. Lattigo v6.2.0 (`go/go.mod`, `go/go.sum`). 순수 Go라 C 컴파일러(cgo)가 필요 없음 |
| 특징 생성 PC | Windows, AMD Zen 4. 제출된 `features/`, `features_dev/`는 이 PC에서 만든 기준값 |
| 시간 측정·CKKS 실험 서버 | Linux 5.15, Intel Xeon Gold 5415+ (2소켓, 32 논리 코어) |

### Python 가상환경

Windows (PowerShell, 프로젝트 루트). MSYS2의 `python`에는 pip·NumPy·OpenCV가 없으므로 `uv`로 별도 가상환경을 만듭니다.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
```

Linux (프로젝트 루트). `.venv/`는 Windows용이므로 `.venv-linux/`를 따로 만듭니다.

```bash
uv venv --python 3.12.16 .venv-linux
uv pip install --python .venv-linux/bin/python -r requirements-lock.txt
```

`uv`가 없으면 `python -m venv .venv`로 만든 뒤 그 환경의 pip로 `pip install -r requirements-lock.txt`를 실행해도 됩니다. OpenCV·NumPy 버전이 다르면 특징 값의 마지막 자릿수가 달라질 수 있으므로, 결과를 비트 단위로 재현하려면 `requirements-lock.txt`를 쓰세요.

### Go

`go/bin/`의 실행 파일만 쓸 때는 Go를 설치하지 않아도 됩니다. 소스에서 빌드하거나 `go run`, `go test`를 쓰려면 Go 1.24 이상이 필요합니다. 처음 빌드할 때 `go.sum`에 고정된 Lattigo v6.2.0을 자동으로 내려받습니다 (인터넷 필요). 미리 받아 두려면 `go/`에서 `go mod download`를 실행합니다.

## 데이터 준비

### 제출물에 들어 있는 데이터

| 데이터 | 제출물 | 만드는 스크립트 | 필요한 곳 |
|---|---|---|---|
| BSDS500 원본 이미지 (`data/BSR/`) | 없음 (직접 받기) | — | `dataset.py`, `generate_features.py`, `test_distortions.py`, `check_features.py`(재계산·그림), `preprocess_timing.py`, `analysis.py`(실패 사례 그림만), `go/prepare_final_accuracy.py` |
| `data/splits.json` | 있음 | `python/dataset.py` | 모든 Python 스크립트 |
| `features/`, `features_dev/` | 있음 | `python/generate_features.py` | `check_features.py`, `plaintext_experiment.py`, Go 실행 파일·테스트 전체 |
| `results/he_eval_ids.txt` | 있음 | `go/prepare_final_accuracy.py` | Go 최종 실험(`-accuracy-ids`, `TestMatchedTimingCSV`), `rerun_preprocess_timing.py` |

BSDS500 없이도 Go 실행 파일·테스트 전체, `plaintext_experiment.py`, `analysis.py`(실패 사례 그림 제외), `check_features.py --no-recompute --no-figure`를 실행할 수 있습니다. 모두 제출된 `features/`, `features_dev/`만 읽습니다.

### 1. BSDS500 받기

공식 페이지의 링크에서 받습니다. 예전 주소(`www.eecs...`)는 404이고 `www2` 주소가 현재 링크입니다 (70,763,455 bytes, SHA-256 `97e49d31…41af8e`). 실험에는 `images/`만 필요하므로 그 부분만 풉니다. 프로젝트 루트에서 실행합니다.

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

결과는 `data/BSR/BSDS500/data/images/{train,val,test}/*.jpg` (200 / 100 / 200장)입니다.

`splits.json`의 `images_dir`에는 선정할 때 쓴 Windows PC의 절대경로가 들어 있습니다. 그 경로가 없으면 Python 스크립트가 `data/` 아래에서 `train/`과 `test/`를 가진 `images` 폴더를 자동으로 찾으므로, 위처럼 풀었다면 경로를 지정할 필요가 없습니다. 다른 곳에 두었다면 `--images-dir <images 폴더>`를 붙이세요 (`go/prepare_final_accuracy.py`는 `--test-images <test 폴더>`, `test_distortions.py`는 자동 탐색만 지원).

### 2. 이미지 선정 → `data/splits.json`

`python/` 폴더에서 실행합니다. 제출된 `splits.json`이 있으면 HE 부분집합을 고정하기 위해 멈추므로, 다시 선정하려면 `--force`를 붙이거나 `--out`으로 다른 파일을 지정합니다.

```bash
python dataset.py
```

`numpy.random.default_rng(2026)`으로 아래 순서대로 비복원 추출합니다. 순서를 바꾸면 결과가 달라집니다. 같은 BSDS500이면 다시 실행해도 `images_dir`를 뺀 모든 값이 제출된 `splits.json`과 같습니다 (Linux 서버에서 확인).

| 순서 | 구분 | 출처 | 장수 | 용도 |
|---:|---|---|---:|---|
| 1 | dev | train | 20 | Reference DB에만 포함 (Query 없는 distractor) |
| 2 | eval | test | 100 | Query 원본이면서 Reference DB에 포함 |
| 3 | he | eval 중 | 10 | 동형암호 실험용 (아래 주의 참고) |
| 4 | dev_initial | dev 중 | 5 | 초기 Python–Go 연동 테스트 (`features_dev/`) |
| — | reference | dev + eval | 120 | Reference DB (identity만 저장) |

**주의: CKKS 실험의 HE 10장은 `results/he_eval_ids.txt`입니다.** `go/prepare_final_accuracy.py`가 `features/`의 평가 100장에서 `random.Random(2026)`으로 따로 뽑은 목록이라 `splits.json`의 `he`와 다릅니다 (372019 한 장만 겹침). CKKS 48,000쌍 실험과 보고서 표 4의 시간 측정은 `he_eval_ids.txt` 기준입니다.

### 3. 특징 생성 → `features/`, `features_dev/`

제출된 `features/`, `features_dev/`는 Windows PC에서 만든 기준값이고, Go 결과와 `results/`의 모든 값이 이 파일에서 나왔습니다. **덮어쓰지 마세요.** 다시 만들어 보려면 `--out`으로 다른 폴더를 지정합니다 (`--out`을 빼면 `features/`에 씁니다). `--clean`은 출력 폴더의 `reference/`, `query/`, `manifest.json`을 지우고 새로 만듭니다.

`python/` 폴더에서 실행합니다.

```bash
# 개발용 5장 × 변형 10종, Reference 5장 (파일 220개, 1초 미만) → features_dev/와 같은 구성
python generate_features.py --clean --distortions all --out ../features_rerun_dev

# 전체 실험: 평가 100장 × 변형 10종, Reference 120장 (파일 4,480개, 약 15초) → features/와 같은 구성
python generate_features.py --clean --query-subset eval --reference-subset reference --distortions all --out ../features_rerun
```

같은 라이브러리 버전이라도 OS·CPU가 다르면 특징 값의 마지막 비트가 다를 수 있습니다 (2026-11-25, Linux 서버에서 전체를 다시 실행해 비교).

- Linux 서버에서 다시 만들면 OpenCV float64 `GaussianBlur`의 마지막 비트가 달라집니다. 이 연산을 쓰는 blur 변형과 모든 Edge 특징이 해당되며, 최대 차이는 4.4e-16입니다. MSE는 최대 1.1e-16 달라지지만, Top-1·정답 순위·검색된 Reference는 4,000개 Query 모두 같습니다.
- 같은 `features/`를 입력으로 쓰면 `plaintext_*.csv`, `dev_plaintext_mse.csv`는 Windows와 Linux에서 바이트 단위로 같고, `analysis_*.csv`는 줄바꿈(Windows CRLF, Linux LF)만 다릅니다.

생성한 특징 검사 (BSDS500 필요):

```bash
python test_distortions.py      # 변형 성질 21개 → "21/21 passed"
python check_features.py --features ../features_dev --no-figure --out-csv ../results/rerun/dev_plaintext_mse.csv
                                # 스키마, 재계산 일치, identity 자기 MSE = 0 → "모든 검사 통과"
```

- `check_features.py`는 저장된 특징을 이미지에서 다시 계산해 비트 단위로 비교합니다. 특징을 만든 PC가 아닌 곳(예: Linux 서버)에서 제출된 `features/`, `features_dev/`를 검사할 때는 `--no-recompute`를 붙이세요.
- 기본 출력 경로가 `results/dev_plaintext_mse.csv`, `results/figures/dev_*.png`라서 위처럼 다른 경로를 지정해야 기존 결과가 유지됩니다. 전체 `features/` 검사는 `--features ../features`로 실행합니다 (28초).

## 실행 방법

- Python 스크립트는 기본 출력 경로(`results/`, `features/`)의 파일을 **덮어씁니다.**
- Go 테스트는 출력 경로가 이미 있으면 **실패하고**, 출력 경로를 주지 않으면 **SKIP**됩니다.
- 아래 예시는 확인용 결과를 모두 `results/rerun/`에 씁니다. 제출된 결과와 비교할 수 있고, 지워도 됩니다.

### Python (`python/` 폴더에서 실행)

인터프리터는 Windows `..\.venv\Scripts\python.exe`, Linux `../.venv-linux/bin/python`입니다. 아래에서는 `python`으로 줄여 씁니다.

```bash
# A-6 평문 MSE 검색: 특징 4종 × 1,000 Query × 120 Reference = 480,000쌍 (약 4초, BSDS500 불필요)
python plaintext_experiment.py --out-dir ../results/rerun

# A-7 통계·그래프 (약 7초, 실패 사례 그림만 BSDS500 필요)
python analysis.py --retrieval ../results/rerun/plaintext_retrieval.csv --out-dir ../results/rerun
```

`plaintext_*.csv` 3개, `analysis_*.csv` 5개, `figures/fig_*.png` 4개가 생깁니다. 콘솔에 출력되는 Top-1 표의 `all` 행이 `0.992 0.998 0.831 0.811`이면 제출된 결과와 같습니다. `--out-dir`, `--retrieval`을 빼면 `results/`의 제출 결과를 다시 만듭니다.

#### 전처리·특징 추출 시간 (BSDS500 필요)

```bash
python preprocess_timing.py --cpu 11 --out-dir ../results/rerun    # splits.json의 he 10장
```

보고서 표 4의 값은 CKKS 실험과 같은 `he_eval_ids.txt` 10장으로 잰 것입니다. 이 측정은 **프로젝트 루트**에서 실행하고, 결과는 `results/preprocess_runtime_he_b_quiet.<임의 문자>/`에 새 폴더로 생깁니다 (Linux 전용). 제출된 `results/preprocess_runtime_he_b_quiet/`는 이렇게 만든 폴더에서 임의 문자를 뗀 것입니다.

```bash
.venv-linux/bin/python python/rerun_preprocess_timing.py --cpu 11
```

시간 측정은 한가한 코어 하나에 고정해서 실행합니다. 하이퍼스레딩 짝 코어(cpu11의 짝은 cpu27)도 한가한 코어를 고르세요.

- 고정하지 않으면 같은 측정의 중앙값이 실행마다 ±15~20% 달라집니다. 이 서버는 CPU 소켓이 2개(NUMA 노드 2개)이고 CPU 절전 설정이 `powersave`이기 때문입니다.
- 스크립트는 측정 전에 3초 동안 같은 작업을 미리 돌리고, 네 조합을 번갈아 측정합니다.
- `--cpu`를 주면 그 코어에 고정한 상태로 프로세스를 처음부터 다시 시작해, 메모리도 같은 NUMA 노드에 잡히게 합니다. `--cpu`는 Linux 전용이므로 Windows에서는 빼고 실행합니다.

### Go (`go/` 폴더에서 실행)

테스트가 `../features`, `../features_dev`, `../results/he_eval_ids.txt`를 상대경로로 읽으므로 반드시 `go/` 폴더에서 실행합니다.

#### 빌드 결과물 (`go/bin/`)

| 파일 | 만드는 명령 | 내용 |
|---|---|---|
| `private-image-similarity` (`.exe`) | `go build` | `main.go` 명령행 프로그램 |
| `private-image-similarity.test` (`.test.exe`) | `go test -c` | `*_test.go`의 테스트 5개와 벤치마크 1개를 담은 테스트 실행 파일 |

`bin/linux-amd64/`와 `bin/windows-amd64/`에 각각 있습니다. Go 1.24.0으로 `-trimpath`, `CGO_ENABLED=0` 빌드했으므로 다른 라이브러리 없이 단독으로 실행됩니다. 다시 빌드하려면 아래 명령을 씁니다.

```bash
# Linux·macOS: bin/ 아래 4개를 모두 다시 만듦 (Windows용은 교차 컴파일)
./build.sh
```

```powershell
# Windows (PowerShell)
go build -trimpath -o bin\windows-amd64\private-image-similarity.exe .
go test -c -trimpath -o bin\windows-amd64\private-image-similarity.test.exe .
```

빌드하지 않고 소스에서 바로 실행하려면 아래 명령의 실행 파일 대신 `go run .`, `go test`를 씁니다.

#### 명령행 프로그램: 쿼리 1개와 Reference 비교

쿼리 JSON 1개를 CKKS로 암호화한 뒤 각 Reference JSON과 암호문 MSE를 계산하고, 복호화한 값을 평문 MSE와 비교합니다.

```bash
# Linux
./bin/linux-amd64/private-image-similarity ../features_dev/query/pixel_16/140075__blur_2.json ../features_dev/reference/pixel_16/*.json
```

```powershell
# Windows (PowerShell은 *.json을 펼치지 않으므로 Get-ChildItem으로 파일 목록을 넘김)
.\bin\windows-amd64\private-image-similarity.exe ..\features_dev\query\pixel_16\140075__blur_2.json (Get-ChildItem ..\features_dev\reference\pixel_16\*.json).FullName
```

출력 예:

```text
특징 = pixel_16 (256차원)
합산 슬롯 수 = 4096
140075__identity.json  평문=0.0003639119  CKKS=0.0003636133  오차=2.986e-07
176019__identity.json  평문=0.0409669054  CKKS=0.0409672606  오차=3.552e-07
187029__identity.json  평문=0.0434435814  CKKS=0.0434434104  오차=1.710e-07
27059__identity.json  평문=0.0693937268  CKKS=0.0693937394  오차=1.263e-08
76002__identity.json  평문=0.0987591768  CKKS=0.0987592308  오차=5.402e-08

비교한 기준 수 = 5
평문 Top-1 = 140075__identity.json (0.0003639119)
CKKS Top-1 = 140075__identity.json (0.0003636133)
Top-1 일치 = true
최대 절대 오차 = 3.552e-07
```

- 실행할 때마다 새 키와 암호화 잡음을 쓰므로 CKKS 값의 끝자리는 매번 달라집니다.
- 파일 경로 앞에 `-partial`을 주면 전체 4,096 슬롯 대신 벡터 길이(256 또는 1,024)만큼만 합산합니다.
- 쿼리와 Reference의 `feature_type`, `resolution`, `dimension`이 다르면 멈춥니다.

#### 테스트 실행 파일

각 테스트는 결과를 저장할 경로를 플래그로 받아야 실행됩니다. 플래그 없이 실행하면 모두 SKIP되고 PASS로 끝납니다.

| 테스트 | 출력 플래그 | 입력 | 측정 내용 | 시간* | 제출된 결과 |
|---|---|---|---|---:|---|
| `TestAccuracyCSV` | `-accuracy-dir <새 폴더>` | `features_dev/` 5장: 50 Query × 5 Reference × 특징 4종 = 1,000쌍 | 평문·CKKS MSE, 절대·상대 오차, Top-1 일치율 | 14초 | `results/accuracy_dev/` |
| `TestAccuracyCSV` + `-accuracy-ids ../results/he_eval_ids.txt` | `-accuracy-dir <새 폴더>` | `features/` HE 10장: 100 Query × 120 Reference × 특징 4종 = 48,000쌍 | 위와 같음 | 약 9분 | `results/accuracy_eval/` |
| `TestMatchedTimingCSV` | `-matched-timing-results <새 CSV>` | `features/` HE 10장 identity, Reference는 목록의 다음 ID (순환) | 평문 MSE, 인코딩·암호화, 서버 MSE(full/partial), 복호화 시간 | 37초 | `results/matched_timing/go_timing.csv` |
| `TestSlotSumRuntimeCSV` | `-runtime-results <새 CSV>` | `features_dev/` 5장 × blur_2·noise_005 | 서버 MSE 시간, full vs partial 합산 | 35초 | `results/runtime_results.csv` |
| `TestStageRuntimeCSV` | `-stage-runtime <새 CSV>` | `features_dev/` 5장 × blur_2·noise_005 | 평문 MSE, 인코딩·암호화, 복호화 시간 | 4초 | `results/stage_runtime_results.csv` |
| `TestCKKSResourceCSV` | `-resource-results <새 CSV>` | `features_dev/` 140075 (pixel 16·32) | 키 생성·Reference 인코딩 시간, 쿼리·점수 암호문과 평가 키의 직렬화 크기 | 7초 | `results/resource_results.csv` |
| `BenchmarkSlotSum` | 없음 (`-test.bench`) | `features_dev/` 140075 (pixel 16·32) | full vs partial 합산 중앙값·P95 | 2초 | — |

\* Linux 서버(Intel Xeon Gold 5415+)에서 테스트 실행 파일로 잰 시간입니다. 48,000쌍 실행 시간은 `results/peak_memory/peak_memory.csv`에 기록된 값(527초)입니다.

Linux:

```bash
mkdir -p ../results/rerun
T=./bin/linux-amd64/private-image-similarity.test

# 정확도: 개발용 5장 (빠른 확인)
$T -test.v -test.run TestAccuracyCSV -accuracy-dir ../results/rerun/accuracy_dev
# 정확도: HE 10장 최종 실험
$T -test.v -test.run TestAccuracyCSV -accuracy-dir ../results/rerun/accuracy_eval -accuracy-ids ../results/he_eval_ids.txt

# 시간·크기 측정: 한가한 코어 하나에 고정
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
# 나머지 테스트도 Linux 명령에서 taskset -c 11을 빼고 같은 플래그로 실행
```

`go test`로 실행할 때는 `-test.` 접두사를 빼고 쓰며, 테스트 전용 플래그는 그대로 넘깁니다. `go test`는 기본 제한 시간이 10분이므로 48,000쌍 실행에는 `-timeout 0`을 붙입니다. 테스트 실행 파일은 제한 시간이 없습니다.

```bash
go test -v -run TestAccuracyCSV -accuracy-dir ../results/rerun/accuracy_dev
go test -v -run TestAccuracyCSV -timeout 0 -accuracy-dir ../results/rerun/accuracy_eval -accuracy-ids ../results/he_eval_ids.txt
go test -run '^$' -bench BenchmarkSlotSum
```

- 보고서 표 4의 `go_timing.csv`는 GOMAXPROCS = 1(CSV의 `gomaxprocs` 열)에서 잰 값입니다. Linux에서 `taskset -c 11`로 코어 하나에 고정하면 Go가 GOMAXPROCS를 1로 잡습니다.
- CKKS 키는 실행마다 새로 만들어지므로 CKKS MSE와 오차의 끝자리는 제출된 CSV와 다릅니다. 평문 MSE는 같고, 키가 다른 두 번의 48,000쌍 실행(`accuracy_eval/`, `peak_memory/accuracy/`)에서 Top-1 정확도와 일치율도 모두 같았습니다. 다만 Edge 32의 372019 / blur_4처럼 1·2위 차이(8.05e-8)가 CKKS 오차보다 작은 Query는 키에 따라 일치 여부가 바뀔 수 있습니다.

#### HE 10장 목록 확인 (`prepare_final_accuracy.py`, BSDS500 필요)

```bash
python prepare_final_accuracy.py     # go/ 폴더에서. Python 표준 라이브러리만 사용
```

`features/`의 특징 4종이 평가 100장 × 변형 10종, Reference 120장으로 빠짐없이 있는지 검사합니다. `results/he_eval_ids.txt`가 있으면 그 목록을 그대로 쓰고, 없을 때만 `random.Random(2026)`으로 10장을 뽑아 저장합니다. 기존 목록을 쓰면 마지막에 `선택된 원본 ID: 120003, 130066, 163096, 196062, 279005, 289011, 334025, 372019, 41006, 45000`이 출력됩니다.

## 결과 파일 (`results/`)

### 평문 실험·전처리 시간 (Python)

| 파일 | 내용 |
|---|---|
| `plaintext_results.csv` | 모든 Query × Reference 평문 MSE 480,000행 (`repr`로 저장해 float64 손실 없음), `is_genuine` 열 포함 |
| `plaintext_results_he.csv` | 위 파일에서 `splits.json`의 HE 10장 부분집합 48,000행. CKKS 실험의 HE 10장(`he_eval_ids.txt`)과는 다른 쌍이므로, CKKS 결과와 비교할 때는 `plaintext_results.csv`에서 고르거나 Go 결과의 `go_plain_mse`를 쓸 것 |
| `plaintext_retrieval.csv` | Query별 요약 4,000행: 정답 MSE, Top-1/2, 정답 순위, margin, ratio, `top12_gap` |
| `analysis_genuine_mse.csv` | 변형별 정답 MSE 평균·표준편차·사분위·95% 구간, ratio 중앙값 |
| `analysis_top1.csv` | 특징×해상도×변형별 Top-1과 95% 구간 |
| `analysis_top1_paired.csv` | Pixel vs Edge, 16 vs 32 짝지은 비교 (McNemar, paired bootstrap) |
| `analysis_rank_stability.csv` | CKKS 최대 오차 ε별로 1·2위가 뒤바뀔 수 있는 Query 수 |
| `analysis_failures.csv` | 검색 실패 368건 |
| `preprocess_runtime.csv` | 전처리·특징 추출 시간 Median/P95 (HE 10장 × 3 warm-up + 30회, 단일 스레드). B의 암호문 측정과 같은 CPU에서 재기 위해 Linux 서버(Intel Xeon Gold 5415+, cpu11 고정)에서 측정함. 같은 측정을 반복해도 중앙값 차이 ±2.5% 이내. 측정 환경은 `preprocess_runtime_env.json` 참고 |
| `preprocess_runtime_he_b_quiet/` | 같은 측정을 B가 암호문 실험에 쓴 HE 10장(`he_eval_ids.txt`, manifest의 `he_ids`와 다름)으로 다시 잰 값 (2026-11-26 09:50 UTC, cpu11 고정, 서버가 한가할 때). **보고서 표 4에 쓴 값.** 09:37에 같은 조건으로 잰 `preprocess_runtime_he_b_quiet.ot7l04qe/`와 합계 중앙값 차이 1.1–2.9% |
| `preprocess_runtime_he_b/` | 같은 10장을 다른 실험이 동시에 돌던 때 cpu27에서 잰 값 (실행 간 차이 최대 약 ±10%). 참고용. `checks/`의 A·B 목록 대조 측정 결과: 같은 조건에서 B 목록이 3–7% 빠름 |
| `preprocess_runtime_windows*.csv/json` | 위 측정의 이전 버전 (Windows PC, AMD Zen 4). 이전 방식(pre-warm 없음, 조합별로 몰아서 측정, 코어 고정 없음)으로 쟀으므로 서버 측정값과 직접 비교하지 말 것 |
| `dev_plaintext_mse.csv` | 개발용 5장의 평문 MSE (B 연동 테스트 기준값) |
| `figures/fig_mse_boxplot.png` | 변형별 정답 MSE 분포 + 가장 가까운 다른 이미지와의 MSE |
| `figures/fig_mse_strength.png` | 변형 강도(noise·blur·shift)에 따른 MSE, ratio |
| `figures/fig_top1_accuracy.png` | Top-1 정확도와 95% 구간 |
| `figures/fig_failure_cases.png` | 검색 실패 사례 (Query, 잘못 찾은 Reference, 실제 원본) |
| `figures/eval_*.png`, `figures/dev_*.png` | 특징 시각화, 한 이미지의 변형 10종 |

통계는 평가 원본 100장을 표본 단위로 합니다. 변형별 Top-1은 Wilson 구간(n = 100), 여러 변형을 묶은 값은 원본 단위 cluster bootstrap 구간을 씁니다. Pixel과 Edge는 MSE 척도가 다르므로 Top-1, 정답 순위, ratio(정답 MSE / 가장 가까운 오답 MSE, 1 미만이면 검색 성공)로 비교합니다.

### CKKS 실험 (Go)

| 파일 | 만든 테스트 | 내용 |
|---|---|---|
| `he_eval_ids.txt` | `go/prepare_final_accuracy.py` | CKKS 실험의 HE 10장 |
| `accuracy_eval/encrypted_results.csv` | `TestAccuracyCSV` + `-accuracy-ids` | HE 10장 48,000쌍의 Go 평문 MSE(`go_plain_mse`), CKKS MSE, 절대·상대 오차 (상대 오차는 평문 MSE ≥ 1e-6인 쌍만) |
| `accuracy_eval/accuracy_summary.csv` | 위와 같음 | 특징별 MAE, 최대 절대 오차, RMSE, 평균 상대 오차, 평문·CKKS Top-1, Top-1 일치율 |
| `accuracy_dev/` | `TestAccuracyCSV` | 같은 형식, 개발용 5장 1,000쌍 |
| `matched_timing/go_timing.csv` | `TestMatchedTimingCSV` | HE 10장 기준 평문 MSE, 인코딩·암호화, 서버 MSE(full/partial), 복호화 시간 Median/P95 (GOMAXPROCS = 1). **보고서 표 4에 쓴 값** |
| `runtime_results.csv` | `TestSlotSumRuntimeCSV` | 서버 MSE 시간, full(4,096 슬롯) vs partial(벡터 길이) 합산 (개발용 5장) |
| `stage_runtime_results.csv` | `TestStageRuntimeCSV` | 평문 MSE, 인코딩·암호화, 복호화 시간 (개발용 5장) |
| `resource_results.csv` | `TestCKKSResourceCSV` | 키 생성·Reference 인코딩 시간, 쿼리·점수 암호문과 평가 키의 직렬화 크기 |
| `peak_memory/` | `TestAccuracyCSV` + `-accuracy-ids` | 48,000쌍 실행 시간(527초)과 최대 메모리(RSS 110 MiB). `accuracy/`는 그 실행의 결과 CSV (키가 달라 CKKS 값 끝자리가 `accuracy_eval/`과 다름) |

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
