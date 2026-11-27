#!/usr/bin/env bash
# Go 실행 파일과 테스트 실행 파일을 bin/<OS>-<ARCH>/ 에 만든다.
#   private-image-similarity[.exe]       go build 결과 (쿼리 1개 vs 기준 여러 개, 평문·CKKS MSE 비교)
#   private-image-similarity.test[.exe]  go test -c 결과 (*_test.go 의 정확도·시간·자원 측정)
# 사용법: go/ 폴더에서 ./build.sh
set -euo pipefail
cd "$(dirname "$0")"

name=private-image-similarity
for target in linux/amd64 windows/amd64; do
    os=${target%/*}
    arch=${target#*/}
    ext=""
    if [ "$os" = windows ]; then ext=".exe"; fi
    out="bin/${os}-${arch}"
    mkdir -p "$out"
    # -trimpath: 빌드한 PC의 절대경로를 실행 파일에 남기지 않는다.
    GOOS=$os GOARCH=$arch CGO_ENABLED=0 go build -trimpath -o "$out/$name$ext" .
    GOOS=$os GOARCH=$arch CGO_ENABLED=0 go test -c -trimpath -o "$out/$name.test$ext" .
done
ls -l bin/*/
