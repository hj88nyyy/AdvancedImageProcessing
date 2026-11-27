package main

import (
	"encoding/csv"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"
)

var runtimeResultsPath = flag.String(
	"runtime-results", "", "서버 연산 시간 결과를 저장할 CSV 경로",
)

type runtimePair struct {
	query     []float64
	reference []float64
}

func TestSlotSumRuntimeCSV(t *testing.T) {
	if *runtimeResultsPath == "" {
		t.Skip("-runtime-results로 CSV 경로를 지정하세요")
	}
	if _, err := os.Lstat(*runtimeResultsPath); err == nil {
		t.Fatalf("결과 파일이 이미 있습니다. 새 경로를 지정하세요 (%s)", *runtimeResultsPath)
	} else if !os.IsNotExist(err) {
		t.Fatal(err)
	}

	const warmups = 3
	const repeats = 30

	features := []string{"pixel_16", "edge_16", "pixel_32", "edge_32"}
	imageIDs := []string{"140075", "176019", "187029", "27059", "76002"}
	distortions := []string{"blur_2", "noise_005"}

	// 측정을 시작하기 전에 네 특징의 입력 파일을 모두 읽고 검증한다.
	inputs := make(map[string][]runtimePair, len(features))
	for _, feature := range features {
		inputs[feature] = loadRuntimePairs(t, feature, imageIDs, distortions)
	}

	rows := [][]string{{
		"feature", "dimension", "sum_mode", "sum_slots",
		"pairs", "warmup_per_pair", "repeats_per_pair", "samples",
		"median_ms", "p95_ms",
	}}

	for _, feature := range features {
		pairs := inputs[feature]
		dimension := len(pairs[0].query)
		var samples [2][]time.Duration
		var fullSlots int

		for _, pair := range pairs {
			prepared, err := prepareCKKSQuery(pair.query, false)
			if err != nil {
				t.Fatalf("%s 쿼리 준비: %v", feature, err)
			}
			referencePlaintext, err := encodeForMSE(
				prepared.evaluator.Encoder, prepared.params, pair.reference,
			)
			if err != nil {
				t.Fatalf("%s 기준 인코딩: %v", feature, err)
			}

			fullSlots = prepared.sumSlots
			slotCounts := [2]int{fullSlots, dimension}

			for round := 0; round < warmups+repeats; round++ {
				for offset := range slotCounts {
					// 어느 방식이 먼저 실행되는지 매 라운드 바꾼다.
					mode := (round + offset) % len(slotCounts)

					start := time.Now()
					_, err := evaluateEncodedMSE(
						prepared.evaluator,
						prepared.ciphertext,
						referencePlaintext,
						slotCounts[mode],
					)
					elapsed := time.Since(start)

					if err != nil {
						t.Fatalf("%s 슬롯 %d개 평가: %v", feature, slotCounts[mode], err)
					}
					if round >= warmups {
						samples[mode] = append(samples[mode], elapsed)
					}
				}
			}
		}

		slotCounts := [2]int{fullSlots, dimension}
		for mode, name := range [2]string{"full", "partial"} {
			times := samples[mode]
			slices.Sort(times)

			n := len(times)
			median := (times[(n-1)/2] + times[n/2]) / 2
			p95 := times[int(math.Ceil(0.95*float64(n)))-1]

			medianMS := fmt.Sprintf("%.4f", float64(median)/float64(time.Millisecond))
			p95MS := fmt.Sprintf("%.4f", float64(p95)/float64(time.Millisecond))

			rows = append(rows, []string{
				feature, strconv.Itoa(dimension), name, strconv.Itoa(slotCounts[mode]),
				strconv.Itoa(len(pairs)), strconv.Itoa(warmups), strconv.Itoa(repeats),
				strconv.Itoa(n), medianMS, p95MS,
			})
			t.Logf("%s/%s  samples=%d  median=%s ms  P95=%s ms",
				feature, name, n, medianMS, p95MS)
		}
	}

	if err := writeRuntimeCSV(*runtimeResultsPath, rows); err != nil {
		t.Fatal(err)
	}
	t.Logf("CSV 저장 완료: %s", *runtimeResultsPath)
}

func loadRuntimePairs(
	t *testing.T, feature string, imageIDs, distortions []string,
) []runtimePair {
	t.Helper()

	root := filepath.Join("..", "features_dev")
	pairs := make([]runtimePair, 0, len(imageIDs)*len(distortions))

	for _, id := range imageIDs {
		referencePath := filepath.Join(root, "reference", feature, id+"__identity.json")
		reference, err := loadFeature(referencePath)
		if err != nil {
			t.Fatal(err)
		}

		for _, distortion := range distortions {
			queryPath := filepath.Join(root, "query", feature, id+"__"+distortion+".json")
			query, err := loadFeature(queryPath)
			if err != nil {
				t.Fatal(err)
			}
			if fmt.Sprintf("%s_%d", query.FeatureType, query.Resolution) != feature ||
				query.FeatureType != reference.FeatureType ||
				query.Resolution != reference.Resolution ||
				query.Dimension != reference.Dimension ||
				(len(pairs) > 0 && query.Dimension != len(pairs[0].query)) {
				t.Fatalf("특징 설정 또는 벡터 길이 불일치 (%s, %s)", queryPath, referencePath)
			}

			pairs = append(pairs, runtimePair{
				query:     query.Values,
				reference: reference.Values,
			})
		}
	}
	return pairs
}

func writeRuntimeCSV(path string, rows [][]string) error {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	writeErr := csv.NewWriter(file).WriteAll(rows)
	if err := errors.Join(writeErr, file.Close()); err != nil {
		return errors.Join(err, os.Remove(path))
	}
	return nil
}
