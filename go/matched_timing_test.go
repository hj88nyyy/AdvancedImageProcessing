package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"
)

var matchedTimingPath = flag.String("matched-timing-results", "", "HE 10장 기준 시간 측정 CSV 경로")

func TestMatchedTimingCSV(t *testing.T) {
	if *matchedTimingPath == "" {
		t.Skip("-matched-timing-results에 새 CSV 경로를 지정하세요")
	}
	if _, err := os.Lstat(*matchedTimingPath); err == nil {
		t.Fatalf("결과 파일이 이미 있습니다 (%s)", *matchedTimingPath)
	} else if !os.IsNotExist(err) {
		t.Fatal(err)
	}

	const warmups = 3
	const repeats = 30
	const plaintextCalls = 100
	const referenceRule = "next_he_id_cyclic"
	const (
		plaintextStage = iota
		encodeEncryptStage
		fullMSEStage
		partialMSEStage
		decryptDecodeStage
	)
	dataset := loadAccuracyDataset(t, "../results/he_eval_ids.txt")
	ids := dataset.selectedIDs
	features := []string{"pixel_16", "edge_16", "pixel_32", "edge_32"}
	inputs := make(map[string][]runtimePair, len(features))
	for _, feature := range features {
		inputs[feature] = loadMatchedTimingPairs(t, dataset.root, feature, ids)
	}

	session, err := newCKKSSession(0)
	if err != nil {
		t.Fatal(err)
	}
	rows := [][]string{{
		"feature", "dimension", "query_condition", "reference_rule", "stage", "sum_mode", "sum_slots",
		"pairs", "warmup_per_pair", "repeats_per_pair", "samples", "calls_per_sample", "gomaxprocs",
		"median_ms", "p95_ms",
	}}
	t.Logf("원본 HE 쿼리 %d장, %s 기준 선택, GOMAXPROCS=%d", len(ids), referenceRule, runtime.GOMAXPROCS(0))

	for _, feature := range features {
		pairs := inputs[feature]
		dimension := len(pairs[0].query)
		stages := [...]struct {
			name  string
			mode  string
			slots int
			calls int
		}{
			plaintextStage:     {name: "plaintext_mse", calls: plaintextCalls},
			encodeEncryptStage: {name: "encode_encrypt", calls: 1},
			fullMSEStage:       {name: "server_mse", mode: "full", slots: session.sumSlots, calls: 1},
			partialMSEStage:    {name: "server_mse", mode: "partial", slots: dimension, calls: 1},
			decryptDecodeStage: {name: "decrypt_decode", calls: 1},
		}
		var samples [len(stages)][]time.Duration
		for _, pair := range pairs {
			query, err := session.encryptQuery(pair.query)
			if err != nil {
				t.Fatalf("%s 기준 쿼리 암호화: %v", feature, err)
			}
			reference, err := encodeForMSE(session.evaluator.Encoder, session.params, pair.reference)
			if err != nil {
				t.Fatalf("%s 기준 벡터 인코딩: %v", feature, err)
			}
			score, err := evaluateEncodedMSE(session.evaluator, query.ciphertext, reference, session.sumSlots)
			if err != nil {
				t.Fatalf("%s 복호화용 점수 준비: %v", feature, err)
			}

			for round := 0; round < warmups+repeats; round++ {
				var lap [len(stages)]time.Duration
				lap[plaintextStage], err = measurePlaintextMSE(pair, plaintextCalls)
				if err != nil {
					t.Fatalf("%s 평문 MSE: %v", feature, err)
				}
				start := time.Now()
				_, err = session.encryptQuery(pair.query)
				lap[encodeEncryptStage] = time.Since(start)
				if err != nil {
					t.Fatalf("%s 쿼리 암호화: %v", feature, err)
				}

				// 같은 암호문과 기준 평문을 사용하고 합산 방식 순서를 번갈아 실행한다.
				order := [2]int{fullMSEStage, partialMSEStage}
				if round%2 != 0 {
					order[0], order[1] = order[1], order[0]
				}
				for _, stage := range order {
					start = time.Now()
					_, err = evaluateEncodedMSE(session.evaluator, query.ciphertext, reference, stages[stage].slots)
					lap[stage] = time.Since(start)
					if err != nil {
						t.Fatalf("%s 서버 MSE %s: %v", feature, stages[stage].mode, err)
					}
				}

				start = time.Now()
				value, err := session.decryptMSE(score)
				lap[decryptDecodeStage] = time.Since(start)
				if err != nil {
					t.Fatalf("%s 점수 복호화: %v", feature, err)
				}
				if math.IsNaN(value) || math.IsInf(value, 0) {
					t.Fatalf("%s 복호화 점수가 유한한 실수가 아닙니다", feature)
				}
				if round >= warmups {
					for i, elapsed := range lap {
						samples[i] = append(samples[i], elapsed)
					}
				}
			}
		}

		for i, stage := range stages {
			times := samples[i]
			slices.Sort(times)
			n := len(times)
			median := (times[(n-1)/2] + times[n/2]) / 2
			p95 := times[int(math.Ceil(0.95*float64(n)))-1]
			medianMS := fmt.Sprintf("%.6f", float64(median)/float64(time.Millisecond))
			p95MS := fmt.Sprintf("%.6f", float64(p95)/float64(time.Millisecond))
			sumSlots := ""
			if stage.slots != 0 {
				sumSlots = strconv.Itoa(stage.slots)
			}
			rows = append(rows, []string{
				feature, strconv.Itoa(dimension), "identity", referenceRule, stage.name, stage.mode, sumSlots,
				strconv.Itoa(len(pairs)), strconv.Itoa(warmups), strconv.Itoa(repeats), strconv.Itoa(n),
				strconv.Itoa(stage.calls), strconv.Itoa(runtime.GOMAXPROCS(0)), medianMS, p95MS,
			})
			t.Logf("%s %s %s median=%s ms p95=%s ms n=%d", feature, stage.name, stage.mode, medianMS, p95MS, n)
		}
	}

	if err := writeRuntimeCSV(*matchedTimingPath, rows); err != nil {
		t.Fatal(err)
	}
	t.Logf("CSV 저장 완료: %s", *matchedTimingPath)
}

func loadMatchedTimingPairs(t *testing.T, root, feature string, ids []string) []runtimePair {
	t.Helper()
	pairs := make([]runtimePair, 0, len(ids))
	for i, id := range ids {
		referenceID := ids[(i+1)%len(ids)]
		queryPath := filepath.Join(root, "query", feature, id+"__identity.json")
		referencePath := filepath.Join(root, "reference", feature, referenceID+"__identity.json")
		query, err := loadFeature(queryPath)
		if err != nil {
			t.Fatal(err)
		}
		reference, err := loadFeature(referencePath)
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprintf("%s_%d", query.FeatureType, query.Resolution) != feature ||
			query.FeatureType != reference.FeatureType || query.Resolution != reference.Resolution ||
			query.Dimension != query.Resolution*query.Resolution || query.Dimension != reference.Dimension ||
			len(query.Values) != query.Dimension || len(reference.Values) != reference.Dimension {
			t.Fatalf("%s 원본 쿼리 %s와 기준 이미지 %s의 특징 규격 불일치", feature, id, referenceID)
		}
		pairs = append(pairs, runtimePair{query: query.Values, reference: reference.Values})
	}
	return pairs
}
