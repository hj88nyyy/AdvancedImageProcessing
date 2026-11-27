package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"
)

var stageRuntimePath = flag.String("stage-runtime", "", "연산 구간별 실행 시간 CSV 경로")

func TestStageRuntimeCSV(t *testing.T) {
	if *stageRuntimePath == "" {
		t.Skip("-stage-runtime에 새 CSV 경로를 지정하세요")
	}
	if _, err := os.Lstat(*stageRuntimePath); err == nil {
		t.Fatalf("결과 파일이 이미 있습니다 (%s)", *stageRuntimePath)
	} else if !os.IsNotExist(err) {
		t.Fatal(err)
	}

	const warmups = 3
	const repeats = 30
	const plaintextCalls = 100

	features := []string{"pixel_16", "edge_16", "pixel_32", "edge_32"}
	imageIDs := []string{"140075", "176019", "187029", "27059", "76002"}
	distortions := []string{"blur_2", "noise_005"}
	inputs := make(map[string][]runtimePair, len(features))
	for _, feature := range features {
		inputs[feature] = loadRuntimePairs(t, feature, imageIDs, distortions)
	}

	session, err := newCKKSSession(0)
	if err != nil {
		t.Fatal(err)
	}
	rows := [][]string{{
		"feature", "dimension", "stage", "pairs", "warmup_per_pair",
		"repeats_per_pair", "samples", "calls_per_sample", "median_us", "p95_us",
	}}
	stages := [...]string{"plaintext_mse", "encode_encrypt", "decrypt_decode"}
	callsPerSample := [...]int{plaintextCalls, 1, 1}

	for _, feature := range features {
		pairs := inputs[feature]
		var samples [len(stages)][]time.Duration
		for _, pair := range pairs {
			prepared, err := session.encryptQuery(pair.query)
			if err != nil {
				t.Fatalf("%s 쿼리 준비: %v", feature, err)
			}
			reference, err := encodeForMSE(session.evaluator.Encoder, session.params, pair.reference)
			if err != nil {
				t.Fatalf("%s 기준 인코딩: %v", feature, err)
			}
			score, err := evaluateEncodedMSE(session.evaluator, prepared.ciphertext, reference, session.sumSlots)
			if err != nil {
				t.Fatalf("%s 복호화용 점수 준비: %v", feature, err)
			}

			for round := 0; round < warmups+repeats; round++ {
				plainTime, err := measurePlaintextMSE(pair, plaintextCalls)
				if err != nil {
					t.Fatalf("%s 평문 MSE: %v", feature, err)
				}

				start := time.Now()
				_, err = session.encryptQuery(pair.query)
				encryptTime := time.Since(start)
				if err != nil {
					t.Fatalf("%s 쿼리 암호화: %v", feature, err)
				}

				start = time.Now()
				decrypted, err := session.decryptMSE(score)
				decryptTime := time.Since(start)
				if err != nil {
					t.Fatalf("%s 점수 복호화: %v", feature, err)
				}
				if math.IsNaN(decrypted) || math.IsInf(decrypted, 0) {
					t.Fatalf("%s 복호화 점수가 유한한 실수가 아닙니다", feature)
				}

				if round >= warmups {
					samples[0] = append(samples[0], plainTime)
					samples[1] = append(samples[1], encryptTime)
					samples[2] = append(samples[2], decryptTime)
				}
			}
		}

		for i, stage := range stages {
			times := samples[i]
			slices.Sort(times)
			n := len(times)
			median := (times[(n-1)/2] + times[n/2]) / 2
			p95 := times[int(math.Ceil(0.95*float64(n)))-1]
			medianUS := fmt.Sprintf("%.3f", float64(median)/float64(time.Microsecond))
			p95US := fmt.Sprintf("%.3f", float64(p95)/float64(time.Microsecond))
			rows = append(rows, []string{
				feature, strconv.Itoa(len(pairs[0].query)), stage, strconv.Itoa(len(pairs)),
				strconv.Itoa(warmups), strconv.Itoa(repeats), strconv.Itoa(n),
				strconv.Itoa(callsPerSample[i]), medianUS, p95US,
			})
			t.Logf("%s/%s samples=%d median=%s us P95=%s us", feature, stage, n, medianUS, p95US)
		}
	}

	if err := writeRuntimeCSV(*stageRuntimePath, rows); err != nil {
		t.Fatal(err)
	}
	t.Logf("CSV 저장 완료: %s", *stageRuntimePath)
}

func measurePlaintextMSE(pair runtimePair, calls int) (time.Duration, error) {
	var checksum float64
	start := time.Now()
	for i := 0; i < calls; i++ {
		value, err := plaintextMSE(pair.query, pair.reference)
		if err != nil {
			return 0, err
		}
		checksum += value
	}
	elapsed := time.Since(start)
	if math.IsNaN(checksum) || math.IsInf(checksum, 0) {
		return 0, fmt.Errorf("평문 MSE가 유한한 실수가 아닙니다")
	}
	return elapsed / time.Duration(calls), nil
}
