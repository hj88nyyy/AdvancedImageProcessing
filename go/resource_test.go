package main

import (
	"encoding"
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

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

var resourceResultsPath = flag.String("resource-results", "", "CKKS 키 및 직렬화 측정 CSV 경로")

type resourceOperation struct {
	name            string
	ciphertextLevel string
	run             func() (int, error)
}

func TestCKKSResourceCSV(t *testing.T) {
	if *resourceResultsPath == "" {
		t.Skip("-resource-results에 새 CSV 경로를 지정하세요")
	}
	if _, err := os.Lstat(*resourceResultsPath); err == nil {
		t.Fatalf("결과 파일이 이미 있습니다 (%s)", *resourceResultsPath)
	} else if !os.IsNotExist(err) {
		t.Fatal(err)
	}

	const warmups = 3
	const repeats = 30
	modes := []struct {
		name    string
		partial bool
	}{
		{name: "full"},
		{name: "partial", partial: true},
	}
	rows := [][]string{{
		"feature", "dimension", "sum_mode", "sum_slots", "stage", "ciphertext_level",
		"warmups", "samples", "median_us", "p95_us", "serialized_bytes",
	}}

	for _, feature := range []string{"pixel_16", "pixel_32"} {
		queryPath := filepath.Join("..", "features_dev", "query", feature, "140075__blur_2.json")
		referencePath := filepath.Join("..", "features_dev", "reference", feature, "140075__identity.json")
		query, err := loadFeature(queryPath)
		if err != nil {
			t.Fatal(err)
		}
		reference, err := loadFeature(referencePath)
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprintf("%s_%d", query.FeatureType, query.Resolution) != feature ||
			query.FeatureType != reference.FeatureType ||
			query.Resolution != reference.Resolution ||
			query.Dimension != reference.Dimension {
			t.Fatalf("%s 쿼리와 기준 특징이 일치하지 않습니다", feature)
		}

		for _, mode := range modes {
			prepared, err := prepareCKKSQuery(query.Values, mode.partial)
			if err != nil {
				t.Fatalf("%s/%s 쿼리 준비: %v", feature, mode.name, err)
			}
			score, err := evaluateEncryptedMSE(
				prepared.evaluator, prepared.ciphertext, reference.Values, prepared.sumSlots,
			)
			if err != nil {
				t.Fatalf("%s/%s 점수 준비: %v", feature, mode.name, err)
			}
			keys, ok := prepared.evaluator.EvaluationKeySet.(*rlwe.MemEvaluationKeySet)
			if !ok {
				t.Fatal("평가 키 구현을 확인하세요")
			}
			galoisElements := prepared.params.GaloisElementsForInnerSum(1, prepared.sumSlots)
			keygen := rlwe.NewKeyGenerator(prepared.params)

			operations := []resourceOperation{
				{name: "key_generation", run: func() (int, error) {
					secretKey := keygen.GenSecretKeyNew()
					relinKey := keygen.GenRelinearizationKeyNew(secretKey)
					galoisKeys := keygen.GenGaloisKeysNew(galoisElements, secretKey)
					runtime.KeepAlive(relinKey)
					runtime.KeepAlive(galoisKeys)
					return 0, nil
				}},
				{name: "reference_encoding", run: func() (int, error) {
					_, err := encodeForMSE(prepared.evaluator.Encoder, prepared.params, reference.Values)
					return 0, err
				}},
				{
					name: "serialize_query_ciphertext", ciphertextLevel: strconv.Itoa(prepared.ciphertext.Level()),
					run: serializeResource(prepared.ciphertext),
				},
				{
					name: "serialize_score_ciphertext", ciphertextLevel: strconv.Itoa(score.Level()),
					run: serializeResource(score),
				},
				{name: "serialize_evaluation_keys", run: serializeResource(keys)},
			}
			for _, operation := range operations {
				label := feature + "/" + mode.name + "/" + operation.name
				median, p95, bytes := measureResourceOperation(t, label, operation.run, warmups, repeats)
				medianUS := fmt.Sprintf("%.3f", float64(median)/float64(time.Microsecond))
				p95US := fmt.Sprintf("%.3f", float64(p95)/float64(time.Microsecond))
				byteText := ""
				if bytes > 0 {
					byteText = strconv.Itoa(bytes)
				}
				rows = append(rows, []string{
					feature, strconv.Itoa(query.Dimension), mode.name, strconv.Itoa(prepared.sumSlots),
					operation.name, operation.ciphertextLevel, strconv.Itoa(warmups), strconv.Itoa(repeats),
					medianUS, p95US, byteText,
				})
				t.Logf("%s median=%s us P95=%s us bytes=%d", label, medianUS, p95US, bytes)
			}
		}
	}

	if err := writeRuntimeCSV(*resourceResultsPath, rows); err != nil {
		t.Fatal(err)
	}
	t.Logf("CSV 저장 완료: %s", *resourceResultsPath)
}

func serializeResource(value encoding.BinaryMarshaler) func() (int, error) {
	return func() (int, error) {
		encoded, err := value.MarshalBinary()
		return len(encoded), err
	}
}

func measureResourceOperation(
	t *testing.T, label string, run func() (int, error), warmups, repeats int,
) (time.Duration, time.Duration, int) {
	t.Helper()
	times := make([]time.Duration, 0, repeats)
	var serializedBytes int
	for round := 0; round < warmups+repeats; round++ {
		start := time.Now()
		bytes, err := run()
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("%s: %v", label, err)
		}
		if round >= warmups {
			times = append(times, elapsed)
			serializedBytes = bytes
		}
	}
	slices.Sort(times)
	n := len(times)
	median := (times[(n-1)/2] + times[n/2]) / 2
	p95 := times[int(math.Ceil(0.95*float64(n)))-1]
	return median, p95, serializedBytes
}
