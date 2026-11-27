package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func BenchmarkSlotSum(b *testing.B) {
	for _, feature := range []string{"pixel_16", "pixel_32"} {
		b.Run(feature, func(b *testing.B) {
			queryPath := filepath.Join(
				"..", "features_dev", "query", feature, "140075__blur_2.json",
			)
			referencePath := filepath.Join(
				"..", "features_dev", "reference", feature, "140075__identity.json",
			)

			query, err := loadFeature(queryPath)
			if err != nil {
				b.Fatal(err)
			}
			reference, err := loadFeature(referencePath)
			if err != nil {
				b.Fatal(err)
			}
			if query.FeatureType != reference.FeatureType ||
				query.Resolution != reference.Resolution ||
				query.Dimension != reference.Dimension {
				b.Fatal("쿼리와 기준의 특징 설정이 다릅니다")
			}

			prepared, err := prepareCKKSQuery(query.Values, false)
			if err != nil {
				b.Fatal(err)
			}
			referencePlaintext, err := encodeForMSE(
				prepared.evaluator.Encoder, prepared.params, reference.Values,
			)
			if err != nil {
				b.Fatal(err)
			}

			modes := []struct {
				name  string
				slots int
			}{
				{name: "full", slots: prepared.params.MaxSlots()},
				{name: "partial", slots: query.Dimension},
			}

			for _, mode := range modes {
				b.Run(mode.name, func(b *testing.B) {
					for i := 0; i < 3; i++ {
						if _, err := evaluateEncodedMSE(
							prepared.evaluator, prepared.ciphertext, referencePlaintext, mode.slots,
						); err != nil {
							b.Fatal(err)
						}
					}

					samples := make([]time.Duration, 0, b.N)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						start := time.Now()
						_, err := evaluateEncodedMSE(
							prepared.evaluator, prepared.ciphertext, referencePlaintext, mode.slots,
						)
						elapsed := time.Since(start)
						if err != nil {
							b.Fatal(err)
						}
						samples = append(samples, elapsed)
					}
					b.StopTimer()

					slices.Sort(samples)
					n := len(samples)
					median := (samples[(n-1)/2] + samples[n/2]) / 2
					p95 := samples[int(math.Ceil(0.95*float64(n)))-1]

					b.ReportMetric(float64(median)/float64(time.Millisecond), "median-ms")
					b.ReportMetric(float64(p95)/float64(time.Millisecond), "p95-ms")
				})
			}
		})
	}
}
