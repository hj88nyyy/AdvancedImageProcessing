package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"path/filepath"
)

func main() {
	partial := flag.Bool("partial", false, "실제 벡터 길이만큼 슬롯 합산")
	flag.Parse()
	args := flag.Args()

	if len(args) < 2 {
		log.Fatal("사용법: go run . [-partial] <query.json> <reference.json> [reference.json ...]")
	}

	query, err := loadFeature(args[0])
	if err != nil {
		log.Fatal(err)
	}

	encryptedQuery, err := prepareCKKSQuery(query.Values, *partial)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("특징 = %s_%d (%d차원)\n", query.FeatureType, query.Resolution, query.Dimension)
	fmt.Printf("합산 슬롯 수 = %d\n", encryptedQuery.sumSlots)

	bestPlain, bestCKKS := math.Inf(1), math.Inf(1)
	var bestPlainPath, bestCKKSPath string
	var maxError float64

	for _, path := range args[1:] {
		reference, err := loadFeature(path)
		if err != nil {
			log.Fatal(err)
		}
		if query.FeatureType != reference.FeatureType ||
			query.Resolution != reference.Resolution ||
			query.Dimension != reference.Dimension {
			log.Fatalf("%s: 쿼리와 기준의 특징 설정이 다릅니다", path)
		}

		plain, err := plaintextMSE(query.Values, reference.Values)
		if err != nil {
			log.Fatalf("%s: %v", path, err)
		}
		decrypted, err := encryptedQuery.mse(reference.Values)
		if err != nil {
			log.Fatalf("%s: %v", path, err)
		}

		absoluteError := math.Abs(plain - decrypted)
		maxError = math.Max(maxError, absoluteError)
		fmt.Printf("%s  평문=%.10f  CKKS=%.10f  오차=%.3e\n",
			filepath.Base(path), plain, decrypted, absoluteError)

		if plain < bestPlain {
			bestPlain, bestPlainPath = plain, path
		}
		if decrypted < bestCKKS {
			bestCKKS, bestCKKSPath = decrypted, path
		}
	}

	fmt.Printf("\n비교한 기준 수 = %d\n", len(args)-1)
	fmt.Printf("평문 Top-1 = %s (%.10f)\n", filepath.Base(bestPlainPath), bestPlain)
	fmt.Printf("CKKS Top-1 = %s (%.10f)\n", filepath.Base(bestCKKSPath), bestCKKS)
	fmt.Printf("Top-1 일치 = %t\n", bestPlainPath == bestCKKSPath)
	fmt.Printf("최대 절대 오차 = %.3e\n", maxError)
}
