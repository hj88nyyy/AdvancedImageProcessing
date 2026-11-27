package main

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func evaluateEncryptedMSE(
	evaluator *ckks.Evaluator,
	encryptedQuery *rlwe.Ciphertext,
	reference []float64,
	sumSlots int,
) (*rlwe.Ciphertext, error) {
	params := *evaluator.GetParameters()
	plaintext, err := encodeForMSE(evaluator.Encoder, params, reference)
	if err != nil {
		return nil, fmt.Errorf("기준 벡터 인코딩: %w", err)
	}
	return evaluateEncodedMSE(evaluator, encryptedQuery, plaintext, sumSlots)
}

func evaluateEncodedMSE(
	evaluator *ckks.Evaluator,
	encryptedQuery *rlwe.Ciphertext,
	reference *rlwe.Plaintext,
	sumSlots int,
) (*rlwe.Ciphertext, error) {
	difference, err := evaluator.SubNew(encryptedQuery, reference)
	if err != nil {
		return nil, fmt.Errorf("벡터 차이 계산: %w", err)
	}

	squared, err := evaluator.MulRelinNew(difference, difference)
	if err != nil {
		return nil, fmt.Errorf("제곱 및 재선형화: %w", err)
	}
	if err := evaluator.Rescale(squared, squared); err != nil {
		return nil, fmt.Errorf("리스케일링: %w", err)
	}

	params := *evaluator.GetParameters()
	sum := ckks.NewCiphertext(params, 1, squared.Level())
	if err := evaluator.InnerSum(squared, 1, sumSlots, sum); err != nil {
		return nil, fmt.Errorf("슬롯 합산: %w", err)
	}
	return sum, nil
}
