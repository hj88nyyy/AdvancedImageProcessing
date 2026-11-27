package main

import (
	"fmt"
	"math"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// A session owns the keys and buffers used for sequential comparisons.
type ckksSession struct {
	params    ckks.Parameters
	sumSlots  int
	encoder   *ckks.Encoder
	encryptor *rlwe.Encryptor
	evaluator *ckks.Evaluator
	decryptor *rlwe.Decryptor
}

type ckksQuery struct {
	*ckksSession
	dimension  int
	ciphertext *rlwe.Ciphertext
}

func encodeForMSE(
	encoder *ckks.Encoder,
	params ckks.Parameters,
	values []float64,
) (*rlwe.Plaintext, error) {
	scaled := make([]float64, params.MaxSlots())
	divisor := math.Sqrt(float64(len(values)))
	for i, value := range values {
		scaled[i] = value / divisor
	}

	plaintext := ckks.NewPlaintext(params, params.MaxLevel())
	if err := encoder.Encode(scaled, plaintext); err != nil {
		return nil, err
	}
	return plaintext, nil
}

// A sumSlots value of zero selects full-slot summation.
func newCKKSSession(sumSlots int) (*ckksSession, error) {
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            13,
		LogQ:            []int{55, 40},
		LogP:            []int{55},
		LogDefaultScale: 40,
	})
	if err != nil {
		return nil, fmt.Errorf("CKKS 파라미터 설정: %w", err)
	}
	if sumSlots == 0 {
		sumSlots = params.MaxSlots()
	}
	if sumSlots < 1 || sumSlots > params.MaxSlots() || sumSlots&(sumSlots-1) != 0 {
		return nil, fmt.Errorf("합산 슬롯 수는 1~%d 사이의 2의 거듭제곱이어야 합니다 (슬롯=%d)",
			params.MaxSlots(), sumSlots)
	}

	keygen := rlwe.NewKeyGenerator(params)
	secretKey := keygen.GenSecretKeyNew()
	relinKey := keygen.GenRelinearizationKeyNew(secretKey)
	galoisKeys := keygen.GenGaloisKeysNew(
		params.GaloisElementsForInnerSum(1, sumSlots), secretKey,
	)
	evaluationKeys := rlwe.NewMemEvaluationKeySet(relinKey, galoisKeys...)

	return &ckksSession{
		params:    params,
		sumSlots:  sumSlots,
		encoder:   ckks.NewEncoder(params),
		encryptor: rlwe.NewEncryptor(params, secretKey),
		evaluator: ckks.NewEvaluator(params, evaluationKeys),
		decryptor: rlwe.NewDecryptor(params, secretKey),
	}, nil
}

func (session *ckksSession) encryptQuery(values []float64) (*ckksQuery, error) {
	dimension := len(values)
	if dimension == 0 || dimension > session.sumSlots {
		return nil, fmt.Errorf("쿼리 벡터 길이 확인 필요 (길이=%d, 합산 슬롯=%d)",
			dimension, session.sumSlots)
	}

	plaintext, err := encodeForMSE(session.encoder, session.params, values)
	if err != nil {
		return nil, fmt.Errorf("쿼리 인코딩: %w", err)
	}
	ciphertext, err := session.encryptor.EncryptNew(plaintext)
	if err != nil {
		return nil, fmt.Errorf("쿼리 암호화: %w", err)
	}
	return &ckksQuery{
		ckksSession: session,
		dimension:   dimension,
		ciphertext:  ciphertext,
	}, nil
}

func prepareCKKSQuery(values []float64, partial bool) (*ckksQuery, error) {
	sumSlots := 0
	if partial {
		sumSlots = len(values)
	}
	session, err := newCKKSSession(sumSlots)
	if err != nil {
		return nil, err
	}
	return session.encryptQuery(values)
}

func (session *ckksSession) decryptMSE(encryptedScore *rlwe.Ciphertext) (float64, error) {
	decoded := make([]float64, session.params.MaxSlots())
	plaintext := session.decryptor.DecryptNew(encryptedScore)
	if err := session.encoder.Decode(plaintext, decoded); err != nil {
		return 0, fmt.Errorf("결과 디코딩: %w", err)
	}
	return decoded[0], nil
}

func (query *ckksQuery) mse(reference []float64) (float64, error) {
	if len(reference) != query.dimension {
		return 0, fmt.Errorf("벡터 길이 불일치 (query=%d, reference=%d)",
			query.dimension, len(reference))
	}
	encryptedScore, err := evaluateEncryptedMSE(
		query.evaluator, query.ciphertext, reference, query.sumSlots,
	)
	if err != nil {
		return 0, err
	}
	return query.decryptMSE(encryptedScore)
}
