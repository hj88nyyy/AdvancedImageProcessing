package main

import "fmt"

func plaintextMSE(x, y []float64) (float64, error) {
	if len(x) == 0 || len(x) != len(y) {
		return 0, fmt.Errorf("벡터 길이는 같고 0보다 커야 합니다 (x=%d, y=%d)", len(x), len(y))
	}

	var sum float64
	for i, value := range x {
		diff := value - y[i]
		sum += diff * diff
	}

	return sum / float64(len(x)), nil
}
