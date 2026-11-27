package main

import (
	"encoding/json"
	"fmt"
	"os"
)

type featureVector struct {
	FeatureType string    `json:"feature_type"`
	Resolution  int       `json:"resolution"`
	Dimension   int       `json:"dimension"`
	Values      []float64 `json:"values"`
}

func loadFeature(path string) (featureVector, error) {
	var feature featureVector

	data, err := os.ReadFile(path)
	if err != nil {
		return feature, fmt.Errorf("%s 읽기: %w", path, err)
	}

	if err := json.Unmarshal(data, &feature); err != nil {
		return feature, fmt.Errorf("%s JSON 해석: %w", path, err)
	}

	if feature.FeatureType == "" || feature.Resolution <= 0 {
		return feature, fmt.Errorf("%s의 feature_type 또는 resolution이 올바르지 않습니다", path)
	}
	if feature.Dimension <= 0 || feature.Dimension != len(feature.Values) {
		return feature, fmt.Errorf("%s의 벡터 길이 불일치 (dimension=%d, values=%d)",
			path, feature.Dimension, len(feature.Values))
	}

	return feature, nil
}
