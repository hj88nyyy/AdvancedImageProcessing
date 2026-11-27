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
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

var (
	accuracyOutputDir = flag.String("accuracy-dir", "", "정확도 CSV를 생성할 새 폴더")
	accuracyIDsPath   = flag.String("accuracy-ids", "", "평가용 이미지 ID 10개가 있는 파일")
)

type accuracyDataset struct {
	root           string
	selectedIDs    []string
	queryCount     int
	referenceCount int
}

type accuracyFeatureFile struct {
	imageID    string
	distortion string
	vector     featureVector
}

func TestAccuracyCSV(t *testing.T) {
	outputDir := *accuracyOutputDir
	if outputDir == "" {
		t.Skip("-accuracy-dir로 새 결과 폴더를 지정하세요")
	}
	if _, err := os.Lstat(outputDir); err == nil {
		t.Fatalf("결과 폴더가 이미 있습니다 (%s)", outputDir)
	} else if !os.IsNotExist(err) {
		t.Fatal(err)
	}

	dataset := loadAccuracyDataset(t, *accuracyIDsPath)
	session, err := newCKKSSession(0)
	if err != nil {
		t.Fatal(err)
	}

	details := [][]string{{
		"feature", "dimension", "query_id", "distortion", "reference_id", "is_ground_truth",
		"go_plain_mse", "ckks_mse", "absolute_error", "relative_error",
	}}
	summary := [][]string{{
		"feature", "dimension", "queries", "identity_queries", "references", "pairs",
		"mae", "max_absolute_error", "rmse", "mean_relative_error", "relative_error_pairs",
		"plaintext_top1_accuracy", "ckks_top1_accuracy", "top1_agreement",
	}}
	for _, feature := range []string{"pixel_16", "edge_16", "pixel_32", "edge_32"} {
		featureDetails, featureSummary := runFeatureAccuracy(t, session, dataset, feature)
		details = append(details, featureDetails...)
		summary = append(summary, featureSummary)
	}

	if err := saveAccuracyCSVs(outputDir, details, summary); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s에 쌍별 결과 %d행과 요약 %d행 저장", outputDir, len(details)-1, len(summary)-1)
}

func loadAccuracyDataset(t *testing.T, idsPath string) accuracyDataset {
	t.Helper()
	if idsPath == "" {
		return accuracyDataset{
			root: "../features_dev", queryCount: 50, referenceCount: 5,
		}
	}

	data, err := os.ReadFile(idsPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 10 {
		t.Fatalf("평가용 ID가 10개 필요합니다 (%s, 실제=%d)", idsPath, len(lines))
	}
	ids := make([]string, 0, len(lines))
	for lineNo, line := range lines {
		id := strings.TrimSpace(line)
		if id == "" || strings.IndexFunc(id, func(r rune) bool {
			return r < '0' || r > '9'
		}) >= 0 {
			t.Fatalf("한 줄에 숫자 ID 하나가 필요합니다 (%s, 줄=%d)", idsPath, lineNo+1)
		}
		if slices.Contains(ids, id) {
			t.Fatalf("평가용 ID가 중복되었습니다 (%s, ID=%s)", idsPath, id)
		}
		ids = append(ids, id)
	}

	t.Logf("평가용 이미지 ID: %s", strings.Join(ids, ", "))
	return accuracyDataset{
		root: "../features", selectedIDs: ids, queryCount: 100, referenceCount: 120,
	}
}

func runFeatureAccuracy(
	t *testing.T, session *ckksSession, dataset accuracyDataset, feature string,
) ([][]string, []string) {
	t.Helper()
	queries := readAccuracyFeatures(
		t, dataset.root, feature, "query", dataset.queryCount, dataset.selectedIDs,
	)
	references := readAccuracyFeatures(
		t, dataset.root, feature, "reference", dataset.referenceCount, nil,
	)
	if dataset.selectedIDs != nil {
		checkFinalQueries(t, feature, queries, dataset.selectedIDs)
	}
	dimension := queries[0].vector.Dimension
	dimensionText := strconv.Itoa(dimension)
	encodedReferences := make([]*rlwe.Plaintext, len(references))
	referenceIDs := make(map[string]bool, len(references))
	for i, reference := range references {
		if reference.distortion != "identity" || referenceIDs[reference.imageID] {
			t.Fatalf("%s 기준 파일은 이미지 ID마다 identity 파일 하나가 필요합니다 (%s)", feature, reference.imageID)
		}
		referenceIDs[reference.imageID] = true
		encoded, err := encodeForMSE(session.evaluator.Encoder, session.params, reference.vector.Values)
		if err != nil {
			t.Fatalf("%s 기준 %s 인코딩: %v", feature, reference.imageID, err)
		}
		encodedReferences[i] = encoded
	}

	rows := make([][]string, 0, len(queries)*len(references))
	var absoluteTotal, squaredTotal, maxError, relativeTotal float64
	var relativeCount, identityCount, correctPlain, correctCKKS, agreement int
	for _, query := range queries {
		if !referenceIDs[query.imageID] {
			t.Fatalf("%s 쿼리의 원본이 기준 집합에 없습니다 (%s)", feature, query.imageID)
		}
		if query.distortion == "identity" {
			identityCount++
		}
		prepared, err := session.encryptQuery(query.vector.Values)
		if err != nil {
			t.Fatalf("%s 쿼리 %s__%s 암호화: %v", feature, query.imageID, query.distortion, err)
		}

		bestPlain, bestCKKS := math.Inf(1), math.Inf(1)
		var bestPlainID, bestCKKSID string
		for i, reference := range references {
			plain, err := plaintextMSE(query.vector.Values, reference.vector.Values)
			if err != nil {
				t.Fatal(err)
			}
			encryptedScore, err := evaluateEncodedMSE(
				session.evaluator, prepared.ciphertext, encodedReferences[i], session.sumSlots,
			)
			if err != nil {
				t.Fatalf("%s %s__%s vs %s 암호문 평가: %v", feature, query.imageID, query.distortion, reference.imageID, err)
			}
			decrypted, err := session.decryptMSE(encryptedScore)
			if err != nil {
				t.Fatal(err)
			}
			if math.IsNaN(plain) || math.IsInf(plain, 0) || math.IsNaN(decrypted) || math.IsInf(decrypted, 0) {
				t.Fatalf("%s %s__%s vs %s 점수가 유한한 실수가 아닙니다", feature, query.imageID, query.distortion, reference.imageID)
			}

			absoluteError := math.Abs(plain - decrypted)
			absoluteTotal += absoluteError
			squaredTotal += absoluteError * absoluteError
			maxError = math.Max(maxError, absoluteError)
			relativeText := ""
			if plain >= 1e-6 {
				relativeError := absoluteError / plain
				relativeTotal += relativeError
				relativeCount++
				relativeText = accuracyNumber(relativeError)
			}
			rows = append(rows, []string{
				feature, dimensionText, query.imageID, query.distortion, reference.imageID,
				strconv.FormatBool(query.imageID == reference.imageID),
				accuracyNumber(plain), accuracyNumber(decrypted), accuracyNumber(absoluteError), relativeText,
			})
			if plain < bestPlain {
				bestPlain, bestPlainID = plain, reference.imageID
			}
			if decrypted < bestCKKS {
				bestCKKS, bestCKKSID = decrypted, reference.imageID
			}
		}
		if bestPlainID == query.imageID {
			correctPlain++
		}
		if bestCKKSID == query.imageID {
			correctCKKS++
		}
		if bestPlainID == bestCKKSID {
			agreement++
		}
	}

	pairs := float64(len(rows))
	queryCount := float64(len(queries))
	meanRelative := ""
	if relativeCount > 0 {
		meanRelative = accuracyNumber(relativeTotal / float64(relativeCount))
	}
	t.Logf("%s 쿼리=%d 비교=%d 평문 Top-1=%d/%d CKKS Top-1=%d/%d 일치=%d/%d 최대 오차=%.3e",
		feature, len(queries), len(rows), correctPlain, len(queries), correctCKKS, len(queries), agreement, len(queries), maxError)

	return rows, []string{
		feature, dimensionText, strconv.Itoa(len(queries)), strconv.Itoa(identityCount),
		strconv.Itoa(len(references)), strconv.Itoa(len(rows)), accuracyNumber(absoluteTotal / pairs),
		accuracyNumber(maxError), accuracyNumber(math.Sqrt(squaredTotal / pairs)), meanRelative, strconv.Itoa(relativeCount),
		accuracyNumber(float64(correctPlain) / queryCount), accuracyNumber(float64(correctCKKS) / queryCount),
		accuracyNumber(float64(agreement) / queryCount),
	}
}

func checkFinalQueries(t *testing.T, feature string, queries []accuracyFeatureFile, selectedIDs []string) {
	t.Helper()
	distortions := []string{
		"identity", "brightness_plus", "brightness_minus", "noise_002", "noise_005",
		"blur_2", "blur_4", "shift_4", "shift_8", "rotation_5",
	}
	present := make(map[string]bool, len(queries))
	for _, query := range queries {
		present[query.imageID+"__"+query.distortion] = true
	}
	for _, id := range selectedIDs {
		for _, distortion := range distortions {
			if !present[id+"__"+distortion] {
				t.Fatalf("%s 평가 쿼리 누락 (%s__%s.json)", feature, id, distortion)
			}
		}
	}
}

func readAccuracyFeatures(
	t *testing.T, root, feature, group string, expectedCount int, selectedIDs []string,
) []accuracyFeatureFile {
	t.Helper()
	pattern := filepath.Join(root, group, feature, "*.json")
	paths, err := filepath.Glob(pattern)
	if err != nil {
		t.Fatal(err)
	}
	// 점수가 정확히 같으면 정렬된 파일 순서에서 먼저 나온 기준을 선택한다.
	slices.Sort(paths)
	files := make([]accuracyFeatureFile, 0, expectedCount)
	for _, path := range paths {
		stem := strings.TrimSuffix(filepath.Base(path), ".json")
		id, distortion, ok := strings.Cut(stem, "__")
		if !ok || id == "" || distortion == "" || strings.Contains(distortion, "__") {
			t.Fatalf("이미지ID__변형.json 형식 확인 필요 (%s)", path)
		}
		if selectedIDs != nil && !slices.Contains(selectedIDs, id) {
			continue
		}
		vector, err := loadFeature(path)
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprintf("%s_%d", vector.FeatureType, vector.Resolution) != feature ||
			vector.Dimension != vector.Resolution*vector.Resolution {
			t.Fatalf("특징 설정 또는 벡터 길이 확인 필요 (%s)", path)
		}
		files = append(files, accuracyFeatureFile{imageID: id, distortion: distortion, vector: vector})
	}
	if len(files) != expectedCount {
		t.Fatalf("%s 파일 수 확인 필요 (기대=%d, 실제=%d)", pattern, expectedCount, len(files))
	}
	return files
}

func accuracyNumber(value float64) string {
	return strconv.FormatFloat(value, 'g', -1, 64)
}

func saveAccuracyCSVs(dir string, details, summary [][]string) error {
	if err := os.Mkdir(dir, 0o755); err != nil {
		return err
	}
	detailPath := filepath.Join(dir, "encrypted_results.csv")
	if err := writeAccuracyCSV(detailPath, details); err != nil {
		return errors.Join(err, os.Remove(dir))
	}
	if err := writeAccuracyCSV(filepath.Join(dir, "accuracy_summary.csv"), summary); err != nil {
		return errors.Join(err, os.Remove(detailPath), os.Remove(dir))
	}
	return nil
}

func writeAccuracyCSV(path string, rows [][]string) error {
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
