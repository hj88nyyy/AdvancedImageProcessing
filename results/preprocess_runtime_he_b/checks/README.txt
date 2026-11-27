2026-11-26 08:41~08:42, 모두 cpu27 고정, 단일 스레드 (같은 서버에서 다른 프로젝트의 실험이 동시에 실행 중이었음)

../preprocess_runtime*.*   B 목록(he_eval_ids.txt) 10장, cpu27 — 참고용 (보고서 값은 ../../preprocess_runtime_he_b_quiet.m_h8ki5n/, cpu11)
repeat_b_cpu27/            B 목록 10장 반복 측정 (합계 중앙값 +2~4%)
control_a_cpu27/           A 목록(manifest he_ids) 10장 대조 측정
union_run{1,2,3}/          A·B 목록 19장을 한 실행 안에서 번갈아 측정
                           → 같은 조건에서 B 목록 합계 중앙값 = A 목록의 0.93~0.97배
                             (B 목록 JPEG 평균 63 KB, A 목록 72 KB)
