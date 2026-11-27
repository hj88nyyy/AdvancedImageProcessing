2026-11-26 08:41~08:42, 모두 cpu27 고정, 단일 스레드 (같은 서버에서 다른 실험이 동시에 실행 중이었음)

../preprocess_runtime*.*    he_eval_ids.txt 10장, cpu27 — 참고용 (기준 측정값은 ../../preprocess_runtime_he_eval/, cpu11)
repeat_he_eval_cpu27/       he_eval_ids.txt 10장 반복 측정 (합계 중앙값 +2~4%)
control_splits_he_cpu27/    splits.json의 he 10장 대조 측정
union_run{1,2,3}/           두 목록을 합친 19장을 한 실행 안에서 번갈아 측정
                            → 같은 조건에서 he_eval_ids.txt 목록 합계 중앙값 = splits.json he 목록의 0.93~0.97배
                              (he_eval_ids.txt 목록 JPEG 평균 63 KB, splits.json he 목록 72 KB)
