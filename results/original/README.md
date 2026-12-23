# Original Experiment Logs

기존 학습에서 생성한 CSV 파일입니다. 원본 값과 파일명을 유지합니다. 동일 파일명이 여러 실험에서 사용되었던 경우가 있어 모든 CSV를 개별 실험 설정과 연결할 수는 없습니다. 실험별 기록은 [Experiment Results](../../docs/06_experiments.md)를 참고하세요.

CSV의 accuracy는 0~1 비율입니다. `best_*.csv`의 accuracy는 기존 코드에서 early stopping 시점의 값일 수 있습니다. 새로운 학습 결과는 `src/train/`에 생성되며 이 폴더의 파일은 덮어쓰지 않습니다.
