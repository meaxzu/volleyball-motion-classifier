# 배구 동작 분류 (6클래스)

MediaPipe Pose 3D 월드 좌표(33관절 × xyz)로 배구 동작 6개를 분류합니다.

- 클래스: BackToss, Block, Receive, Serve, Spike, Toss
- 입력: 30fps로 맞춘 키포인트를 30프레임 창(stride 15)으로 자른 것
- 클립 판정: 클립 안 모든 창의 확률 평균에서 가장 큰 클래스

## 폴더 구조

```
volleyball-motion-classifier/
├── scripts/
│   ├── p1_create_raw_keypoints.py   영상 → 키포인트 (.npz)
│   ├── p1_2_post_processing.py      과제 2 후처리, 시각화 (분류에는 안 씀)
│   ├── p2_create_dataset.py         창 자르기, 학습/검증 분할
│   ├── p3_train_mlp.py              MLP / LSTM 학습
│   ├── p4_predict.py                키포인트 파일 1개 예측
│   ├── eval_val.py                  검증 클립 정확도
│   ├── eval_test.py                 테스트 평가 (1회)
│   ├── analyze_test.py              테스트 실패 분석
│   ├── make_figures.py              보고서 그림
│   ├── make_test_figures.py         테스트 분석 그림 (각도별 정확도, 클립 길이, 손 높이)
│   └── demo_video.py                예측 라벨을 영상에 표시
├── data/
│   ├── raw_keypoints/{Class}/       학습, 검증 키포인트 (YouTube 클립)
│   ├── test_keypoints/self/{Class}/ 테스트 키포인트 (직접 촬영 84클립)
│   ├── demo_labels/                 데모 영상 정답 구간 CSV
│   └── sources.csv                  클립 출처, 구간, 촬영 각도
├── checkpoints/                     학습된 모델 (best_{model}_{tag}_s{seed}.pth)
├── results/                         검증, 테스트 결과, 그림, 라벨 기준, 테스트 계획
└── utils/viser_test.py              3D 포즈 뷰어
```

영상 파일은 저장소에 넣지 않았습니다. 키포인트(.npz)만으로 p2부터 다시 실행할 수 있습니다.

## 설치

Python 3.9.25에서 실행했습니다.

```bash
conda create -n ai_ml_3 python=3.9
conda activate ai_ml_3
pip install -r requirements.txt
```

## 다시 실행하는 순서

모든 명령은 저장소 루트(README.md가 있는 폴더)에서 실행합니다. GitHub에서 ZIP으로 받으면 폴더 이름은 `volleyball-motion-classifier-main`입니다.

### 1. 키포인트 (p1, p1_2)

키포인트는 `data/raw_keypoints/`, `data/test_keypoints/`에 이미 들어 있어서 이 단계는 건너뛰어도 됩니다. p2가 `data/raw_keypoints/`를 바로 읽습니다.

- 영상에서 새로 뽑을 때: `python scripts/p1_create_raw_keypoints.py --only train` (테스트는 `--only test`)
- `p1_2_post_processing.py`는 과제 2의 후처리, 시각화 코드이고, 이 분류 파이프라인의 입력으로는 쓰지 않습니다.

### 2. 데이터셋 만들기와 학습

p2는 시드마다 다른 학습/검증 분할을 만들기 때문에 시드마다 p2 → p3 순서로 실행합니다.

최종 모델 E7e (LSTM, Dropout 0.5):

```bash
for s in 42 43 44; do
  python scripts/p2_create_dataset.py --seed $s
  python scripts/p3_train_mlp.py --seed $s --tag E7e --model lstm --dropout 0.5
done
python scripts/eval_val.py --tag E7e --model lstm --dropout 0.5
```

Windows(PowerShell, cmd)에서는 반복문 대신 한 줄씩 실행합니다.

```
python scripts/p2_create_dataset.py --seed 42
python scripts/p3_train_mlp.py --seed 42 --tag E7e --model lstm --dropout 0.5
python scripts/p2_create_dataset.py --seed 43
python scripts/p3_train_mlp.py --seed 43 --tag E7e --model lstm --dropout 0.5
python scripts/p2_create_dataset.py --seed 44
python scripts/p3_train_mlp.py --seed 44 --tag E7e --model lstm --dropout 0.5
python scripts/eval_val.py --tag E7e --model lstm --dropout 0.5
```

베이스라인 E7b (MLP):

```bash
for s in 42 43 44; do
  python scripts/p2_create_dataset.py --seed $s
  python scripts/p3_train_mlp.py --seed $s --tag E7b --model mlp
done
python scripts/eval_val.py --tag E7b --model mlp
```

Windows에서는 위 E7e와 같은 방식으로 `--tag E7b --model mlp`를 넣어 시드마다 실행합니다. 사후 실험 E10은 p2에 `--pad`, p3에 `--tag E10 --model lstm --dropout 0.5`를 넣습니다.

### 3. 예측

```bash
python scripts/p4_predict.py data/test_keypoints/self/Receive/Receive_self_front_jacket_01.npz
```

예측 결과를 출력한 뒤 3D 뷰어(http://localhost:8080)가 열리며, Ctrl+C로 종료합니다.

기본 모델은 `checkpoints/best_lstm_E7e_s42.pth`입니다. 학습된 체크포인트와 `data/dataset/labels.json`이 저장소에 있어 p2 없이 바로 실행할 수 있습니다.

### 4. 테스트 평가와 분석

```bash
python scripts/eval_test.py
python scripts/analyze_test.py
python scripts/make_figures.py
python scripts/make_test_figures.py
```

결과는 `results/test/`, `results/figures/`에 저장됩니다. 테스트 클립을 고른 기록(제외 이유 포함)은 `results/test/manifests/`에 있습니다.

## 데모

```bash
python scripts/demo_video.py 영상.mp4 --labels 정답구간.csv --out results/demo.mp4
```

- 제출한 데모 영상의 정답 구간은 `data/demo_labels/demo_01_labels.csv`입니다. 영상 파일은 저장소에 없습니다.
- `--labels`는 선택입니다. `start,end,label` 형식(초 단위) CSV를 주면 정답과 맞음/틀림이 같이 표시됩니다.
- 첫 1초는 30프레임 창이 찰 때까지 예측이 표시되지 않습니다.

## 결과 요약

검증: 3시드(42/43/44) 반복 홀드아웃, 클래스 안에서 사람, 영상 단위 분할, 검증 비율 20%. 두 클래스에 나오는 사람(P10, P11, P15, P18, P37)은 클래스마다 따로 나뉘어, 검증 4/42클립(3시드 합)은 같은 사람이 다른 클래스로 학습에 있었습니다(보고서 2.1 한계).

| 실험 | 모델 | 검증 클립 정확도 | 테스트 클립 정확도 (84클립) |
|---|---|---|---|
| E7b | MLP (베이스라인) | 0.714 ± 0.124 | 0.452 ± 0.078 |
| E7e | LSTM + Dropout 0.5 (최종) | 0.806 ± 0.114 | 0.417 ± 0.052 |

- 채택 기준: 직전 최선보다 검증 클립 정확도가 0.03 이상 높을 때만 채택
- 기각한 실험: E8 이동평균 0.756, E8b Savitzky-Golay 0.828(+0.022), E9 관절 속도 입력 0.812(+0.006)
- 테스트(E7e, 3시드 합계): Receive 36/36, Serve 28/36, Spike 14/36, Toss 13/36, Block 14/72, BackToss 0/36
- 테스트는 공 없이 직접 촬영한 영상이고 학습은 공이 있는 YouTube 클립인 데다, 클립을 자르는 기준(테스트는 앞뒤 1초 정지 포함)도 달라서 검증에서 테스트로 성능이 크게 떨어졌습니다. 자세한 분석은 `results/test/`와 `results/test_protocol.md`에 있습니다.
- 사후 실험 E10 (테스트 1회 이후, 최종 모델 아님): 학습 클립 앞뒤에 1초 정지 구간을 붙여 학습하면 검증 0.736 ± 0.150으로 떨어지지만 테스트는 0.480 ± 0.059로 오름. 재현: `p2_create_dataset.py --seed s --pad` → `p3_train_mlp.py --seed s --tag E10 --model lstm --dropout 0.5` (s = 42, 43, 44) → `eval_test.py --models E10 --out results/test_posthoc`
- git archive로 받은 복사본에서 p2 → p3(E7e 시드 42) → eval_test를 다시 실행해 위와 같은 테스트 결과를 확인했습니다(macOS, CPU).
