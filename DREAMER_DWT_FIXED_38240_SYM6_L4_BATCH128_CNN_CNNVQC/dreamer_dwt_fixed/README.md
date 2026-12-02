# DREAMER fixed-length full-record + DWT sym6 + channel vote

Thư mục này độc lập với `dreamer_dwt_record` trước đó và không sửa `src/eegmotion`.
CNNBaseline/CNNVQC vẫn được import nguyên trạng từ mã RAR gốc.

## Protocol

Mỗi trial EEG `[time,14]` được xử lý theo thứ tự:

```text
lọc Butterworth 0.5–45 Hz -> không ICA -> z-score từng channel/trial
-> center-crop record dài hoặc nội suy tuyến tính record ngắn về 38,240 mẫu/channel
-> fullband [14,38240] -> DWT sym6 level 4
```

Không cắt thành cửa sổ 1 giây và không zero-padding. Mốc 38,240 là giá trị gần
nhất dưới 38,252 của mã GAMEEMO gốc nhưng chia hết cho 16, giúp DWT level 4 có
độ dài giảm chính xác theo lũy thừa hai.

| Input | Số mẫu/kênh |
|---|---:|
| `fullband` | 38,240 |
| `cD1` | 19,120 |
| `cD2` | 9,560 |
| `cD3` | 4,780 |
| `cD4` | 2,390 |
| `cA4` | 2,390 |

Các band được train tách biệt: `fullband`, `cA4`, `cD4`, `cD3`, `cD2`, `cD1`.
Vì mỗi band có chiều dài cố định trên mọi trial, train dùng batch size 128:

```text
[128,1,T_band] -> 128 channel predictions
```

Khi test, 14 channel predictions thuộc cùng subject/trial vẫn được majority-vote
ra một nhãn trial. Nếu hòa 7–7 thì class 0 được chọn, giống mã RAR cũ.

## Build cache mới

Không dùng cache `dreamer_dwt_record` cũ.

```bash
python -m dreamer_dwt_fixed.build_cache \
  --mat-file data/DREAMER.mat \
  --cache-dir .cache/dreamer_dwt_fixed_38240_sym6_l4_no_ica \
  --lowcut 0.5 \
  --highcut 45 \
  --normalization trial_channel \
  --target-fullband-length 38240 \
  --length-mode crop_or_interpolate \
  --storage-dtype float16
```

Có thể dùng `--length-mode interpolate` nếu muốn mọi trial đều được nội suy từ
toàn bộ record thay vì center-crop những trial dài hơn 38,240 mẫu.

## Train VQC fullband, batch 128

```bash
python -m dreamer_dwt_fixed.train_loso \
  --model vqc \
  --band fullband \
  --task all \
  --fold all \
  --cache-dir .cache/dreamer_dwt_fixed_38240_sym6_l4_no_ica \
  --results-root results/dreamer_dwt_fixed_38240_sym6_l4_channel_vote_oversample \
  --epochs 45 \
  --lr 1e-3 \
  --dropout 0.15 \
  --batch-size 128 \
  --balance-mode trial_oversample \
  --seed 42 \
  --amp \
  --resume \
  --skip-completed \
  --log-every 0
```

`trial_oversample` lặp trial của lớp thiểu số rồi đưa toàn bộ 14 channel của
trial đó vào train; không dùng SMOTE tổng hợp. Test không oversample.

Các fold đã đủ số epoch được `SKIP`; fold chưa xong resume từ checkpoint cuối epoch.

Chạy bốn case fullband:

```bash
bash dreamer_dwt_fixed/run_four_cases_fullband.sh
```

Chạy 6 band cho CNN/CNNVQC và arousal/valence:

```bash
bash dreamer_dwt_fixed/run_all_bands_four_cases.sh
```
