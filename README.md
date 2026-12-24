# peakshift-lab

Phòng thí nghiệm mô hình nhỏ, chính xác (exact) về **lập lịch san đỉnh bộ nhớ
chủ động** cho nhiều LLM agent chạy đồng thời: dự đoán phân phối nhu cầu bộ
nhớ đỉnh, admission control chủ động và reservation co giãn — ý tưởng từ bài
*PeakShift: Proactive Peak-Shaving Scheduling for Concurrent LLM Agents*
(Zeyu Zhu, Yi Sun, Jun Xia, Ceyu Xu, Yuan Xie; arXiv:2612.38940, nộp
23/12/2026, https://arxiv.org/abs/2612.38940). Tác giả báo cáo giảm 24,6%
bộ nhớ đỉnh, tăng 3,3% độ trễ P90 và tăng tối đa 82,4% năng lực không OOM
trên hệ thống thật của họ.

Lab này **chỉ đọc abstract**, không tái lập hệ thống hay số liệu của tác giả.
Mô hình dưới đây do lab tự định nghĩa tường minh để kiểm chứng cơ chế bằng
số học chính xác (`Fraction`, thư viện chuẩn thuần).

## Mô hình

- Thời gian rời rạc theo khe. Mỗi agent là một job: khe đến `arrival` và
  profile bộ nhớ nguyên theo từng khe của thời lượng chạy.
- Admission control chỉ được **dịch khe bắt đầu** muộn hơn (không preempt,
  trừ oracle preemption riêng). Job chiếm profile liên tục từ khe bắt đầu.
- `peak` = tổng bộ nhớ lớn nhất theo khe; `delay` = Σ(start − arrival);
  OOM ở ngân sách B nghĩa là peak > B.
- Chính sách: `unscheduled` (chạy ngay), `reactive` (chỉ nhìn khe hiện tại
  khi nhận), `proactive` (đặt trước profile dự đoán — reservation co giãn),
  `static` (đặt trước đỉnh dự đoán cho toàn bộ thời lượng), và oracle exact
  (branch-and-bound tối thiểu delay với peak ≤ B; Pareto peak–delay;
  oracle preemption cho phép chèn khe nghỉ).
- Census chính: 4 agent, thời lượng 3 khe, profile nền 1 + burst 2 hoặc 4 ở
  một trong 3 khe → 6⁴ = 1.296 bộ profile có thứ tự, mọi trung bình là
  `Fraction` chính xác.

## Phát hiện chính (số exact từ benchmark)

1. **Reactive gần như không cứu được OOM.** Ở B=8, unscheduled OOM 7/8 =
   87,50% census; reactive (chỉ nhìn khe hiện tại) vẫn OOM 433/648 =
   66,82% vì burst đến sau khi đã nhận. Proactive và static OOM 0% ở mọi
   B = 6/8/10/12 khi dự đoán đúng.
2. **Reservation co giãn rẻ hơn reservation tĩnh nhiều lần.** B=8:
   proactive peak trung bình 1679/216 ≈ 7,77 (giảm 757/2436 ≈ 31,08% so
   unscheduled 203/18 ≈ 11,28) với delay 241/108 ≈ 2,23; static peak thấp
   hơn (313/48 ≈ 6,52) nhưng delay 123/16 = 7,69 — gấp hơn 3 lần. Ở B=6
   static delay 201/16 = 12,56 so proactive 6859/1296 ≈ 5,29.
3. **Greedy proactive còn cách oracle, và gần như toàn bộ khoảng cách là
   thứ tự nhận.** B=8 oracle delay 1075/648 ≈ 1,66, greedy theo thứ tự đến
   241/108 ≈ 2,23 (tối ưu 934/1296 ca); thứ tự nhận tốt nhất đạt đúng
   1075/648, thứ tự tệ nhất 565/162 ≈ 3,49. B=6: oracle 139/36 ≈ 3,86,
   thứ tự tốt nhất 5015/1296 ≈ 3,87, greedy thường 5,29. Xếp theo vị trí
   burst tăng dần đã cải thiện delay B=8 xuống 1267/648 ≈ 1,96 mà không
   cần tìm kiếm.
4. **Dự đoán thấp thảm khốc, dự đoán cao chỉ tốn delay.** Sai số biên độ
   burst −1 (B=8): OOM 247/324 = 76,23%; −2: OOM 7/8 như không lịch.
   Sai số +2: OOM 0%, delay tăng 2,23 → 3457/648 ≈ 5,33. Static chịu dự
   đoán thấp tốt hơn (err −1 OOM 4/9 = 44,44%) nhưng trả giá delay ở mọi
   mức sai số.
5. **Sai thời điểm burst nguy hiểm lặng lẽ.** Dịch vị trí burst dự đoán ±1
   khe giữ nguyên delay trung bình đúng 241/108 nhưng OOM nhảy 0% →
   443/1296 = 34,18% (dịch −1) và 41/108 = 37,96% (dịch +1): lịch trông
   y hệt, đỉnh thật vỡ ngân sách.
6. **Biên an toàn nhỏ có thể đủ.** Với sai số iid đều {−2,−1,0,+1} trên ca
   4 agent burst lệch khe, margin 0 OOM 7/64 = 10,94%; margin 1 OOM 0%
   (delay 713/256 ≈ 2,79 → 237/64 ≈ 3,70); margin lớn hơn chỉ thêm delay.
7. **Burst muộn xoá lợi thế co giãn.** 6 agent burst 4 đồng bộ, B=10:
   burst ở khe 0 proactive delay 10, khe 1 delay 12, khe 2 delay 18 —
   bằng đúng static (18) ở mọi vị trí. Reservation phải giữ chỗ cho đỉnh
   tương lai càng lâu càng giống đặt trước tĩnh.
8. **Phản hồi runtime sửa sai số hệ thống.** Hai đợt agent, sai số dự đoán
   chung −2..+2: không phản hồi peak/delay đi từ 12/0 (OOM) tới 6/6;
   học sai số từ đợt đầu rồi lập lịch đợt sau cho peak 8, delay 1 ở mọi
   mức sai số.
9. **Đồng bộ hoá là kẻ thù, trải arrival là thuốc rẻ.** 6 agent burst khe 0:
   đến cùng lúc peak unscheduled 30; trải cách nhau 1 khe peak còn 7 và
   proactive delay 0. Ngược lại tăng số agent ở B=10: delay/agent 3/4
   (n=4) → 17/8 (n=8) → 9/2 (n=14) trong khi peak giữ ≤ 10.
10. **Preemption mua được makespan mà admission không mua được.** 3 job
    profile (5,1,5), B=10: makespan tối thiểu không preempt = 6, có
    preempt (chèn khe nghỉ, bộ nhớ 0 khi dừng) = 4.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 -m benchmarks.bench                # 9 bảng số exact
```

## Cấu trúc

- `peakshiftlab/core.py` — mô hình, chính sách, oracle, census.
- `tests/test_peakshiftlab.py` — test khóa các phát hiện trên.
- `benchmarks/bench.py` — 9 bảng benchmark tái lập mọi số trong README.

## English summary

An exact small-model lab for proactive peak-shaving admission control of
concurrent LLM agents, inspired by the PeakShift abstract
(arXiv:2612.38940; only the abstract was read, the authors' system and
numbers are not reproduced). Jobs have integer per-slot memory profiles;
admission may only delay starts. Over a 1,296-case census with exact
`Fraction` means: reactive admission still OOMs in 66.82% of cases at
budget 8 while proactive elastic reservation never OOMs and cuts mean peak
by 31.08% at mean delay 2.23 (static peak reservation costs 3.4x the
delay); the greedy-to-oracle delay gap is almost entirely admission
ordering; under-predicting burst magnitude is catastrophic while
over-predicting only costs delay; burst-timing misprediction leaves delay
unchanged but OOMs in ~35-38% of cases; late bursts erase the elastic
advantage; runtime feedback repairs common prediction error; and
preemption buys makespan (6 -> 4) that admission alone cannot.

## License

MIT — see `LICENSE`.
