TS-OC-NDPLVM 四数据集 Regime-Balanced Chronological Split

原则：
1) 每个 condition 内仍然严格按时间连续切成 train / val / test，只切两刀。
2) 不随机打乱，不跨 condition，不允许窗口跨 split。
3) 不使用目标 y 选择边界。
4) Jump score = ||x_t - EMA_{t-1}(x)|| / sqrt(D)，x 用原始训练前缀统计量标准化。
5) Jump 阈值为原始训练前缀 score 的 q95。
6) 原 60/20/20 若三段都有 jump，则保持不变；否则移动到最接近 60%/80% 的合法边界，并且不从一个 jump episode 中间切开。

本包实际结果：
- REFORMER: 保持原 60/20/20。
- CO2ABS: 保持原 60/20/20。
- CO2COMP state1-state4: 全部保持原 60/20/20。
- HLT4 mode2: 保持原 60/20/20。
- HLT4 mode1/mode3/mode4: 为保证 validation 也含 jump，做最小必要调整。

用途建议：把它作为 regime-balanced / jump-aware 专项实验数据；原始固定 60/20/20 可继续作为主 benchmark，以避免“为了结果挑测试集”的质疑。

V6 consistency note:
- Split boundaries were selected using q95 thresholds from the original training prefixes only.
- After the boundaries were frozen, active-train-only q95 thresholds were recomputed for downstream regime evaluation.
- Every train/val/test segment still contains >=1 q95 jump episode under the recomputed active-train threshold.
See JUMP_THRESHOLDS_TRAIN_ONLY.csv and REGIME_BALANCED_SPLIT_MANIFEST.csv.
