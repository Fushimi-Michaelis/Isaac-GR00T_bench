# D3 上的 GR00T N1.7 微调

本配置按官方[新增机器人指南](../../getting_started/finetune_new_embodiment.md)使用 `NEW_EMBODIMENT`。模型每次接收三路 RGB、当前状态和任务指令，预测 50 Hz 下连续 50 帧的绝对目标。N1.7 原动作头有 132 个通道，前 55 个通道承载 D3 目标，其余通道在训练损失中由官方处理器屏蔽。

## 数据

按[官方数据格式](../../getting_started/data_preparation.md)导出 LeRobot v2 数据集。在 Parquet 中，每行的 `observation.state` 和 `action` 都是 55 个 float32。状态写当前实测值，动作写这一控制间隔结束时的目标。这样时间偏移 0 至 49 对应接下来的 50 个控制目标。位置用米，角度用弧度。

| 列（左闭右开） | 状态与动作字段 | 参考系或顺序 |
| --- | --- | --- |
| 0–3 | base_pose_world | 世界系 x、y、yaw |
| 3–9 | left_palm_in_base | 对应帧底座系下左掌的 xyz 与旋转向量 |
| 9–15 | right_palm_in_base | 同上，右掌 |
| 15–35 | left_hand | D3 机器人配置中 left_hand 组的 20 个关节角 |
| 35–55 | right_hand | D3 机器人配置中 right_hand 组的 20 个关节角 |

视频键依序为 `observation.images.cam_head`、`observation.images.cam_left_wrist` 和 `observation.images.cam_right_wrist`。用 `task_index` 对应 `meta/tasks.jsonl` 中的指令。数据集应包含 50 Hz 的时间戳和视频，并在 `meta/info.json` 中登记帧率与特征。数据导出时按关节名对齐两手，保存使用的机器人配置。数据目录中的 `meta/modality.json` 使用本目录的模板。

## 微调与开环验证

在 GR00T 仓库根目录、已安装官方依赖的环境中运行。将 `DATA` 指向已转换的训练集，`HELD_OUT` 指向采用相同格式的留出集。训练统计仅从训练集生成。重新导出数据时使用新的数据目录，避免复用旧统计。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
DATA=/path/to/d3/train
HELD_OUT=/path/to/d3/held_out
BASE=/path/to/GR00T-N1.7-3B
OUT=/path/to/outputs/d3-gr00t
cp examples/D3/modality.json "$DATA/meta/modality.json"
cp examples/D3/modality.json "$HELD_OUT/meta/modality.json"
python gr00t/data/stats.py --dataset-path "$DATA" --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path examples/D3/d3_config.py
cp "$DATA/meta/stats.json" "$HELD_OUT/meta/stats.json"
python gr00t/experiment/launch_finetune.py --base-model-path "$BASE" --dataset-path "$DATA" \
    --embodiment-tag NEW_EMBODIMENT --modality-config-path examples/D3/d3_config.py \
    --output-dir "$OUT"
```

N1.7 基础配置默认预测 40 帧。微调入口读取 D3 的 50 个连续标签，将模型和处理器时域同步扩展至 50 帧。位置表容量为 1024，无需裁剪或重复末帧。将 `CHECKPOINT` 设为本轮输出中待评估的 checkpoint 目录，在留出集验证各组的预测曲线。

```bash
python gr00t/eval/open_loop_eval.py --dataset-path "$HELD_OUT" \
    --model-path "${CHECKPOINT:?请设置待评估的 checkpoint 目录}" --embodiment-tag NEW_EMBODIMENT \
    --execution-horizon 50 --traj-ids 0 \
    --modality-keys base_pose_world left_palm_in_base right_palm_in_base left_hand right_hand
```

模型返回五组反归一化的预测。对接 benchmark 时，将两路掌心的 xyz 和旋转向量转成刚体变换，按 D3 关节名展开两手，并按任务约定填写掌心有效标记。回合结束由评测环境判断。

导出后可用官方 episode loader 读取指定示范，检查时间戳、三路 RGB、指令、列切片和一个完整动作块。先将本目录的 modality.json 复制到数据集 meta 目录。

```bash
python -m examples.D3.check_dataset "$DATA" --episode 0
```
