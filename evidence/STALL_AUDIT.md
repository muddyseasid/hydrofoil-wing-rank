# 空化失速 containment 与回滚对账 — 裁定依据（Evidence）

- 场景：测试海域某批碳板水翼空化失速，失速翼携带极端坏数（`cavitation_risk≈0.93–0.95`，`lift_drag_ratio≈1e8` 量级、`chord_camber_pct≈120`、`takeoff_knots≈0.05`）。
- 裁定入口（复用既有配翼口 `POST /api/v1/foils/rank-batch` 背后的 `HydrofoilRankPipeline`，CLI 等价命令）：

```sh
PYTHONPATH=src python3 -m hydrofoil_wing_rank stall-audit --items 1000 \
  --output evidence/stall_audit.json
# 或一键复现（先跑全部单测再出审计）：
bash scripts/stall-evidence.sh
```

- 机器可读结论：[`stall_audit.json`](./stall_audit.json)（schema `stall-reconcile-audit/v1`，`all_passed=true`，进程退出码 `0`）。
- 回归测试：`python3 -m unittest discover -s tests -p "test_*.py"` 与 `pytest -q` 均为 **60 passed**（原 49 + 新增 `tests/test_stall_reconcile.py` 11）。

## 1. 需求条款 → 机制 → 裁定

| 任务条款 | 实现机制 | 审计裁定（`clause_verdicts`） |
| --- | --- | --- |
| 门控标出失速翼片 | `CavitationGateService.screen_candidates` 在归一化前逐翼标记：自身 `cavitation_risk ≥ 0.78`（`foil_stall_risk_threshold`）判 `cavitation_stall`；对 `lift_drag_ratio/chord_camber_pct/takeoff_knots` 做按 `(race_class,query_id)` 分组的中位数/MAD 稳健 z（阈值 6.0，零方差列跳过）判 `extreme_measurement_outlier`。结果经 `GateDecision.stalled_foils` 与响应 `gate_decision.stalled_foils/stalled_skus` 暴露 | `stall_foils_flagged_per_candidate = true`；4 个工况剖面均精确标出 3 枚种子失速 SKU |
| 失速翼不得污染正式权重 | 被标记翼在**归一化之前**剔除，不进入矩统计/z-score、`WingShardScorer`、`AoARankAccumulator`；管线仍走既有 rank-batch 提交与 WAL 版本 | `stall_foils_excluded_from_official_weights = true`：每个剖面“干净直跑”与“含失速批 containment”的 `ranking_digest`、Top-K 12 位分数字符串、5 维权重元组**逐位相同** |
| 前列名次不被极端坏数拉歪 | 同上；极端低空化坏数（LD=1e9、cav=0.12）由稳健规则捕获，不再登顶 | 含坏数批次 Top-K 与干净参照完全一致；失速 SKU 不出现在 Top-K |
| 不得整批/整 shard 扣停误配正常水翼 | 候选级外科式剔除替代“一个失速翼→整 shard 隔离”；shard 级漂移隔离保留为跨批兜底；响应带 `candidate_quorum`（健康/合格数、Top-K 返还数、`quorum_satisfied`） | `healthy_shard_mates_not_quarantined = true`：含失速批次 `quarantined_shards=[]`、`eligible_candidates=健康翼总数`；每枚失速翼同 shard 的 30 个健康同片翼路由元数据保留 |
| 风速大偏移 / 垫片攻角恒定时分片精排不翻转 | 风速为上下文通道（不进 5 维打分），`+30 kt` 大常数偏移（12–24.8 → 42–54.8，仍在 `[5,55]` 包线）输出与名义工况逐位一致；恒定 shim=2.5° 固定工况下，干净/含失速/回滚对账三路径等价；六模式（single/micro/full/shuffled/sharded/padded）逐模式 digest 一致 | `wind_large_offset_invariant=true`（wind 剖面 digest `bb181c07…` 与 nominal 相同）；`constant_shim_condition_equivalent=true`；`six_mode_parity_under_all_conditions=true` |
| 回滚对账与恒定工况等价 | 同一 WAL 管线内：含失速批提交（epoch 0→1，权重与干净参照相同）→ `rollback_to_epoch(0)`（恢复创世权重、单调 fence 到 epoch 2、四模块同步 reset）→ 以新 `batch_key` 在 epoch 2 重放干净工况 | `rollback_reconciliation_equivalent=true`；文件型 WAL 库 `journal_mode=wal`、`module_epochs` 四模块均为 3、`audit-stall-nominal` 提交状态 `rolled_back` 并写 `revoked_foils` 审计、恢复权重等于创世 `(0.42,0.18,0.22,0.12,0.35)` |
| 千翼耗时不退化 | AoA 成对梯度热路径改为 12 位定标整数精确累加（数学上与原 `Fraction(Decimal(...))` 完全等价，golden 输出逐位不变），并消除管线内重复门控评估 | 见下节性能裁定 |
| 峰值内存不退化 | 候选级筛选 O(N)、无成对保留；基准仍为线性 `bytes_per_item < 65536` | `thousand_wing_memory_gate=true`、`thousand_wing_time_gate=true`、`thousand_wing_containment_equivalent=true` |
| 由系统裁定并留依据 | 阈值内置 `config/defaults.json` 与 CLI 门限；`StallReconcileReport.all_passed` 为唯一裁定，CLI 退出码即裁定结果，JSON 落盘 | 本次运行 `all_passed=true`、退出码 0；证据文件即本目录 `stall_audit.json` |

## 2. 千翼性能与内存裁定（本次复现实测）

数据：`build_stall_sea_scenario(count=1000, stall_count=3, seed=909)`，因果时间戳已保证 1000 枚健康翼全部通过 cutoff；机器为当前容器环境（Python 3.11，纯标准库）。下表数值取自最近一次 `bash scripts/stall-evidence.sh` 落盘的 [`stall_audit.json`](./stall_audit.json)（计时随机器负载波动，门限留有约 20× 余量）：

| 指标 | 本次结果 | 裁定门限 | 结论 |
| --- | --- | --- | --- |
| 1000 翼完整管线（intake→screen→norm→exact 评分→gate→Top-K→成对权重→WAL 提交） | **219.914 ms**（吞吐 ≈ 4561 翼/s） | ≤ 5000 ms | PASS |
| 1000 翼干净参照管线 | 228.385 ms | — | 与含失速批 digest/权重一致 |
| `tracemalloc` 峰值（完整 containment 管线） | **1617.58 KiB**（≈1.58 MiB），1651.45 B/翼 | ≤ 98304 KiB 且 < 65536 B/翼 | PASS，O(N) |
| 既有 `bench --items 1000 --batches 8` yardstick（审计内同机测量） | 214.227 ms；峰值 171.40 KiB；`memory_linear_ok=true` | bytes/翼 < 65536 | PASS |

修复前同口径对照（本会话改造前实测，非报告字段）：未优化的成对 `Fraction` 梯度 + 每批两次门控评估下，1000 翼完整管线约 **4.54 s**（无 tracemalloc/profiler），在 tracemalloc 跟踪下约 29.9 s；整数定标精确化后同一组 golden 输入的排名 digest 与五维权重元组**逐位不变**，完整管线降至约 0.16–0.23 s（含新增候选级稳健筛选与审计编排）。新增候选级筛选与证据审计未带来可感知的退化。

## 3. 复现方式

```sh
# 完整依据（单测 + 1000 翼审计，写 evidence/stall_audit.json）
bash scripts/stall-evidence.sh

# 仅审计（可调规模/门限/输出）
PYTHONPATH=src python3 -m hydrofoil_wing_rank stall-audit \
  --count 36 --stalls 3 --top-k 5 --items 1000 \
  --max-pipeline-ms 5000 --max-peak-memory-kib 98304 \
  --output evidence/stall_audit.json

# 既有七项故障回放与六模式奇偶性仍保持全绿
PYTHONPATH=src python3 -m hydrofoil_wing_rank fault-replay
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

HTTP 配翼口同样获得候选级 containment（无需新接口）：

```sh
PYTHONPATH=src python3 -m hydrofoil_wing_rank serve --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/healthz
# POST /api/v1/foils/rank-batch 的响应 gate_decision.stalled_foils 即逐翼标记，
# updated_weights / ranking_digest 与剔除失速翼后的干净批次等价。
```

## 4. 范围与边界

- 候选级屏幕是**确定性、线性**的保守闸门：默认阈值只标记空化越限翼与稳健极端坏数；正常合成/统计分布（健康翼 |robust z| 与常规 z 均远低于阈值）零误报，已有 49 项旧测试与六模式奇偶 digest 全部不变。
- shard 级 `quarantine_consecutive_limit`、跨批 drift、WAL 并发/回滚语义保持不变；管线每批只评估一次门控并复用同一决策提交基线，修正了原先预览+提交两次评估导致连击计数翻倍的问题。
- 风速 `+1e9` 这类非物理传感器偏置仍由 intake 物理包线确定性拒收并计入 `dropped_counts.bounds`（不会静默翻序）；审计中的“大偏移”采用包线内的大常数偏移 `+30 kt` 来证明工况偏移不变性。
