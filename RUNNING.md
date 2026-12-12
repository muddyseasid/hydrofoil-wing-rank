# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

空化失速 containment、回滚对账与恒定工况等价的裁定证据：

```sh
PYTHONPATH=src python3 -m hydrofoil_wing_rank stall-audit --items 1000 \
  --output evidence/stall_audit.json
bash scripts/stall-evidence.sh   # 先跑全部单测，再跑千翼审计并落盘依据
```

裁定报告 `evidence/stall_audit.json`（`all_passed=true` 时 CLI 退出码 0）与说明 `evidence/STALL_AUDIT.md`。
