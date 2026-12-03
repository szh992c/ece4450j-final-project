# Round 26 scripts

- `run_sure_round26.py`：运行梯度/真实数据预检和 10 次正式训练。
- `evaluate_sure_round26.py`：读取 Round 22 公共权重和 Round 26 新权重，评价开发与两组历史条件，计算统计和 GPU 成本。

入口示例：

```powershell
python -m scripts.rounds.round26.run_sure_round26 --run-name pilot-alpha025-v1 --mode preflight
python -m scripts.rounds.round26.run_sure_round26 --run-name pilot-alpha025-v1 --mode train
python -m scripts.rounds.round26.evaluate_sure_round26 --run outputs/experiments/round26/runs/pilot-alpha025-v1 --output outputs/experiments/round26/analysis/<new-name>
```
