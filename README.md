# 故障工单向量推理页

FastAPI + NumPy 的故障工单向量推理演示页。逐篇粘贴工单正文，异步分片推理，
结果向量在**全部**分片收齐后才交付；可取消；可调批次演示延时；页面展示每个
批次的实际占用（补齐后的位置数 / 上限）。

## 快速开始

```bash
docker compose up --build
# 打开 http://localhost:8000
```

演示延时（毫秒）可直接在页面设置，也可通过环境变量给容器设置默认值：

```bash
BATCH_DELAY_MS=350 docker compose up --build
```

本地（不用 Docker）：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## 可配置项（环境变量）

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `BATCH_TOKEN_LIMIT` | 256 | 每批**补齐后**的位置数上限：`行数 × 最宽行 ≤ 上限` |
| `CHUNK_TOKENS` | 64 | 每个分片的 token 数，必须 ≤ `BATCH_TOKEN_LIMIT` |
| `MAX_BATCH_SIZE` | 16 | 每批最多几行（分片） |
| `BATCH_DELAY_MS` | 0（Compose 中 350） | 每批前的人工延时，便于观察批次 |
| `EMBEDDING_DIM` | 64 | 固定词向量维度 |
| `BATCH_HISTORY` | 200 | 页面保留的最近批次数（累计统计不受限） |

## 规则与实现要点

- **固定词向量模型**：`app/model.py`。进程内建词表 + 哈希 OOV 桶，向量表由固定
  种子生成，重启/多进程一致，不依赖外部模型文件。分词为英文单词/数字 + 单个
  中日韩字符，标点与空白不计 token。
- **长文分片**：按 `CHUNK_TOKENS` 切分；每篇工单在途分片数有上限（`chunk_window`），
  避免超长工单独占内存/饥饿其他工单。
- **共用前向**：一次 NumPy 前向的 `(B, L)` 矩阵里可以同时放不同工单的分片。
  批次组装时按"剩余分片少"优先，并保留一个槽位给最老的续算分片，防止长文被
  接连不断的短文饿死。
- **硬上限**：组批时逐行累加，`行数 × 最宽行 > 上限` 即拒绝该行；提交前有断言，
  批次记录里的 `padded_positions` 就是实际占用。
- **结果等价**：每个分片返回词向量和（float64），整篇向量 =
  `sum(所有有效 token 向量) / 有效 token 数`，再做 L2 归一化。这与"对全文有效
  token 取均值再归一化"逐位一致（测试用 `assert_allclose` 严格比对）。
- **收齐才交付**：`Job.chunk_done` 按分片下标记账；`done_chunks < chunk_count`
  时 `vector` 恒为 `None`。
- **插单**：短文可在长文续算期间先完成（测试与实测均验证完成时间更早）。
- **取消**：排队中的分片立即删除；已进入前向的分片照常算完，但结果被丢弃
  （`discarded_chunks` 计数），该篇永不交付向量；同批其他工单正常提交。
- **批次占用展示**：页面"批次实际占用"表显示 `补齐位置 / 上限`、有效 token、
  填充率、工单数、丢弃分片、完成/取消。

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/jobs` | `{"text": "..."}` 提交单篇 |
| `POST` | `/api/jobs/bulk` | `{"texts": [...]}` 一次提交多篇（更易共用批次） |
| `GET` | `/api/jobs` | 任务列表 + 批次记录 + 统计 + 配置 |
| `GET` | `/api/jobs/{id}` | 单任务详情，含交付向量 |
| `POST` | `/api/jobs/{id}/cancel` | 取消；404 不存在 / 409 已完成或已取消 |
| `POST` | `/api/delay` | `{"delay_ms": 0..60000}` |
| `GET` | `/api/config` | 当前配置 |
| `GET` | `/api/health` | 健康检查 |

## 测试

```bash
pip install -r requirements.txt -r requirements-dev.txt
python3 -m pytest tests -q
```

覆盖：分片结果与整篇参考值逐位一致、补齐位置硬上限、跨工单共用批次、插单先完成、
在途取消不交付且同批伙伴完成、排队取消清空待办、重复取消幂等、任务空闲判定、
配置校验、HTTP 层提交/取消/延时/批统计。

## 已知限制

- 仅单进程演示：任务与批次记录都在内存，重启即丢；没有持久化、鉴权、限流。
- 取消是"丢弃结果"语义，不会中断已经进入的那一次 NumPy 前向（这正是需求要求的
  "正在算的分片即使返回也不交付"）。
- 词向量是内置的固定小模型（哈希 OOV），只用于演示流程与向量计算链路，不是语义模型。
- 页面通过 600ms 轮询刷新，不是 WebSocket 推送。
