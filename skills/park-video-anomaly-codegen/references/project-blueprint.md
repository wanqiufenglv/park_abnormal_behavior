# 项目蓝图与处理方式

## 建议目录

目录保持扁平，避免为单个类创建模块：

```text
park_abnormal_behavior/
├─ pyproject.toml
├─ README.md
├─ configs/
│  ├─ default.yaml
│  └─ cameras.example.yaml
├─ src/park_anomaly/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ domain.py
│  ├─ video.py
│  ├─ model_pool.py
│  ├─ analysis.py
│  ├─ pipeline.py
│  ├─ quality.py
│  ├─ output.py
│  ├─ observability.py
│  └─ cli.py
└─ tests/
   ├─ test_behaviors.py
   ├─ test_model_pool.py
   ├─ test_checkpoint_resume.py
   ├─ test_output_quality.py
   └─ test_smoke_pipeline.py
```

## 模块职责

- `config.py`：加载强类型 YAML，校验摄像头区域、阈值、采样、并发、模型池和输出设置；API Key 直接读取模型池字段但在对象表示中脱敏，配置指纹排除密钥。
- `domain.py`：集中定义帧、目标观察、轨迹点、候选事件、确认事件、模型响应、质量问题和断点记录等类型；枚举标签和状态。
- `video.py`：支持视频文件、递归文件夹、USB 摄像头编号及 RTSP/HTTP 摄像头；文件按 PTS 流式解码，实时源按采集单调时间抽帧；维护有界环形缓冲并截取/生成事件片段。优先调用 FFmpeg/PyAV；必要时重编码以保证精确边界。
- `model_pool.py`：模型适配器协议、动态导入、懒加载、能力/限流信息、加权选择、健康检查、超时、有限重试、熔断和故障切换。提供确定性 mock 适配器供测试。
- `analysis.py`：构造多帧/短序列提示词，严格解析模型 JSON，关联目标轨迹，执行区域几何、运动特征、三类行为状态机、冲突消解和事件合并。
- `pipeline.py`：端到端流式编排、有界队列、并发工作池、背压、取消、优雅退出和 SQLite/WAL 断点事务。同一视频的时序提交按 PTS 排序，跨视频并行。
- `quality.py`：独立验证 JSON Schema、媒体可读性、片段时长、事件时间、标签阈值、证据覆盖、哈希/追踪字段、重复事件和抽样复核清单；输出 JSON 与汇总指标。
- `output.py`：流式写原子事件分段，并按标签路由为 `boundary_crossing_sharegpt.jsonl`、`loitering_sharegpt.jsonl`、`prolonged_stay_sharegpt.jsonl`；助手回答使用自然语言，结构化依据进入 `metadata`；同时生成失败/待复核旁路、清单及 SHA-256。
- `observability.py`：JSON 结构化日志、阶段耗时、吞吐、队列深度、模型健康/切换、错误数和每视频进度；提供终端进度与可选 Prometheus 接口。
- `cli.py`：`analyze`、`resume`、`validate`、`models` 子命令，参数覆盖配置并返回明确退出码。

## 数据流

```text
视频路径迭代器
  -> probe/输入指纹
  -> PTS 流式解码与粗采样
  -> 多模态候选观察（有界并发）
  -> 候选窗口细采样
  -> 目标关联 + 确定性时序规则
  -> 事件片段截取
  -> ShareGPT 原子分段写入并按三类路由
  -> 独立质量校验与追踪清单
```

粗采样默认 1 FPS；候选事件前后窗口细采样默认 4 FPS，均可配置。不要把单帧结论直接升级为徘徊/逗留。为减少模型调用，允许用便宜模型做候选筛选、强模型做事件复核。默认部署使用 [指定模型池配置](model-pool-profile.md)，适配器仍按 OpenAI-compatible 协议抽象，避免业务代码与模型名称耦合。

## 并发、模型池与故障策略

- 全局和每模型分别设置并发信号量；队列必须有 `maxsize`，生产者感知背压。
- 通用默认每次调用超时 30 秒，最多重试 2 次；指定模型池覆盖为单次 240 秒、逻辑请求总尝试不超过 2 次、冷却 300 秒。重试带指数退避和抖动，只覆盖超时、限流和临时服务错误，不覆盖认证、请求格式或模式错误。
- 默认连续失败 3 次或滑动窗口错误率达到 50% 时熔断；指定模型池冷却 300 秒后进入半开，仅放行 1 个探测请求。参数全部可配置。
- 模型选择综合优先级、能力、健康分、延迟、成本权重与剩余额度。切换时记录 `request_id`、原模型、备用模型、原因和尝试次数。
- 所有模型均不可用时，把任务写入可恢复失败队列并保存断点；不得丢帧、死循环或输出伪造结果。

## 断点与幂等

使用 SQLite（WAL）保存 `videos`、`chunks`、`events`、`model_calls` 和 `output_commits`。提交边界是“分析结果与输出记录均持久化”；输出样本使用稳定 ID（输入 SHA-256、摄像头 ID、事件类型、开始时间的规范化组合），恢复时通过 ID 去重。

断点恢复前比较输入大小/修改时间/快速哈希或完整哈希，以及配置、区域、提示词、解析器和模型版本指纹。不兼容时拒绝静默续跑，可由 CLI 明确选择从头运行或创建新 run。

## 测试重点

- 人工轨迹覆盖边界抖动、穿线、短暂丢失、ID 切换、徘徊折返、静止逗留和两类冲突。
- 模拟模型超时、429、认证失败、畸形 JSON、连续失败熔断、半开恢复和全部模型不可用。
- 中断于解码、模型返回、片段落盘和 JSONL 提交各阶段后恢复，验证无丢失、无重复。
- VFR/损坏视频、零长度视频、片段越界、Unicode 路径、重复输入和输出磁盘不足。
- 烟雾测试使用程序生成的短视频或 fixture，不依赖 `data/`。
