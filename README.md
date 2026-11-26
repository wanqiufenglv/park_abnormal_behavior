# 园区视频异常行为分析与训练数据生成

本项目以流式方式分析园区监控视频，识别越界、徘徊和逗留事件，截取异常片段，并输出适用于 LLaMA-Factory/Qwen3-VL 的 ShareGPT JSONL 数据。项目包含有界并发、多模态模型池、故障切换、SQLite/WAL 断点、结构化日志、进度统计、视频追溯和独立质量校验。

“异常”仅表示满足配置规则、需要关注，不用于判断人员身份、动机、健康状况或危险性。

## 行为定义

| 标签 | 定义 | 默认确认阈值 |
|---|---|---|
| `boundary_crossing` / 越界 | 人员脚底点由允许侧进入禁区或穿过警戒线 | 禁止侧持续 2 秒且至少 3 次有效观测 |
| `loitering` / 徘徊 | 人员在监测区持续出现并反复移动、折返或回访 | 60 秒窗口、出现占比至少 80%，并满足运动证据 |
| `prolonged_stay` / 逗留 | 人员在设备或监测区域长时间、小范围、低速停留 | 120 秒窗口、出现占比至少 80%，活动直径不超过画面短边 10%，中位速度低于画面短边 1%/秒 |

阈值并非跨园区的通用标准。上线前应根据摄像头视角、区域用途、采样率和误报成本，在 `configs/default.yaml` 中按项目标定。

## 数据参考

当前 `data/` 包含 691 个已分类短视频：越界 210、徘徊 161、逗留 320，并提供 `分类清单.csv`。当文件的直接父目录为 `越界/徘徊/逗留` 或对应英文标签时，默认进入已标注目录模式：目录标签负责路由，模型与轨迹负责确定异常对象和自然语言描述。父目录标签不发送给模型。可在配置中设置 `pipeline.infer_label_from_parent: false`，强制只使用摄像头区域与时序规则。质量阶段可以使用分类清单计算输出与参考标签的一致率。

## 安装

支持 Python 3.10 或更高版本。安装依赖后直接执行根目录 Python 脚本，不要求安装 `park-anomaly` 命令：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

若系统安装了 FFmpeg，请保证 `ffmpeg` 和 `ffprobe` 位于 `PATH`。FFmpeg 能保留音频并提供更准确的片段边界；OpenCV 是无音频的备用后端。

若 `ffprobe` 在 Conda 环境中存在但因 DLL 问题异常退出，程序会自动回退到 OpenCV。可单独安装备用后端：

```powershell
python -m pip install opencv-python-headless
```

## 摄像头区域配置

坐标统一归一化到 `[0, 1]`。人物优先使用检测框底边中心（脚底点）判断区域关系。根据真实画面编辑 [configs/cameras.example.yaml](configs/cameras.example.yaml)，配置禁区、徘徊区和逗留区：

- `kind: polygon`：至少三个点，适合禁入区和监测区。
- `kind: line`：两个点，线的正侧视为禁止侧。
- `behaviors`：该区域启用的行为标签列表。

默认配置仅是可运行示例，其区域不能直接用于生产摄像头。

## 模型池

`configs/default.yaml` 已按要求直接定义两个 OpenAI-compatible 多模态模型和 API Key。调度策略为 `least_busy_weighted_fallback`：先过滤能力、任务类型、熔断状态和并发容量，再选择归一化忙碌度最低的模型；忙碌度相同时按权重选择。

- 每模型最大并发：4。
- 单次超时：240 秒。
- 每个逻辑请求总尝试：最多 2 次，包括同模型尝试和跨模型回退。
- 连续失败默认 3 次后熔断，300 秒后执行一次半开探测。
- 认证和请求结构错误不会盲目重试；超时、限流和 5xx 可回退。
- 模型返回代码块、`<think>` 段、网关 `data/result` 包裹或双重 JSON 编码时会自动提取；仍缺少 `observations` 数组时切换备用模型。

API Key 会在对象表示、日志、异常、断点和质量报告中脱敏，但因为它们直接保存在配置中，请勿将仓库推送到公开位置。

模型应为每个抽样帧返回严格 JSON：

```json
{
  "observations": [
    {
      "target_id": "person_1",
      "bbox": [100, 200, 300, 800],
      "foot_point": [200, 800],
      "confidence": 0.92,
      "visible": true,
      "action": "沿通道行走"
    }
  ]
}
```

`bbox` 和 `foot_point` 使用 Qwen3-VL 的 0～1000 坐标体系。程序完成范围与顺序校验后转换为内部 0～1 坐标，用于区域和轨迹计算。

## 运行分析

直接运行：

```powershell
python main.py analyze `
  --input data `
  --output outputs/run-001 `
  --config configs/default.yaml `
  --camera-config configs/cameras.example.yaml `
  --camera-id camera_001
```

输入单个视频文件或视频文件夹：

```powershell
python main.py analyze --input data/越界/0_te1.mp4 --output outputs/file-run
python main.py analyze --input data --output outputs/folder-run
```
python main.py analyze --input E:\航天\park_abnormal_behavior\data\逗留\1_te1.mp4 --output outputs/file-run
输入 USB 摄像头编号或网络摄像头地址：

```powershell
python main.py analyze --input 0 --output outputs/camera-run --max-seconds 600
python main.py analyze --input "rtsp://user:password@camera-host/stream" `
  --output outputs/rtsp-run --max-seconds 600
```

省略 `--max-seconds` 时摄像头持续处理，直到用户中断。日志和断点不会记录网络地址中的用户名、密码或查询参数。实时摄像头无法回看尚未落盘的完整原流，因此事件片段由有界抽帧缓冲生成；文件和文件夹输入仍采用原视频精确截片。

输入可以是单个视频、递归目录，或每行一个路径的 UTF-8 清单。JSONL 清单行也可使用 `{"path":"..."}`。生产者和视频 worker 之间使用有界队列形成背压；跨视频并发，同一视频内按 PTS 顺序提交行为状态。每次模型请求携带最多 `context_frames` 张按时间排序的图片和上一帧目标摘要，帮助模型维持跨帧目标 ID，同时保持固定内存上限。运行期间每 10 秒输出一次 JSON 进度日志，包含视频/帧/事件计数、队列深度、吞吐和模型健康状态。

## 断点恢复

运行状态保存在输出目录的 `checkpoint.sqlite`，使用 WAL 和同步事务。每个已提交帧记录视频 PTS、输入指纹、排除 API Key 的配置指纹、行为状态快照、模型调用和输出事件。

```powershell
python main.py resume --input data --output outputs/run-001 --camera-id default
```

恢复前会校验输入和配置指纹；视频或配置变化时拒绝静默续跑。若旧运行已经完成但没有产生任何事件，配置升级后允许安全地从头重跑该视频。稳定事件 ID 与原子分段输出确保恢复后不重复写入样本。实时摄像头无法按历史 PTS 精确恢复，重新执行会创建新的采集会话。

## 输出

```text
outputs/run-001/
├─ clips/                     异常视频片段
├─ .segments/                 原子提交的单事件记录
├─ boundary_crossing_sharegpt.jsonl  越界数据
├─ loitering_sharegpt.jsonl           徘徊数据
├─ prolonged_stay_sharegpt.jsonl      逗留数据
├─ dataset_info.json          数据集字段映射
├─ manifest.jsonl             片段哈希与追溯清单
├─ review.jsonl               规则冲突或需人工复核事件
├─ failures.jsonl             可恢复/不可恢复失败
├─ quality_report.json        质量报告
└─ checkpoint.sqlite          断点数据库
```

ShareGPT 的用户消息包含一个 `<video>` 占位符，`videos` 数组包含对应相对路径。助手消息只使用自然语言说明哪个人、车辆或物体发生了越界、徘徊或逗留。标签、时间范围、置信度、判读摘要、证据、实际阈值和 `needs_review` 保存在 `metadata` 中，用于路由、追溯和质检，不作为训练回答中的结构化 JSON 展示。

仓库中的三个 `examples/*.sharegpt.example.jsonl` 和 `examples/quality_report.example.json` 给出了脱敏格式样例。

## 质量校验

```powershell
python main.py validate `
  --dataset outputs/run-001 `
  --workers 4 `
  --reference-csv data/分类清单.csv
```

校验范围包括 JSON/Schema、媒体存在与可解码性、占位符数量、时间范围、标签、证据、追溯字段、重复 ID、路径逃逸和凭据泄漏。没有媒体后端时可使用 `--skip-media` 仅执行结构校验。参考标签一致率是辅助指标，不能替代人工业务验收。

## 模型状态与测试

查看不含密钥的模型池状态，不会发起网络请求：

```powershell
python main.py models --config configs/default.yaml
```

运行标准库测试和静态检查：

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src tests
ruff check src tests
mypy src
```

测试默认使用 mock 模型，不访问外部或内网端点，也不读取 `data/`。

## 实现限制

- 多模态模型负责可见人物、框、脚底点和动作描述；最终区域几何与时间阈值由确定性规则复核。
- 当前跨帧 `target_id` 主要依赖模型保持一致。复杂遮挡场景建议接入专用行人检测与 ReID/跟踪器，并沿用 `TargetObservation` 接口。
- 当前使用粗采样触发时序事件；`fine_fps` 已进入配置，后续可在候选窗口增加细采样二次复核。
- 未标定相机时只报告归一化像素尺度，不声称真实米数或真实速度。
- 默认摄像头区域是示例，必须结合实际监控画面重新标注。
"# park_abnormal_behavior" 
