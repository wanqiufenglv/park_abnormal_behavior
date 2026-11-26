# ShareGPT 三路输出与质量契约

## 路由文件

采用 UTF-8 JSONL，每行一个事件样本，并根据主标签写入唯一文件：

- `boundary_crossing_sharegpt.jsonl`：越界。
- `loitering_sharegpt.jsonl`：徘徊。
- `prolonged_stay_sharegpt.jsonl`：逗留。

即使某类没有事件，也生成对应空文件。事件先写入原子分段，最终物化时根据顶层 `label` 路由；恢复运行不得产生重复稳定 ID。

## 样本结构

```json
{
  "id": "evt_<stable_id>",
  "label": "loitering",
  "label_zh": "徘徊",
  "conversations": [
    {
      "from": "human",
      "value": "<video>\n请用自然语言说明图中哪个人、车辆或物体出现了异常行为，并指出异常行为类型。"
    },
    {
      "from": "gpt",
      "value": "异常对象：画面中央反复往返的白色车辆；异常行为：徘徊。该车辆在监测区持续移动并多次折返。"
    }
  ],
  "videos": ["clips/evt_<stable_id>.mp4"],
  "metadata": {
    "schema_version": "1.0",
    "source_video_id": "sha256:...",
    "source_video_name": "3_te1.mp4",
    "camera_id": "camera_001",
    "zone_id": "Z1",
    "target_id": "vehicle_1",
    "target_type": "vehicle",
    "target_description": "画面中央反复往返的白色车辆",
    "label": "loitering",
    "label_zh": "徘徊",
    "confidence": 0.91,
    "reasoning_summary": "该车辆在监测区持续移动并多次折返。",
    "evidence": [
      {"time_s": 12.4, "observation": "进入监测区"},
      {"time_s": 72.8, "observation": "多次返回相同位置"}
    ],
    "thresholds": {"window_s": 60, "presence_ratio": 0.8},
    "needs_review": false,
    "clip_start_s": 7.4,
    "clip_end_s": 78.1,
    "event_start_s": 12.4,
    "event_end_s": 72.8,
    "model_trace_ids": ["req_..."],
    "config_fingerprint": "sha256:...",
    "prompt_version": "...",
    "created_at": "RFC3339"
  }
}
```

助手回答只使用自然语言说明“哪个目标发生哪种异常行为”，不得输出检测框、归一化坐标或 JSON。目标描述应使用可见且非身份化的特征，如画面位置、衣着、车辆颜色或相对设备位置。不得推断身份、动机、健康状态或受保护属性。

内部规则仍使用坐标、时间和轨迹；标签、置信度、判读摘要、证据和实际阈值保存在 `metadata`，供路由、追溯和质检使用。`reasoning_summary` 是可审计的判读摘要，不是隐藏思维链。

## dataset_info 映射

项目生成的 `dataset_info.json` 必须分别包含三个数据集条目，每个条目映射自己的路由文件，统一使用：

```json
{
  "formatting": "sharegpt",
  "columns": {"messages": "conversations", "videos": "videos"},
  "tags": {
    "role_tag": "from",
    "content_tag": "value",
    "user_tag": "human",
    "assistant_tag": "gpt"
  }
}
```

## 旁路输出

- `review.jsonl`：证据不足、规则冲突、模型分歧或时间不确定性较大的事件。
- `failures.jsonl`：输入损坏、模型池耗尽或截片失败等错误，不含密钥。
- `manifest.jsonl`：源视频、片段、稳定 ID、SHA-256、时间范围和相对路径。
- `quality_report.json`：三个路由合计、通过/失败数、问题码和参考标签一致率。

## 质量规则

质量工具至少检查：三个路由文件均存在；每条顶层标签与路由一致；ShareGPT 角色与媒体占位符正确；自然语言回答非空，并同时包含目标描述和中文异常类型；`metadata` 中标签、时间、置信度、证据、阈值和追溯字段完整；媒体存在且可解码；片段覆盖事件；稳定 ID 无重复；路径不逃逸数据集根目录；任何训练记录不包含 API Key 或授权头。
