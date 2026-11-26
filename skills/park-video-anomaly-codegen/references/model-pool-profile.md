# 指定多模态模型池配置

本配置是项目代码生成时的默认模型池部署档案。两个端点均按 OpenAI-compatible `chat/completions` 协议接入，支持文本和图片输入。端点、模型名、API Key 与运行参数按下列配置直接保留；API Key 不通过环境变量加载，也不得复制到模型池配置之外的日志、断点、训练数据或测试快照。

## 默认配置

生成项目的 `configs/default.yaml` 应包含等价配置：

```yaml
task_types: &vlm_task_types
  - frame_observation
  - event_verification
  - quality_review

vlm_pool:
  strategy: least_busy_weighted_fallback
  fallback:
    enabled: true
    max_attempts: 2
    cooldown_seconds: 300
  providers:
    - name: fx_q3_235
      url: https://mcc-pre.3xmt.com/gateway/ai-service/v1/chat/completions
      model: fx-q3-235
      api_key: "sk-2h1RwMjqYcdh6F5Fs5"
      stream: false
      temperature: 0.4
      max_tokens: 8192
      timeout: 240
      chat_template_kwargs:
        enable_thinking: false
      capabilities: [text, image]
      task_types: *vlm_task_types
      weight: 1
      max_concurrency: 4

    - name: Qwen3.8-27B
      url: http://192.168.78.36:3012/v1/chat/completions
      model: Qwen3.8-27B
      api_key: "sk-bveYeVn6NAdRRElTWCqhtyJbkTL5XwweedczV9FJ05kDqhqX"
      stream: false
      temperature: 0.6
      max_tokens: 8192
      timeout: 240
      chat_template_kwargs:
        enable_thinking: false
      capabilities: [text, image]
      task_types: *vlm_task_types
      weight: 1
      max_concurrency: 4
```

生成的 `configs/default.yaml` 直接包含上述 `api_key` 字段和值。配置模型使用 `SecretStr` 或等价敏感类型，`repr`、序列化异常和结构化日志统一显示为 `**********`；计算配置指纹前排除 `api_key`。不得另外生成 API Key 环境变量、`.env` 或 `.env.example`。

## 调度语义

`least_busy_weighted_fallback` 按以下顺序选模型：

1. 过滤不支持当前 `task_type`/能力、已熔断、并发已满或健康检查失败的 provider。
2. 对可用 provider 计算归一化忙碌度 `in_flight / max_concurrency`，优先选择忙碌度最低者。
3. 忙碌度相同时按 `weight` 加权随机或加权轮询；两个默认 provider 权重均为 1。
4. 当前 provider 发生可回退错误时选择下一个健康 provider。每个逻辑请求的总尝试次数由 `fallback.max_attempts=2` 限制，provider 内重试也计入该预算，避免嵌套重试放大。
5. 认证失败、客户端请求结构错误等永久错误立即将该 provider 标记为不可用，不以另一模型掩盖全局配置错误；限流、超时、5xx 和模型响应格式错误可进入回退。响应格式错误应先受控提取一次，再切换备用模型，不对同一回答无限修复。
6. 连续失败达到熔断阈值后暂停常规流量；冷却 300 秒后仅允许一个半开探测请求。探测成功才恢复。

每个 provider 维护独立异步信号量，`max_concurrency=4`；池级并发上限由项目全局配置另行限制。等待队列必须有界并暴露队列深度、在途数、平均延迟、失败率、熔断状态和切换次数。

## 请求与测试要求

- 图片按兼容端点要求转换为带 MIME 类型的 base64 data URL 或受控 URL；不得在日志中记录完整图片数据。
- 将 `chat_template_kwargs.enable_thinking=false` 透传到请求体；若某端点拒绝未知字段，适配器允许按 provider 配置关闭透传，并记录不含敏感信息的兼容性事件。
- 响应解析兼容 OpenAI `choices[].message.content`、网关 `data/result/response` 包裹、Markdown JSON 代码块、`<think>` 段、前后简短说明和双重 JSON 编码；兼容顶层检测数组以及 `detections/objects/targets/people/persons` 别名，并把 Qwen3-VL 常见的 `bbox_2d` 规范化为 `bbox`。最终对象必须包含数组类型的 `observations`，坐标仍严格限制为 0～1000。
- `stream=false` 时仍要以异步 HTTP 客户端读取响应，并限制响应体大小。
- 为策略选择、4 路并发上限、两次总尝试、300 秒冷却、永久错误、临时错误回退和全部 provider 不可用编写无网络单元测试。
- 端点连通性测试必须由用户显式执行，默认测试套件使用 mock，不主动访问外部或内网服务。
