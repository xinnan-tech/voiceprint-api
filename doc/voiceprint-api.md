# 声纹接口文档

本文档基于当前实现整理，接口统一挂载在 `/voiceprint` 前缀下。

## 0. 控制台入口

服务内置了一个简单控制台页面，访问路径如下：

- `GET /console`

控制台页面内部调用的是 `/voiceprint/console` 前缀下的接口，用于内网场景下的快速操作与调试。

## 1. 鉴权说明

除非服务端未配置 `authorization`，否则所有接口都需要通过请求头传入令牌。

请求头：

```http
Authorization: <你的接口令牌>
```

## 2. 术语说明

- `speaker_id`：本次请求提交的说话人标识。
- `existed_speaker_ids`：注册时用于自动关联的候选正式说话人列表，使用英文逗号分隔。
- `is_temp`：是否标记为临时声纹。
- `real_speaker_id`：系统自动匹配到的真实说话人 ID，仅在服务内部落库，不在当前注册响应体中单独返回字段，而是体现在 `msg` 文案里。

## 3. 注册声纹

### 3.1 POST /voiceprint/

注册新的声纹特征。

请求类型：`multipart/form-data`

表单字段：

| 字段名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| speaker_id | string | 是 | 说话人 ID |
| is_temp | bool | 否 | 是否保存为临时声纹，默认 `true` |
| existed_speaker_ids | string | 否 | 用于自动关联的候选说话人 ID，逗号分隔 |
| file | file | 是 | WAV 音频文件 |

行为说明：

- 服务会先校验音频文件合法性。
- 如果传入 `existed_speaker_ids`，系统会只在这些候选正式声纹中做相似度比对。
- 当匹配分数大于等于 `sample_similarity_threshold` 时，系统会将命中的正式说话人写入数据库字段 `real_speaker_id`。
- 当前响应不会直接返回 `real_speaker_id` 字段，而是通过 `msg` 提示是否发生自动关联。

请求示例：

```bash
curl -X POST 'http://127.0.0.1:8005/voiceprint/' \
  -H 'Authorization: your-token' \
  -F 'speaker_id=temp_user_001' \
  -F 'is_temp=true' \
  -F 'existed_speaker_ids=user_001,user_002' \
  -F 'file=@./sample.wav;type=audio/wav'
```

成功响应示例：

```json
{
  "success": true,
  "msg": "声纹登记成功",
  "id": "temp_user_001"
}
```

自动关联成功响应示例：

```json
{
  "success": true,
  "msg": "声纹登记成功，自动关联到 user_001",
  "id": "temp_user_001"
}
```

失败响应示例：

```json
{
  "detail": "无效的音频文件，请检查格式、采样率和时长"
}
```

### 3.2 POST /voiceprint/register

兼容旧客户端的废弃注册接口，参数与 `POST /voiceprint/` 完全一致。

说明：

- 已标记为 deprecated。
- 新接入统一使用 `POST /voiceprint/`。

## 4. 识别声纹

### POST /voiceprint/identify

根据输入音频在候选说话人集合中识别最可能的说话人。

请求类型：`multipart/form-data`

表单字段：

| 字段名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| speaker_ids | string | 是 | 候选说话人 ID，逗号分隔 |
| top_k | int | 否 | 返回前 K 个候选，默认 `3`，最小为 `1` |
| file | file | 是 | 待识别 WAV 音频文件 |

行为说明：

- 服务会先解析 `speaker_ids`，去重并去除空白项。
- 当 `speaker_ids` 为空字符串或只包含空白时，返回 `400`。
- 服务会在内存中解码并校验音频（非空、采样率不低于 8000Hz、时长 0.5～30 秒），不合法时返回 `400`，错误信息与注册接口一致。
- 如果识别命中，系统会刷新命中候选的 `last_used_at`。
- 返回结果中 `speaker_id` 为最高分候选；若最高分低于 `similarity_threshold`，则 `speaker_id` 返回空字符串，但 `candidates` 仍会保留评分结果。

请求示例：

```bash
curl -X POST 'http://127.0.0.1:8005/voiceprint/identify' \
  -H 'Authorization: your-token' \
  -F 'speaker_ids=user_001,user_002,user_003' \
  -F 'top_k=3' \
  -F 'file=@./query.wav;type=audio/wav'
```

成功响应示例：

```json
{
  "speaker_id": "user_001",
  "score": 0.85,
  "candidates": [
    {
      "speaker_id": "user_001",
      "score": 0.85
    },
    {
      "speaker_id": "user_002",
      "score": 0.72
    }
  ]
}
```

低于识别阈值响应示例：

```json
{
  "speaker_id": "",
  "score": 0.18,
  "candidates": [
    {
      "speaker_id": "user_001",
      "score": 0.18
    }
  ]
}
```

## 5. 获取说话人列表

### GET /voiceprint/

分页获取已注册的说话人列表。

查询参数：

| 参数名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| speaker_id | string[] | 否 | 按指定说话人 ID 过滤，可重复传参 |
| offset | int | 否 | 分页起始位置，默认 `0` |
| limit | int | 否 | 分页大小，默认 `100` |

请求示例：

```bash
curl -X GET 'http://127.0.0.1:8005/voiceprint/?speaker_id=user_001&speaker_id=user_002&offset=0&limit=100' \
  -H 'Authorization: your-token'
```

成功响应示例：

```json
{
  "offset": 0,
  "total": 2,
  "data": [
    "user_001",
    "user_002"
  ]
}
```

## 6. 获取指定声纹

### GET /voiceprint/{speaker_id}

根据说话人 ID 获取单条声纹记录是否存在。

路径参数：

| 参数名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| speaker_id | string | 是 | 说话人 ID |

行为说明：

- 当前接口返回的是存在性确认与基础提示信息，不返回特征向量内容。
- 命中记录后会刷新该说话人的 `last_used_at`。

请求示例：

```bash
curl -X GET 'http://127.0.0.1:8005/voiceprint/user_001' \
  -H 'Authorization: your-token'
```

成功响应示例：

```json
{
  "code": 0,
  "speaker_id": "user_001",
  "message": "获取声纹成功"
}
```

未找到响应示例：

```json
{
  "detail": "未找到说话人: user_001"
}
```

## 7. 删除声纹

### DELETE /voiceprint/{speaker_id}

删除指定说话人的声纹记录。

路径参数：

| 参数名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| speaker_id | string | 是 | 说话人 ID |

请求示例：

```bash
curl -X DELETE 'http://127.0.0.1:8005/voiceprint/user_001' \
  -H 'Authorization: your-token'
```

成功响应示例：

```json
{
  "success": true,
  "msg": "已删除: user_001"
}
```

## 8. 控制台接口

控制台接口统一挂载在 `/voiceprint/console` 下，不影响现有 `/voiceprint` 主接口。控制台页面入口为 `/console`（`/dash`、`/dash.html` 为等价别名），页面默认调用控制台专用接口。

### 8.1 GET /voiceprint/console/speakers

用于控制台加载说话人列表，支持以下查询参数：

- `speaker_id`：可选，按说话人 ID 过滤，支持逗号分隔。
- `offset`：分页起始位置。
- `limit`：分页大小。

返回结构与说话人列表接口一致，`data` 为 `SpeakerRead[]`。

### 8.2 GET /voiceprint/console/speakers/{speaker_id}

用于控制台查看单个说话人详情，返回 `SpeakerRead`：

```json
{
  "speaker_id": "user_001",
  "is_temp": true,
  "real_speaker_id": "real_user",
  "voice_data": "data:audio/wav;base64,UklGRi4uLg=="
}
```

其中 `voice_data` 为 Data URI，可直接赋值给前端音频标签的 `src` 使用。

### 8.3 GET /voiceprint/console/speakers/{speaker_id}/audio

用于控制台播放数据库里已保存的音频，返回 `audio/wav` 二进制流。

### 8.4 POST /voiceprint/console/speakers

用于控制台注册或覆盖保存声纹，请求类型为 `multipart/form-data`，支持字段：

- `speaker_id`
- `is_temp`
- `candidate_speaker_ids`
- `existed_speaker_ids`
- `file`

说明：

- 如果 `speaker_id` 已存在，则会覆盖现有声纹及音频数据。
- `candidate_speaker_ids` 与 `existed_speaker_ids` 两种字段名都兼容。

### 8.5 POST /voiceprint/console/identify

用于控制台上传音频并在候选集合中执行识别，字段包括：

- `speaker_ids`
- `top_k`
- `file`

返回结构与主识别接口一致。

### 8.6 DELETE /voiceprint/console/speakers/{speaker_id}

用于控制台删除指定说话人的声纹记录。

## 9. 错误码与常见失败场景

| HTTP 状态码 | 场景 | 说明 |
| --- | --- | --- |
| 400 | 音频文件非法 | 注册或识别时上传的音频不符合要求 |
| 400 | 候选说话人为空 | `speaker_ids` 或显式传入空的 `existed_speaker_ids` |
| 401 | 鉴权失败 | `Authorization` 缺失或错误 |
| 404 | 记录不存在 | 查询或删除目标说话人不存在 |
| 500 | 服务内部异常 | 模型推理、数据库访问或其他内部错误 |

## 10. 配置项补充

与本次接口行为直接相关的配置项：

| 配置项 | 说明 |
| --- | --- |
| similarity_threshold | 识别接口的匹配阈值 |
| sample_similarity_threshold | 注册时自动关联正式说话人的阈值 |
| target_sample_rate | 音频重采样目标采样率 |
| torch_num_threads | PyTorch CPU 推理线程数（仅 modelscope 回退后端使用），默认 `4`，可用环境变量 `TORCH_NUM_THREADS` 覆盖，合法范围 1～64 |
| inference_backend | 推理后端，`onnx_pool`（默认）或 `modelscope`（回退），可用环境变量 `INFERENCE_BACKEND` 覆盖 |
| onnx_model_path | ONNX 模型文件路径，默认 `data/models/campplus_cn_3dspeaker.onnx`，可用环境变量 `ONNX_MODEL_PATH` 覆盖 |
| inference_pool_size | 推理 worker 进程数，默认 `2`，可用环境变量 `INFERENCE_POOL_SIZE` 覆盖，合法范围 1～16 |
| onnx_num_threads | 每个 worker 的 ONNX Runtime intra-op 线程数，默认 `1`，可用环境变量 `ONNX_NUM_THREADS` 覆盖，合法范围 1～16 |

说明：

- `sample_similarity_threshold` 用于注册时的自动关联逻辑。
- `similarity_threshold` 用于识别接口判定最终 `speaker_id` 是否返回空字符串。

## 11. 推理后端与 ONNX 部署

### 11.1 架构说明

默认推理后端为 `onnx_pool`：

- 主进程负责音频解码、重采样、数据库读写与相似度计算，不加载推理模型。
- 推理在独立的 spawn worker 进程池中执行（`ProcessPoolExecutor` + spawn 上下文），每个 worker 加载一份 ONNX Runtime 会话，绕开 GIL 与 torch 线程争抢，多请求可并行推理。
- worker 内特征提取使用 torchaudio Kaldi Fbank（80 维、逐句均值归一化），与 ModelScope 原管线完全一致；embedding 网络（CAMPPlus，512 维输出）由 ONNX Runtime 执行，导出校验余弦相似度为 1.0。
- ONNX 模型缺失或进程池启动失败时自动回退 ModelScope 原管线，服务不中断。
- 识别与注册链路在进程池可用时全程免落盘：接口层内存解码校验后，服务层通过 `normalize_to_16k_mono` 在内存中完成首声道提取与 16kHz 重采样，波形直传进程池推理；注册链路的存储音频同样在内存中序列化为 16kHz 单声道 wav，不再产生临时文件。ModelScope 回退模式仍走原有临时文件链路，行为不变。

### 11.2 部署步骤

```bash
conda activate voiceprint
pip install -r requirements.txt
# 导出 ONNX 模型（依赖已缓存的 ModelScope 模型，导出后自动做精度校验）
python scripts/export_onnx.py
# 启动服务
python -m app.main
```

### 11.3 回退方式

设置 `inference_backend: modelscope`（或环境变量 `INFERENCE_BACKEND=modelscope`）即回到原 ModelScope 管线，行为与旧版本一致。

## 12. 单元测试

### 12.1 运行方式

```bash
conda activate voiceprint
# 全量测试（239 项，含真实 ONNX 模型集成测试，模型缺失时自动跳过）
python -m unittest discover -s tests
# 覆盖率统计（coverage 已加入 requirements.txt）
python -m coverage run --source=app -m unittest discover -s tests
python -m coverage report --skip-empty --omit='app/database/alembic/*'
```

### 12.2 覆盖范围

| 测试文件 | 覆盖内容 |
|---|---|
| test_voiceprint_service.py | 注册/识别/自动关联/多级根ID解析（缓存、循环、自引用）、分页聚合、免落盘链路、ModelScope 回退、异常传播 |
| test_voiceprint_db.py | 数据库层真实 ORM 集成测试（SQLite 内存库 + BYTEA 方言适配）：upsert 覆盖、过期清理、使用时间刷新、异常容错 |
| test_voiceprint_api.py | 主接口全路由：注册/识别/列表/详情/音频/删除，400/404/422/500 分支、阈值判定、旧字段兼容 |
| test_console_api.py | 控制台全路由与分页参数校验、OSError/ValueError 异常分支 |
| test_audio_utils.py | 解码校验边界（时长/采样率/非法字节）、内存归一化零落盘、双声道处理、临时文件清理 |
| test_inference_pool.py | ONNX 引擎输入校验、worker 函数守卫、真实模型进程池一致性（模型缺失自动跳过） |
| test_application.py | 应用生命周期、调度器启停、静态页面与文档路由、数据库初始化容错 |
| test_security.py / test_time_utils.py / test_health_api.py / test_config.py | 令牌校验、时区回退、健康检查、配置项 |

核心业务模块（接口层、服务层、数据库层、音频工具、应用装配、配置）覆盖率 100%（1447/1447 语句）；排除项为 Alembic 迁移脚本、main.py 启动入口、日志格式化与 database/service.py 的 PostgreSQL 专属逻辑，依赖真实环境验证。

新增测试文件：test_modelscope_pipeline.py（ModelScope 回退管线初始化/预热/CPU-GPU 分支）、test_version.py（代码版本与 BUILD.yaml 发布版本、README 安装命令一致性）。

## 13. 版本发布

当前正式版本：**1.0.0**。版本号统一维护在三处，由 test_version.py 保证一致性：

| 位置 | 用途 |
|---|---|
| app/core/version.py 的 VERSION | FastAPI 应用版本、OpenAPI 文档、日志标识 |
| BUILD.yaml 的 version | 慧码至一服务组件发布版本（snz1dpctl profile add voiceprint-api@1.0.0） |
| README.md 安装命令 | 用户安装指引 |

发布流程：修改三处版本号 → 全量测试通过 → 按 BUILD.yaml 构建多平台镜像（linux/amd64、linux/arm64）→ 发布服务组件。

镜像模型分发策略：

- ONNX 模型（约 28MB）直接打入镜像 `/app/data/models/campplus_cn_3dspeaker.onnx`，容器开箱即用 onnx_pool 后端，无需运行时联网下载模型；模型为平台无关的算子图，amd64/arm64 镜像共用同一文件。
- 模型文件不入 Git（.gitignore 排除 `*.onnx` 与 `/data/`），构建镜像前需先在构建机执行 `python scripts/export_onnx.py` 生成；Dockerfile 中显式 COPY 该文件，缺失时构建直接报错，避免产出静默回退 ModelScope 的镜像。
- `.dockerignore` 排除 `.git`、缓存、测试、logs/tmp/out 等非运行内容，但保留 `data/models`。
- 运行时替换模型：挂载卷覆盖 `/app/data/models`，或设置环境变量 `ONNX_MODEL_PATH` 指向新模型路径。
- BUILD.yaml 中 `data:/app/.modelscope` 卷仅用于 ModelScope 回退后端的模型缓存，onnx_pool 后端不依赖该卷。

### 12.3 测试约定

- 所有测试设置 `VOICEPRINT_SKIP_MODEL_INIT=1`，不加载真实模型，秒级完成。
- 数据库测试用 SQLite 内存库替换 `db_service.with_session`，通过 `@compiles(BYTEA, "sqlite")` 适配 PostgreSQL 列类型，无需外部数据库。
- 余弦相似度断言注意 float32 精度：512 维全 1 向量归一化后余弦可能略大于 1，精确断言需使用单位基向量。
