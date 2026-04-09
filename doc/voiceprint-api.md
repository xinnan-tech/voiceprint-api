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

控制台接口统一挂载在 `/voiceprint/console` 下，不影响现有 `/voiceprint` 主接口。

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

说明：

- `sample_similarity_threshold` 用于注册时的自动关联逻辑。
- `similarity_threshold` 用于识别接口判定最终 `speaker_id` 是否返回空字符串。
