# 3D-Speaker 声纹识别API

基于3D-Speaker模型的声纹识别服务，提供声纹注册、识别、删除等功能。

## 🛠️ 安装和配置

### 1. 安装依赖

```bash
# 下载依赖模型
modelscope download iic/speech_campplus_sv_zh-cn_3dspeaker_16k
# 添加数据库服务
snz1dpctl profile add postgres@14.10
# 添加声纹识别服务
snz1dpctl profile add voiceprint-api@0.0.4 \
  --volume /root/.cache/modelscope/hub/models/iic/speech_campplus_sv_zh-cn_3dspeaker_16k:/app/.modelscope/models/iic/speech_campplus_sv_zh-cn_3dspeaker_16k:z \
  --overlay
```

### 2. 数据库配置

使用PostgreSQL作为数据库，确保已安装并运行PostgreSQL服务:

```bash
snz1dpctl alone start postgres
```

并创建一个名为 `voiceprint` 的数据库：

```bash
snz1dpctl alone exec -ti postgres -- \
  psql -U postgres -c "CREATE DATABASE voiceprint;"
```

### 3. 服务启动

```bash
snz1dpctl alone start voiceprint-api
```

> **注意**: 确保在启动服务前，数据库服务已正确配置并运行。

### 4. 配置文件

使用环境变量方式配置数据库连接信息。

- `DATABASE_URL` 数据库连接配置，使用环境变量方式配置数据库连接信息。
  默认为`postgresql://postgres:snz1dp9527@postgres:5432/voiceprint`
- `DATABASE_POOL_SIZE` 数据库连接池大小，默认为`5`
- `DATABASE_MAX_OVERFLOW` 数据库连接池最大溢出数量，默认为`10`
- `DATABASE_ECHO` 是否启用SQL回显，默认为`false`
- `SIMILARITY_THRESHOLD` 相似度阈值，默认为`0.4`，范围为0到1，值越大表示更严格的匹配要求
- `SAMPLE_SIMILARITY_THRESHOLD` 相同说话人自动关联阈值，默认为`0.6`
- `TARGET_SAMPLE_RATE` 语音样本的采样率，默认为`16000`，单位为Hz
- `TEMP_VOICEPRINT_CLEANUP_ENABLED` 是否启用临时声纹自动清理，默认为`true`
- `TEMP_VOICEPRINT_RETENTION_DAYS` 临时声纹保留天数，默认为`10`
- `TEMP_VOICEPRINT_CLEANUP_HOUR` 临时声纹清理任务执行小时，默认为`3`
- `TEMP_VOICEPRINT_CLEANUP_MINUTE` 临时声纹清理任务执行分钟，默认为`0`

服务启动后会通过定时任务每天夜间清理超过保留天数且长期未使用的临时声纹数据。清理条件仅针对 `is_temp=true` 且 `last_used_at` 早于保留窗口的记录。

## 📚 API文档

启动服务后，访问以下地址查看API文档：

- Swagger UI: <http://localhost:6008/docs>
- ReDoc: <http://localhost:6008/redoc>
- OpenAPI JSON: <http://localhost:6008/openapi.json>

## 控制台

服务启动后，可通过以下地址访问内置控制台：

- 控制台页面: <http://localhost:6008/console>

控制台提供以下能力：

- 说话人列表查询与详情查看
- 声纹注册与同 speaker_id 覆盖更新
- 声纹识别
- 删除声纹
- 播放数据库中已保存的音频
- 播放本次上传待提交的本地音频预览

控制台页面调用的是一组单独的控制台接口，统一挂载在 `/voiceprint/console` 下，适合内网或受控环境使用。
