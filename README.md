# 3D-Speaker 声纹识别API

基于3D-Speaker模型的声纹识别服务，提供声纹注册、识别、删除等功能。

目前用于xiaozhi说话人识别，[xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server)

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
- `SIMILARITY_THRESHOLD` 相似度阈值，默认为`0.2`，范围为0到1，值越大表示更严格的匹配要求
- `TARGET_SAMPLE_RATE` 语音样本的采样率，默认为`16000`，单位为Hz

## 📚 API文档

启动服务后，访问以下地址查看API文档：

- Swagger UI: http://localhost:6008/docs
- ReDoc: http://localhost:6008/redoc
- OpenAPI JSON: http://localhost:6008/openapi.json
