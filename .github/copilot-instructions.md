# 项目指南

## 行为规范

- 始终用中文回复；不要客套，直接提供方案与代码。
- 以产品实现为目标理解需求，默认给出可落地的实现方案。
- 代码示例必须简洁完整且可运行；禁止片段式示例或伪代码。

## 运行环境

- 先执行 `conda activate voiceprint`，禁止切换到其他环境名。
- 依赖统一用 requirements.txt 管理；禁止直接安装或使用 pipenv/poetry。

## 代码风格

- Python 3.12 + FastAPI；路径处理统一使用 `pathlib`，禁止 `os.path`。
- 函数/变量用下划线命名，类用驼峰命名；变量名需清晰（禁止 x、y、temp）。
- 每个函数和类必须有文档字符串；复杂逻辑写必要注释；遵循 PEP 8，使用 Black/ruff 保持格式。
- 错误处理避免宽泛捕获，禁止裸 `except Exception`。

## 目录结构

- 后端核心位于 [src/app](../app)：
  - 接口层 [api/v1](../app/api/v1) 统一路由。
  - 服务层 [services](../app/services) 处理业务逻辑与集成。
  - 工具层 [utils](../app/utils) 提供通用工具。
- 数据模型只放在 [database/models](../app/database/models) 使用 SQLAlchemy ORM，禁止原始 SQL。
- 迁移使用 Alembic；生成新 revision 后同步更新 [database/service.py](../app/database/service.py) 的 `last_version`。

## 开发约定

- 统一使用 FastAPI，API 设计遵循 RESTful，接口文档保存放在[文档](../doc)目录。
- 所有数据库操作通过 ORM 完成，使用事务管理；禁止手动管理连接或裸事务。
- 新功能必须附带单元测试或集成测试；变更后端 API 时同步更新前端调用及文档。
