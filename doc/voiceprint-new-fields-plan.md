## Plan: 声纹新增字段打通

围绕 VoicePrint 新增字段完成全量闭环，但本次只让 is_temp、last_used_at、real_speaker_id 生效，不保存 voice_data。核心实现思路是：扩展注册接口入参，引入 candidate_speaker_ids 作为自动比对候选集合；注册时先提取特征并在候选正式声纹中匹配，命中后保留本次传入的 speaker_id，同时把命中的真实人写入 real_speaker_id；识别或查询时补充 last_used_at 更新；最后补齐 Alembic 迁移、初始化版本号和测试。

**Steps**

1. 梳理并固化字段语义与约束。确认 speaker_id 继续保存本次传入值，real_speaker_id 保存自动匹配到的真实人 ID；所有注册请求都触发自动比对；voice_data 本次不接入；候选集合由注册接口新增 candidate_speaker_ids 提供。
2. 调整接口与请求模型。更新注册接口入参，支持 is_temp 和 candidate_speaker_ids，并明确默认值、校验规则和兼容性策略。此步骤为后续服务层实现前置依赖。
3. 扩展数据库访问层。修改保存逻辑以落库 is_temp、real_speaker_id，并改造查询方法，支持按 speaker_id 列表拉取候选正式声纹、按条件筛选临时/正式记录，以及在识别或查询后更新 last_used_at。此步骤依赖步骤 2 的字段定义。
4. 重构服务层注册流程。注册时执行音频校验、特征提取、候选声纹加载、相似度比对、真实人命中判定与落库；命中时写入 real_speaker_id，未命中则保持为空。需要明确只使用 candidate_speaker_ids 对应记录作为比对范围，并避免把临时记录作为候选。此步骤依赖步骤 3。
5. 补充查询与识别的使用逻辑。列表/单条查询保留现有对外行为，但在合适入口更新 last_used_at；识别链路保持返回结构不变，同时只在读取命中候选后更新相关记录使用时间。此步骤可与步骤 4 并行细化，但依赖步骤 3 提供更新时间能力。
6. 处理数据库迁移与初始化版本。新增 Alembic revision，把 voiceprints 表补齐新增字段、索引及必要约束；同时更新 database/service.py 中的 last_version，避免新库初始化后版本号仍停留在旧值。此步骤可与步骤 4 并行开发，但上线前必须完成。
7. 补齐测试与文档。新增针对注册自动关联、未命中、last_used_at 更新时间、接口参数校验的测试；如果项目要求接口文档落盘，则同步补充注册接口的字段说明和行为定义。此步骤依赖步骤 2 到 6 完成。

**Relevant files**

- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/database/models/voiceprint/model.py — 已新增 is_temp、last_used_at、real_speaker_id，需要作为字段语义与迁移的基准。
- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/models/voiceprint.py — 需要扩展注册请求/响应相关模型或新增内部 DTO，承接 is_temp 与 candidate_speaker_ids。
- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/api/v1/voiceprint.py — 需要修改注册接口表单参数与参数校验，并保持现有路由兼容。
- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/services/voiceprint_service.py — register_voiceprint 是主流程改造点，需要加入候选比对、自动关联与更新时间调用。
- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/database/voiceprint_db.py — save_voiceprint、get_voiceprints、count_voiceprints 需要扩展条件与更新时间支持，避免服务层直接操作 ORM。
- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/database/service.py — 需要同步 last_version 到新 revision。
- /Users/neeker/工作/技术开发平台/人工智能平台/语音识别/voiceprint-api/app/database/alembic/versions/289442e9b00c_init.py — 当前仅有初始 revision，可作为新增迁移的对照基线。

**Verification**

1. 在 voiceprint 环境下运行测试，覆盖注册命中候选、未命中候选、is_temp 默认值、real_speaker_id 落库、last_used_at 更新行为。
2. 对注册接口做手工验证：分别提交带 candidate_speaker_ids 和不带 candidate_speaker_ids 的请求，检查响应与数据库记录是否符合字段语义。
3. 对识别/查询接口做手工验证，确认读取既有声纹后 last_used_at 被刷新，且不影响现有返回结构。
4. 生成并执行 Alembic migration，验证老库升级与新库初始化都能得到包含新增字段的 voiceprints 表，且 version 表版本号正确。

**Decisions**

- 包含范围：is_temp、last_used_at、real_speaker_id 的接口、服务、DB、迁移、测试闭环。
- 排除范围：voice_data 的持久化与后续分析逻辑，本次只保留模型字段，不接入业务链路。
- 自动关联规则：注册时始终触发；speaker_id 保存本次传入值；real_speaker_id 保存命中的真实人 ID；候选集合由注册接口新增 candidate_speaker_ids 提供；添加一个用于匹配相同说话人的阈值配置常量 sample_similarity_threshold。
- 当前不做单独“临时转正式”接口；real_speaker_id 只在注册自动比对阶段写入。

**Further Considerations**

1. 需要在实现阶段确认 last_used_at 的刷新入口是否只放在识别成功路径，还是查询列表/单条详情也算“使用”。当前建议识别和单条读取都刷新，列表查询不批量刷新，避免无意义写放大。
2. 需要在实现阶段确认 candidate_speaker_ids 的表单格式。当前建议沿用识别接口风格，使用逗号分隔字符串，以减少接口风格分裂。
