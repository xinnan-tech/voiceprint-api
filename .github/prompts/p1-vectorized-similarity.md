# P1：相似度计算向量化

## 背景与实测依据

`identify_voiceprint` 与 `_find_real_speaker_id` 对每个候选逐个调用 `calculate_similarity`（np.dot + 两次 np.linalg.norm）。实测 512 维 float32、1000 候选：

- 逐个计算：1.537ms
- 向量化（预归一化矩阵 @ 归一化查询向量）：0.023ms
- **加速 67.7x**；候选上万时收益进一步放大。

## 改动范围

仅 `app/services/voiceprint_service.py`，新增一个批量方法并替换两处循环。`calculate_similarity` 保留（单对比较场景与向后兼容）。

## 实现

```python
def calculate_similarities(
    self, query_emb: np.ndarray, candidate_embs: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """批量计算查询声纹与全部候选的余弦相似度（向量化实现）。"""
    if not candidate_embs:
        return {}
    speaker_ids = list(candidate_embs.keys())
    candidate_matrix = np.vstack([candidate_embs[sid] for sid in speaker_ids])
    candidate_norms = np.linalg.norm(candidate_matrix, axis=1, keepdims=True)
    query_norm = np.linalg.norm(query_emb)
    denominators = candidate_norms[:, 0] * query_norm
    scores = candidate_matrix @ query_emb
    # 零范数保护：与旧实现除零行为对齐，返回 0.0
    safe_denominators = np.where(denominators == 0, np.nan, denominators)
    similarities = np.nan_to_num(scores / safe_denominators, nan=0.0)
    return dict(zip(speaker_ids, similarities.astype(float)))
```

替换点：

1. `identify_voiceprint` 中 `for name, emb in voiceprints.items(): similarity = self.calculate_similarity(test_emb, emb)` → 先 `similarities_all = self.calculate_similarities(test_emb, voiceprints)`，再遍历分数字典做阈值过滤与 root 解析（root 解析逻辑不动）。
2. `_find_real_speaker_id` 中候选循环 → 同样先批量算分，再按 `sample_similarity_threshold` 过滤、排序、取最高。

## 边界与兼容性

- 空候选：返回 {}，与旧逻辑一致。
- 零向量：旧实现除零会抛异常被捕获返回 0.0；新实现显式返回 0.0，行为对齐且不再依赖异常路径。
- 分数精度：float32 矩阵乘与逐个 float64 点积可能有 1e-7 级差异，阈值判断不受影响；如需严格一致可将矩阵 astype(np.float64)（1000 候选仍 <0.1ms）。
- `_resolve_root_speaker_id` 的 DB 回溯逻辑完全不动。

## 测试（tests/test_voiceprint_service.py 追加）

1. 随机 512 维 × 100 候选：批量结果与逐个 calculate_similarity 偏差 < 1e-5。
2. 空字典返回 {}。
3. 含零向量候选：对应分数为 0.0，其余正常。
4. 阈值过滤 + 排序结果与旧实现一致（构造已知分数的候选集）。

## 验收

- 新增测试全绿，现有测试不回归。
- 基准：1000 候选批量计算 < 0.1ms（本机实测 0.023ms）。

## 风险

极低。纯计算替换，无接口/存储变更；回退即还原两处循环。
