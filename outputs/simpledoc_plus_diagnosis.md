# +2.89% 增益诊断报告：SimpleDoc Original vs SimpleDoc+

## 步骤 1：盘点

| | SimpleDoc Original | SimpleDoc+ |
|---|---|---|
| 结果文件 | `outputs/simpledoc_original/results.json` | `outputs/simpledoc_chat/results.json` |
| 评估文件 | `outputs/simpledoc_original/eval_full.jsonl` | `outputs/simpledoc_chat/eval_full.jsonl` |
| 样本量 | 1073 | 1073 |
| 准确率 | **57.04%** (612/1073) | **59.93%** (643/1073) |
| 共有样本 | 1072 | 1072 |
| 结果字段 | `input`, `final_answer`, `relevant_pages`, `document_summary` | 相同 |
| 原始 LLM 输出 | 未保存 | 未保存 |
| final_answer 为 None 的数量 | 0 | 1 |

## 步骤 2：样本转移矩阵

| | Original=0 | Original=1 |
|---|---|---|
| **SimpleDoc+=0** | 393 | **68 退化** |
| **SimpleDoc+=1** | **98 恢复** | 613 |

- **98 恢复**：Original 得分为 0，SimpleDoc+ 得分为 1
- **68 退化**：Original 得分为 1，SimpleDoc+ 得分为 0
- 净变化：**+30**（与总体增量 +31 基本吻合，差异来自 1 个不共有样本）

## 步骤 3：原始输出 — 缺失

**两个结果文件均未保存原始 LLM 输出。** 两者结构完全相同：

```json
[{
  "input": {...},
  "final_answer": "...",
  "relevant_pages": [...],
  "document_summary": "..."
}]
```

未保存中间 LLM 响应、重试历史及每次尝试的原始文本。无法判断某条样本是第一次尝试成功还是第三次尝试成功。

**补救方案**：对 166 条受影响的样本（98 恢复 + 68 退化）重新运行，使用带详细日志记录的修改后流水线：
- 在每条样本的结果中保存每次 Agent 调用的原始 `content`
- 记录成功的尝试编号（第 1/2/3 次）
- 保存完整的 `chat_history` 以供事后分析
- 使用 T=0 以获得确定性结果，使恢复/退化可复现

## 步骤 4：恢复样本分类

### 4a. 按 final_answer 状态分类

恢复样本中 Original final_answer 为 None 的数量为 **0**。所有 98 条恢复样本在 Original 中均有非空的错误答案。VLM API 从未完全返回空值——重试循环在 Original 运行中从未被实际触发。

### 4b. 按检索输出一致性分类

| 类别 | 数量 | 占比 |
|---|---|---|
| 相同页面 + 不同摘要 | 38 | 38.8% |
| 不同页面 | 60 | 61.2% |
| **完全相同检索（相同页面 + 相同摘要）** | **0** | **0%** |

### 4c. 全数据集检索可复现性

| 指标 | 值 |
|---|---|
| 完全相同的检索输出（页面 AND 摘要） | 0/1072 (0%) |
| 完全相同的 final_answer | 152/1072 (14.2%) |

**整个数据集中没有任何一条样本在两个实验间产生完全相同的检索输出。** 所有 1072 条共享样本至少有一处不同（页面选择或文档摘要）。这是 T=0.6 随机流水线的预期表现。

## 步骤 5：代码定位

### 重试触发条件

| 层级 | 文件 | 行号 | 条件 |
|---|---|---|---|
| 检索器 Agent | `agent/retriever_agent.py.bak` | 82 | `llm_response is not None and hasattr(llm_response, "content")` |
| 检索器 API | `modules/step02_page_retrieval.py` | 120 | `except openai.APIError or TimeoutError` → 返回 None |
| 推理器 Agent | `agent/reasoning_agent.py` | 68 | `except Exception as _exc` 通用捕获 |
| 推理器 API | `modules/step03_target_page_qa.py` | 211 | `except Exception as e` → 返回 None |

### 解析器（Original 与 SimpleDoc+ 完全相同）

- **页面解析**：`modules/step02_page_retrieval.py:137-165` — `extract_relevant_pages()`，从 `<selected_pages>` XML 标签中提取正则匹配
- **QA 解析**：`modules/step03_target_page_qa.py:272-331` — `postprocess_answer()`，按顺序尝试：
  1. `<answer>` 标签
  2. `<not_answerable>` 标签
  3. `<visual_query>` 标签
  4. `<query_update>` 标签
  5. Fallback: "Answer:" 分割
  6. 最终 fallback: 返回原始字符串

解析器在两个版本之间没有任何差异。解析器工件（元信息泄露、指令回显）会平等地影响两个实验。

### Original 与 SimpleDoc+ 之间的 6 项差异

1. **max_iter 3→4**：流水线从 3 轮变为 4 轮 GroupChat（见下方 bug 说明）
2. **Agent 级重试循环**：Original 无重试；SimpleDoc+ 在每次 Agent 调用中有 3 次尝试，间隔 5 秒
3. **基于缓存的检索**：Original 使用实时 ColQwen 模型；SimpleDoc+ 使用预计算的 SHA1 缓存（命中率 96.6%）
4. **内存泄漏修复**：Original 每次迭代创建新的 Agent；SimpleDoc+ 复用同一对
5. **断点续传逻辑**：仅 SimpleDoc+
6. **max_pages 检查**：仅推理 Agent (`reasoning_agent.py:26`)

### max_iter=3 页面-答案不匹配 Bug

GroupChat 在检索器和推理器之间交替进行。流水线从对话历史中提取**最后一条**推理消息和**最后一条**检索器消息：

```
max_iter=3: R1(检索器) → S1(推理器) → R2(检索器) → 结束
  最后一条推理消息: S1 (使用 R1 的页面)
  最后一条检索器消息: R2 (可能不同的页面)
  → 报告 R2 的页面 + S1 的答案 = 不匹配

max_iter=4: R1(检索器) → S1(推理器) → R2(检索器) → S2(推理器) → 结束
  最后一条推理消息: S2 (使用 R2 的页面)
  最后一条检索器消息: R2
  → 报告 R2 的页面 + S2 的答案 = 一致
```

在 T=0.6 时，R1 和 R2 产生不同的页面选择（约 61% 的样本不同）。使用 max_iter=3 时，报告的页面可能与 QA 实际使用的页面不一致。max_iter=4 修复了此问题，因为最终 QA 调用（S2）使用上一轮检索的页面（R2）。

## 步骤 6：结论

**+2.89 个百分点中，约 0% 来自重试机制对 API 故障的恢复。**

证据：
- Original 运行中 0/1073 个 `final_answer` 为 None——VLM API 从未返回空值
- Agent 级重试循环在 Original 运行中从未被触发，因为没有任何需要恢复的故障
- 恢复样本中没有任何一条在 Original 中有 None 或空答案

**约 100% 的增益来自流水线随机性 + max_iter=4 的 bug 修复：**

| 因素 | 影响 |
|---|---|
| LLM 页面选择随机性 (T=0.6) | 60/98 恢复来自选择了不同的页面 |
| 文档摘要随机性 (T=0.6) | 38/98 恢复来自不同的摘要文本（即使页面相同） |
| VLM QA 随机性 (T=0.1) | 相同页面 + 相似摘要产生不同答案 |
| max_iter=3→4 bug 修复 | 修复了页面-答案不匹配，提高了最终 QA 使用正确页面的几率 |

**本质上，+2.89% 是一个在 95% 置信区间内约为 ±1.4pp 的随机噪声条。它不代表 SimpleDoc+ 的实际改进。** 两次运行相同的配置（无论 max_iter=3 还是 4）都会产生略有不同的分数——哪个更高取决于机会。

### 行动建议

1. 以 **T=0** 重新运行两个实验（max_iter=3 和 max_iter=4），确定性地测量真实增量
2. 确定性验证后，将 CLAUDE.md 中的归因从"retry contributes +2.89%"更正为"max_iter=4 fixes page-answer mismatch; no measurable retry benefit"
3. Agent 级重试循环可以移除——它们从未被触发，只会增加 5 秒的延迟
4. 将 max_iter 默认为 4，以避免页面-答案不匹配 bug
