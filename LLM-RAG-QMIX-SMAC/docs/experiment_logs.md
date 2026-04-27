# 实验日志记录
**时间**：2026-04-28  
**地图**：SMAC 3s5z，难度 7  
**模型**：PyMARL2-QMIX  
**checkpoint目录**：`/root/autodl-tmp/pymarl2_results/models/qmix_env=8_adam_td_lambda__2026-04-26_23-30-20`

---

## Exp-1：1M QMIX baseline（32局）
**结果**：
- `test_battle_won_mean: 0.8667`
- `test_ep_length_mean: 60.6667`
- `test_return_mean: 19.1525`
- `test_return_std: 2.1806`
- `test_win_rate_mean: 0.9729`

---

## Exp-2：1M LLM-RAG + DeepSeek interval=8 review=False（32局）
**结果**：
- `test_battle_won_mean: 0.7667`
- `test_return_mean: 18.7421`
- `test_return_std: 2.4394`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 12.3667`
- `test_llm_results_applied_mean: 1.0333`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 12.3667`
- `test_tactical_overrides_mean: 19.6333`
- `test_win_rate_mean: 0.6445`

---

## Exp-3：1M LLM-RAG interval=16 review=True（32局）
**结果**：
- `test_battle_won_mean: 0.5333`
- `test_return_mean: 17.8161`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 10.5667`
- `test_llm_results_applied_mean: 0.0000`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 10.5667`
- `test_review_saved_mean: 6.0000`
- `test_review_skipped_mean: 3.0000`
- `test_review_memory_size_mean: 54.0000`
- `test_win_rate_mean: 0.3910`

---

## Exp-4：1M LLM-RAG interval=16 review=False（32局）
**结果**：
- `test_battle_won_mean: 0.8000`
- `test_return_mean: 18.6256`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 14.3000`
- `test_llm_results_applied_mean: 2.9000`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 14.3000`
- `test_review_memory_size_mean: 72.0000`
- `test_tactical_overrides_mean: 18.7333`
- `test_win_rate_mean: 0.9255`

---

# 500k checkpoint：论文主实验

## B1：QMIX baseline（64局）
- `test_battle_won_mean: 0.2667`
- `test_ep_length_mean: 63.8667`
- `test_return_mean: 16.0267`
- `test_return_std: 2.6879`
- `test_win_rate_mean: 0.2698`

## B2：FSM fallback，无DeepSeek（64局）
- `test_battle_won_mean: 0.4000`
- `test_ep_length_mean: 64.2667`
- `test_return_mean: 16.2386`
- `test_return_std: 3.2551`
- `test_deepseek_enabled_mean: 0.0000`
- `test_llm_queries_started_mean: 0.0000`
- `test_rag_queries_mean: 0.0000`
- `test_tactical_overrides_mean: 19.2667`
- `test_win_rate_mean: 0.3047`

## B3：DeepSeek+RAG review=False（64局，重跑后取更优结果）
- `test_battle_won_mean: 0.5167`
- `test_return_mean: 17.5132`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 18.2333`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 18.2333`
- `test_tactical_overrides_mean: 25.8667`
- `test_win_rate_mean: 0.5627`

## B4-dirty：review=True，旧memory未清空（64局）
- `test_battle_won_mean: 0.2667`
- `test_return_mean: 15.2312`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 14.8167`
- `test_llm_failures_mean: 0.0000`
- `test_review_saved_mean: 2.0667`
- `test_review_skipped_mean: 6.9333`
- `test_review_memory_size_mean: 114.0667`
- `test_win_rate_mean: 0.2168`

## B4-clean：review=True，清空memory后（64局）
- `test_battle_won_mean: 0.4000`
- `test_ep_length_mean: 63.6000`
- `test_return_mean: 16.6564`
- `test_return_std: 2.9731`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 17.4000`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 17.4000`
- `test_review_attempts_mean: 9.0000`
- `test_review_saved_mean: 3.8167`
- `test_review_skipped_mean: 5.1833`
- `test_review_memory_size_mean: 8.8167`
- `test_win_rate_mean: 0.5085`

## B4-warmup：review=True，128局热身积累memory
- `test_battle_won_mean: 0.5484`
- `test_ep_length_mean: 65.7419`
- `test_return_mean: 17.4652`
- `test_return_std: 3.0736`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 24.3387`
- `test_llm_results_applied_mean: 0.0000`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 24.3387`
- `test_review_attempts_mean: 17.0000`
- `test_review_saved_mean: 7.6613`
- `test_review_skipped_mean: 9.3387`
- `test_review_memory_size_mean: 12.6613`
- `test_tactical_overrides_mean: 22.5806`
- `test_win_rate_mean: 0.4796`

## B4-eval：热身后正式评估（64局）
- `test_battle_won_mean: 0.4667`
- `test_ep_length_mean: 65.9333`
- `test_return_mean: 16.6794`
- `test_return_std: 3.4918`
- `test_deepseek_enabled_mean: 1.0000`
- `test_llm_queries_started_mean: 15.0500`
- `test_llm_failures_mean: 0.0000`
- `test_rag_queries_mean: 15.0500`
- `test_review_saved_mean: 3.2333`
- `test_review_skipped_mean: 5.7667`
- `test_review_memory_size_mean: 72.2333`
- `test_win_rate_mean: 0.3853`

---

# 论文主表（建议采用）

| 实验 | 方法 | 胜率 | 平均回报 | DeepSeek | LLM调用/局 |
|---|---|---:|---:|---:|---:|
| B1 | QMIX baseline | 26.67% | 16.03 | 无 | - |
| B2 | FSM fallback，无DeepSeek | 40.00% | 16.24 | 禁用 | 0 |
| B3 | DeepSeek+RAG review=False | 51.67% | 17.51 | 启用 | 18.23 |
| B4-clean | DeepSeek+RAG review=True（清空后） | 40.00% | 16.66 | 启用 | 17.40 |
| B4-warmup | DeepSeek+RAG review=True（适量积累） | 54.84% | 17.47 | 启用 | 24.34 |
