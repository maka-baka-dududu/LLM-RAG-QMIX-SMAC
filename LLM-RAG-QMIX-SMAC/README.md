# LLM-RAG-QMIX-SMAC

A clean research repository for a **test-time LLM-RAG tactical guidance framework** built on top of PyMARL2-QMIX for SMAC `3s5z` multi-agent reinforcement learning tasks.

本项目实现了一种面向 SMAC 多智能体任务的测试阶段高层战术辅助方法：在不重新训练 QMIX 网络参数的情况下，将 FSM 战术状态机、RAG 检索、DeepSeek 大语言模型和 selective review memory 作为可插拔模块接入已训练好的 QMIX checkpoint，在测试/推理阶段对动作执行进行高层引导。

## Main Idea

The framework follows a plug-in design:

```text
Trained QMIX checkpoint
        ↓
Battle state extraction
        ↓
FSM tactical fallback
        ↓
RAG retrieval from built-in tactics and review memory
        ↓
DeepSeek tactical decision
        ↓
Conservative action guidance / fallback to QMIX-FSM
```

The method is **not an end-to-end retraining method**. It is an inference-time / test-time tactical augmentation framework for already trained MARL policies.

## Key Components

| Component | Description |
|---|---|
| `BattleStateExtractor` | Extracts compact tactical state from SMAC observations. |
| `TacticalGuidance` | Applies conservative high-level tactical commands to QMIX actions. |
| `FSM fallback` | Provides rule-based fallback commands such as `FOCUS_FIRE`, `RETREAT`, and `AGGRESSIVE`. |
| `ReviewMemory` | Stores filtered episode-level tactical summaries for later RAG retrieval. |
| `LLMRAGAdvisor` | Combines FSM recommendation, retrieved contexts, and DeepSeek output. |
| `DeepSeekClient` | Lightweight HTTP client for DeepSeek chat completion API. |

## Repository Structure

```text
.
├── src/
│   ├── tactical/
│   │   ├── battle_state.py
│   │   ├── deepseek_client.py
│   │   ├── guidance.py
│   │   ├── llm_rag_advisor.py
│   │   ├── review_memory.py
│   │   └── tactical_command.py
│   └── runners/
│       └── parallel_runner.py
├── config/
│   ├── qmix.yaml
│   └── sc2.yaml
└── docs/
    ├── experiment_logs.md
    └── llm_rag_pymarl2_bishe_route.md
```

This repository only contains the cleaned core implementation and experiment records. It does **not** include StarCraft II binaries, SMAC maps, Python environments, checkpoints, model weights, terminal logs, or API keys.

## Core Experiment Results

Experiments were conducted on SMAC `3s5z` using the PyMARL2-QMIX `500k` checkpoint as a weak baseline.

| Experiment | Method | Win Rate (`test_battle_won_mean`) | Return | DeepSeek | LLM Calls / Episode |
|---|---|---:|---:|---:|---:|
| B1 | QMIX baseline | 26.67% | 16.03 | No | - |
| B2 | FSM fallback, no DeepSeek | 40.00% | 16.24 | Disabled | 0 |
| B3 | DeepSeek + RAG, review=False | 51.67% | 17.51 | Enabled | 18.23 |
| B4-clean | DeepSeek + RAG + Review, clean memory | 40.00% | 16.66 | Enabled | 17.40 |
| B4-warmup | DeepSeek + RAG + Review, moderate memory | **54.84%** | 17.47 | Enabled | 24.34 |

## Interpretation

1. **FSM fallback improves weak QMIX policies.**  
   The win rate improves from `26.67%` to `40.00%`, showing that simple tactical rules can correct some low-level mistakes of an under-trained QMIX policy.

2. **DeepSeek + RAG provides additional tactical value.**  
   With DeepSeek and RAG enabled, the win rate further improves to `51.67%`, and the average return increases to `17.51`.

3. **Review memory is useful only with quality and capacity control.**  
   Clean or moderately sized memory can help, while excessive historical memory may introduce noise into RAG contexts. This motivates strict filtering, deduplication, phase/tag matching, and memory capacity control.

## Important Notes

- This project assumes a working PyMARL2 + SMAC + StarCraft II environment.
- DeepSeek API keys must be provided through environment variables and should never be committed.
- The code is intended to be integrated into a PyMARL2 source tree rather than run as a standalone package.

Example environment variable:

```bash
export DEEPSEEK_API_KEY="your_real_key_here"
```

## Reproducibility

The key experimental commands and results are recorded in:

```text
docs/experiment_logs.md
```

The full development route and implementation notes are recorded in:

```text
docs/llm_rag_pymarl2_bishe_route.md
```

## License

This repository is for academic research and graduation thesis documentation. If reusing PyMARL2 or SMAC components, please follow their original licenses.
