---
title: Due Diligence Agent
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.14.0
app_file: app.py
pinned: false
license: mit
---

# Due Diligence Agent

**Project page:** https://coderplayer66.github.io/due-diligence-agent/
**Hugging Face Space:** https://huggingface.co/spaces/KentXU8/Due_diligence_agent

A multi-agent company due-diligence web app (DeepAgents + LangChain + DeepSeek + Gradio). Enter a company name, and an orchestrator:

1. Dispatches **5 Phase-1 research subagents in parallel** — corporate profile, financial health, litigation / regulatory, news / reputation, competitive landscape.
2. Parses the **3 direct competitors** and fans out **Phase-2 competitor-analysis** subagents.
3. Synthesizes a cited, confidence-rated **Chinese report**, translates it to **English**, and renders **ZH/EN PDFs** with WeasyPrint.

## Repository layout

| Path | Description |
| --- | --- |
| `app.py` | Gradio / Hugging Face Spaces app (background jobs, polling, history, PDF export) |
| `examples/` | Example reports for Figma, Inc. (May 2026) |
| `docs/` + `build_site.py` | Static GitHub Pages site |
| `requirements.txt`, `packages.txt` | Python and system (Pango / Noto CJK) dependencies |

> Example reports are AI-generated research output shown for demonstration only — not investment advice.

## 功能

- 输入目标公司名
- 并行研究 5 个 Phase-1 主题：corporate profile / financial health / litigation & regulatory / news & reputation / competitive landscape
- 自动解析 3 个直接竞争对手并做 Phase-2 fan-out
- 使用 `deepseek-v4-flash` 合成中文尽调报告，并生成英文版报告；WeasyPrint 输出中英文 PDF
- 保存历史记录（`reports/history.json`，最近 100 次），可回看和下载过去生成的 PDF / Markdown 底稿
- 长任务在后台线程运行，页面约每 5 秒轮询 `run.log` / `status.json` 并显示预计进度条
- 模型调用与 research 调用均设超时（默认 240s）；某分支超时后继续后续阶段，并在报告中说明置信度限制
- DeepAgents 虚拟工作区路径（如 `/final-report.md`）映射到 `reports/<run-id>/`，避免写入系统根目录

## Secrets / 环境变量

必需：`DEEPSEEK_API_KEY`，以及 `TAVILY_API_KEY`（或作为 fallback 的 `PARALLEL_API_KEY`）。

可选：`SEARCH_PROVIDER`（`auto` / `tavily` / `parallel`）、`DEEPSEEK_MODEL`（默认 `deepseek-v4-flash`）、`DEEPSEEK_BASE_URL`、`PARALLEL_PROCESSOR`、`LLM_TIMEOUT_SECONDS`、`LLM_MAX_RETRIES`、`SEARCH_TASK_TIMEOUT_SECONDS`、`TAVILY_MAX_RESULTS`、`TAVILY_SEARCH_DEPTH`、`DEFAULT_RECURSION_LIMIT`、`ESTIMATED_RUN_SECONDS`。

本仓库不包含任何 API key；所有密钥仅通过环境变量或 Hugging Face Space Secrets 读取。

## 本地运行

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY="..."
export TAVILY_API_KEY="..."
python app.py
```

然后打开 Gradio 输出的本地地址。

## 重新生成展示页

```bash
python3 build_site.py   # writes docs/index.html
```
