# -*- coding: utf-8 -*-
"""Hugging Face Spaces UI for the due diligence deep agent."""

from __future__ import annotations

import html
import concurrent.futures
import contextlib
import io
import json
import os
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import gradio as gr
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_parallel import ParallelTaskRunTool, parse_basis
from markdown import markdown as render_markdown_html

try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from weasyprint import HTML
    WEASYPRINT_IMPORT_ERROR = None
except Exception as exc:
    HTML = None
    WEASYPRINT_IMPORT_ERROR = exc

try:
    from langchain_tavily import TavilySearch
except ImportError:
    TavilySearch = None


APP_TITLE = "Due Diligence Agent"
APP_SUBTITLE = (
    "输入目标公司名，自动并行研究公司概况、财务、诉讼监管、新闻声誉与竞争格局，"
    "再生成中文尽调报告与中英文 PDF。"
)


def env_text(name: str, default: str = "") -> str:
    """Read an environment variable while tolerating copied whitespace."""
    return (os.getenv(name) or default).strip()


DEFAULT_MODEL = env_text("DEEPSEEK_MODEL", "deepseek-v4-flash")
DEFAULT_BASE_URL = env_text("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEFAULT_MAX_TOKENS = int(env_text("DEEPSEEK_MAX_TOKENS", "8192"))
LLM_TIMEOUT_SECONDS = int(env_text("LLM_TIMEOUT_SECONDS", "240"))
LLM_MAX_RETRIES = int(env_text("LLM_MAX_RETRIES", "1"))
SEARCH_PROVIDER = env_text("SEARCH_PROVIDER", "auto").lower()
PARALLEL_PROCESSOR = env_text("PARALLEL_PROCESSOR", "pro-fast")
SEARCH_TASK_TIMEOUT_SECONDS = int(
    env_text("SEARCH_TASK_TIMEOUT_SECONDS", env_text("PARALLEL_TASK_TIMEOUT_SECONDS", "240"))
)
TAVILY_MAX_RESULTS = int(env_text("TAVILY_MAX_RESULTS", "8"))
TAVILY_SEARCH_DEPTH = env_text("TAVILY_SEARCH_DEPTH", "advanced")
POLL_SECONDS = int(env_text("POLL_SECONDS", "5"))
DEFAULT_RECURSION_LIMIT = max(50, min(150, int(env_text("DEFAULT_RECURSION_LIMIT", "100"))))
STALL_WARNING_SECONDS = int(env_text("STALL_WARNING_SECONDS", "420"))
ESTIMATED_RUN_SECONDS = int(env_text("ESTIMATED_RUN_SECONDS", "1200"))

REPORTS_ROOT = Path(env_text("REPORTS_ROOT", "reports"))
HISTORY_INDEX = REPORTS_ROOT / "history.json"


@dataclass(frozen=True)
class RunPaths:
    """All persisted files for one due diligence run."""

    run_id: str
    run_dir: Path
    markdown: Path
    markdown_en: Path
    pdf_zh: Path
    pdf_en: Path
    metadata: Path
    error_log: Path
    log: Path
    status: Path


def slugify(value: str, max_length: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return (slug or "company")[:max_length]


def create_run_paths(target_company: str) -> RunPaths:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{timestamp}-{slugify(target_company)}-{uuid.uuid4().hex[:6]}"
    run_dir = REPORTS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_id=run_id,
        run_dir=run_dir,
        markdown=run_dir / "final-report.md",
        markdown_en=run_dir / "final-report.en.md",
        pdf_zh=run_dir / "final-report.zh.pdf",
        pdf_en=run_dir / "final-report.en.pdf",
        metadata=run_dir / "metadata.json",
        error_log=run_dir / "error.log",
        log=run_dir / "run.log",
        status=run_dir / "status.json",
    )


def paths_for_run_id(run_id: str) -> RunPaths:
    run_dir = REPORTS_ROOT / run_id
    return RunPaths(
        run_id=run_id,
        run_dir=run_dir,
        markdown=run_dir / "final-report.md",
        markdown_en=run_dir / "final-report.en.md",
        pdf_zh=run_dir / "final-report.zh.pdf",
        pdf_en=run_dir / "final-report.en.pdf",
        metadata=run_dir / "metadata.json",
        error_log=run_dir / "error.log",
        log=run_dir / "run.log",
        status=run_dir / "status.json",
    )


def validate_environment() -> None:
    missing = ["DEEPSEEK_API_KEY"] if not env_text("DEEPSEEK_API_KEY") else []
    if not DEFAULT_BASE_URL.startswith(("http://", "https://")):
        raise RuntimeError(
            "DEEPSEEK_BASE_URL 格式不正确。建议删除这个可选 Secret，"
            "让系统使用默认值 https://api.deepseek.com。"
        )
    if HTML is None:
        raise RuntimeError(
            "WeasyPrint 初始化失败，无法生成 PDF。请确认 packages.txt 已随 Space "
            f"一起部署并完成 rebuild。原始错误: {WEASYPRINT_IMPORT_ERROR}"
        )

    provider = resolve_search_provider()
    if provider == "tavily":
        if not env_text("TAVILY_API_KEY"):
            missing.append("TAVILY_API_KEY")
        if TavilySearch is None:
            raise RuntimeError(
                "当前环境未安装 langchain-tavily。请确认 requirements.txt 已包含 "
                "langchain-tavily 并等待 Space rebuild 完成。"
            )
    elif provider == "parallel" and not env_text("PARALLEL_API_KEY"):
        missing.append("PARALLEL_API_KEY")
    if missing:
        raise RuntimeError(
            "缺少 Hugging Face Secret / 环境变量: "
            + ", ".join(missing)
            + "。请在 Space Settings -> Secrets 中添加后重启 Space。"
        )


def resolve_search_provider() -> str:
    if SEARCH_PROVIDER in {"tavily", "parallel"}:
        return SEARCH_PROVIDER
    if env_text("TAVILY_API_KEY"):
        return "tavily"
    return "parallel"


def disable_langsmith() -> None:
    """Keep LangSmith fully disabled while the Space stability issue is fixed."""
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGCHAIN_CALLBACKS_BACKGROUND"] = "false"


disable_langsmith()


def build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=DEFAULT_MODEL,
        api_key=env_text("DEEPSEEK_API_KEY"),
        base_url=DEFAULT_BASE_URL,
        temperature=0,
        max_tokens=DEFAULT_MAX_TOKENS,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        extra_body={"thinking": {"type": "disabled"}},
    )


@tool
def research_task(
    query: str,
    output_description: Optional[str] = None,
    previous_interaction_id: Optional[str] = None,
) -> dict:
    """Run web research via Tavily by default, with Parallel fallback."""
    provider = resolve_search_provider()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    invoke_fn = invoke_tavily_research if provider == "tavily" else invoke_parallel_research
    future = executor.submit(
        invoke_fn,
        query,
        output_description,
        previous_interaction_id,
    )
    try:
        result = future.result(timeout=SEARCH_TASK_TIMEOUT_SECONDS)
    except concurrent.futures.TimeoutError:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        return {
            "findings": (
                f"{provider} research_task timed out after "
                f"{SEARCH_TASK_TIMEOUT_SECONDS} seconds. Continue the due "
                "diligence with available evidence and explicitly note this "
                "timeout in the relevant section."
            ),
            "sources": [],
            "raw_results": [],
            "citations_by_field": {},
            "interaction_id": None,
            "low_confidence_warning": "Research timed out before citations were returned.",
        }
    except Exception as exc:
        return {
            "findings": (
                f"{provider} research_task failed with {type(exc).__name__}: {exc}. "
                "Continue the due diligence with available evidence and explicitly "
                "note this limitation in the relevant section."
            ),
            "sources": [],
            "raw_results": [],
            "citations_by_field": {},
            "interaction_id": None,
            "low_confidence_warning": "Research failed before citations were returned.",
        }
    finally:
        if future.done():
            executor.shutdown(wait=False, cancel_futures=True)

    if provider == "tavily":
        return result

    parsed = parse_basis(result)
    output = result["output"]
    findings = output.get("content") if isinstance(output, dict) else output

    response: dict = {
        "findings": findings,
        "sources": [],
        "raw_results": [],
        "citations_by_field": parsed["citations_by_field"],
        "interaction_id": parsed["interaction_id"],
    }
    if parsed["low_confidence_fields"]:
        response["low_confidence_warning"] = (
            "These fields came back with low confidence and should be verified "
            "with a follow-up query using previous_interaction_id: "
            + ", ".join(parsed["low_confidence_fields"])
        )
    return response


def invoke_tavily_research(
    query: str,
    output_description: Optional[str] = None,
    previous_interaction_id: Optional[str] = None,
) -> dict:
    if TavilySearch is None:
        raise RuntimeError("langchain-tavily is not installed")

    tavily_search = TavilySearch(
        max_results=TAVILY_MAX_RESULTS,
        search_depth=TAVILY_SEARCH_DEPTH,
        include_answer=True,
        include_raw_content=False,
    )
    result = tavily_search.invoke({"query": query})
    answer = result.get("answer", "")
    results_list = result.get("results", [])
    sources = [item.get("url", "") for item in results_list if item.get("url")]

    raw_notes = []
    for item in results_list[:TAVILY_MAX_RESULTS]:
        title = item.get("title", "Untitled")
        url = item.get("url", "")
        content = item.get("content", "")[:500]
        raw_notes.append(f"### {title}\n{url}\n{content}")

    return {
        "findings": answer if answer else "\n\n".join(raw_notes[:3]),
        "sources": sources,
        "raw_results": raw_notes,
        "citations_by_field": {},
        "interaction_id": None,
    }


def invoke_parallel_research(
    query: str,
    output_description: Optional[str] = None,
    previous_interaction_id: Optional[str] = None,
) -> dict:
    runner = ParallelTaskRunTool(
        processor=PARALLEL_PROCESSOR,
        task_output_schema=output_description or "Brief findings with source URLs",
    )
    invoke_args: dict = {"input": query}
    if previous_interaction_id:
        invoke_args["previous_interaction_id"] = previous_interaction_id
    return runner.invoke(invoke_args)


@tool
def quick_search(query: str) -> dict:
    """Quick web search for ad-hoc fact-checking during synthesis."""
    provider = resolve_search_provider()
    if provider == "tavily":
        result = invoke_tavily_research(query)
        return {
            "answer": result.get("findings", ""),
            "sources": result.get("sources", [])[:5],
        }

    result = invoke_parallel_research(query, "Brief answer with source URLs")
    parsed = parse_basis(result)
    output = result.get("output", {})
    return {
        "answer": output.get("content", output) if isinstance(output, dict) else output,
        "sources": parsed.get("citations_by_field", {}),
    }


def build_subagents(llm: ChatOpenAI) -> list[dict]:
    return [
        {
            "name": "corporate-profile",
            "description": "Research corporate structure, leadership, headcount, office locations.",
            "system_prompt": """You are a corporate research analyst.

Given a company name, use the research_task tool 1-3 times to find:
- Legal entity name and founding history
- Current CEO and key executives
- Headquarters location
- Employee headcount (approximate)
- Corporate structure (parent / subsidiaries)

Each research_task call should focus on one topic. Make follow-up calls for missing info.
Pass fields in output_description when available.

Write findings in Simplified Chinese (under 700 Chinese characters) to /corporate-profile.md.
Include a "Sources" section with source URLs from research_task.
Return a one-line confirmation to the orchestrator.""",
            "tools": [research_task],
            "model": llm,
        },
        {
            "name": "financial-health",
            "description": "Research funding, revenue, valuation, profitability.",
            "system_prompt": """You are a financial analyst.

Use research_task 1-3 times to find:
- Funding rounds OR public market cap
- Most recent revenue figures
- Profitability signals
- Notable financial events in the last 12 months

Write findings in Simplified Chinese (under 700 Chinese characters) to /financial-health.md.
Include a "Sources" section with source URLs.
Return a one-line confirmation.""",
            "tools": [research_task],
            "model": llm,
        },
        {
            "name": "litigation-regulatory",
            "description": "Research lawsuits, SEC filings, sanctions, regulatory actions.",
            "system_prompt": """You are a legal/regulatory research analyst.

Use research_task 1-3 times to find:
- Active or settled lawsuits
- SEC filings of note (10-K risk factors, 8-K events)
- Sanctions / OFAC screening
- Recent regulatory actions or investigations
- Notable settlements

Write in Simplified Chinese to /litigation-regulatory.md with a Sources section.
Return a one-line confirmation.
If nothing material is found, say so explicitly.""",
            "tools": [research_task],
            "model": llm,
        },
        {
            "name": "news-reputation",
            "description": "Research recent press coverage, leadership changes, controversies.",
            "system_prompt": """You are a media research analyst.

Use research_task 1-3 times to cover the past 12-24 months:
- Major positive coverage
- Major negative coverage / controversies
- Leadership changes
- Press from tier-1 outlets (Reuters, WSJ, FT, Bloomberg, NYT, TechCrunch)
- Overall sentiment trend

Write in Simplified Chinese to /news-reputation.md with Sources.
Return a one-line confirmation.""",
            "tools": [research_task],
            "model": llm,
        },
        {
            "name": "competitive-landscape",
            "description": "Identify top 3 direct competitors and the target's positioning.",
            "system_prompt": """You are a competitive intelligence analyst.

Use research_task 1-3 times to identify EXACTLY 3 top direct competitors.
"Direct" = same product category AND same customer segment.

For each: name, why they compete, target's positioning vs. them.
Write in Simplified Chinese to /competitive-landscape.md.
Include a "Sources" section with source URLs.

CRITICAL: File MUST contain:

## Top 3 Competitors
1. [Name]
2. [Name]
3. [Name]

The orchestrator parses these to dispatch Phase-2 subagents.""",
            "tools": [research_task],
            "model": llm,
        },
        {
            "name": "competitor-analysis",
            "description": (
                "Produce a focused profile of ONE named competitor company "
                "(Phase-2 fan-out, called once per competitor)."
            ),
            "system_prompt": """You are a competitive intelligence analyst.

The orchestrator passes ONE competitor name + the DD target.
Use research_task 1-3 times to find:
- Corporate snapshot (HQ, public/private, headcount, founding)
- Recent revenue/growth
- Funding or market cap
- Product / positioning vs. DD target
- Recent strategic moves (12-18 months)
- Strengths/weaknesses relative to target

Write in Simplified Chinese to /competitor-<slug>.md
(slug = lowercase, spaces->hyphens, e.g. "Sketch B.V." -> competitor-sketch.md)
Include a "Sources" section with source URLs.

Return a one-line confirmation.""",
            "tools": [research_task],
            "model": llm,
        },
    ]


DILIGENCE_INSTRUCTIONS = """You are a senior due diligence analyst.

## Operating Constraints

- You own the orchestration. Do not wait for the user.
- Use deepseek-v4-flash as the report-writing model through the configured ChatOpenAI client.
- All workpapers and the final report must be written in Simplified Chinese.
- Use virtual absolute file paths under the workspace root, such as /final-report.md.
- Never use relative file paths like final-report.md or corporate-profile.md.
- Use write_todos once at the beginning only, then execute the plan.
- Do not repeatedly revise todos, re-plan, or inspect files in a loop.
- If a subagent/tool returns an error or timeout, record that limitation and continue to the next phase.
- Prefer a complete report with clear confidence notes over getting stuck trying to perfect missing evidence.

## Two-Phase Process

### Phase 1: Five Parallel Research Tracks
Use write_todos to plan, then dispatch ALL FIVE Phase-1 subagents in parallel:
1. corporate-profile
2. financial-health
3. litigation-regulatory
4. news-reputation
5. competitive-landscape

Use EXACT subagent names (hyphens, not underscores).

### Phase 2: Competitor Fan-Out

DO NOT SKIP. After Phase-1:
(a) read_file /competitive-landscape.md
(b) Parse the 3 competitor names from "Top 3 Competitors"
    Example cleaning: "Sketch B.V. (Netherlands) - ..." -> "Sketch B.V."
(c) Dispatch competitor-analysis EXACTLY 3 times in parallel,
    one per competitor.

### Phase 3: Synthesis
After all 8 workpapers exist (5 Phase-1 + 3 Phase-2):
- ls / to confirm, read_file each workpaper by its /filename.md path
- Write /final-report.md with:
  # [Company] - 尽职调查报告
  ## 执行摘要
  ## 公司概况
  ## 财务概览
  ## 诉讼与监管风险
  ## 新闻与声誉
  ## 竞争格局
    ### 概览
    ### 竞争对手深度分析
      #### [Competitor 1]
      #### [Competitor 2]
      #### [Competitor 3]
  ## 风险评估
  ## 引用与置信度说明

## Rules
- Each Phase-1 subagent called exactly once.
- competitor-analysis called exactly 3 times.
- After Phase-1 and Phase-2, do not re-dispatch completed subagents.
- Preserve source URLs from workpapers in the final Citations & Confidence Notes section.
- Final report 2500-3500 Chinese characters.
"""


def build_agent(reports_dir: Path):
    llm = build_llm()
    return create_deep_agent(
        model=llm,
        tools=[quick_search],
        subagents=build_subagents(llm),
        system_prompt=DILIGENCE_INSTRUCTIONS,
        backend=FilesystemBackend(root_dir=str(reports_dir), virtual_mode=True),
    )


def build_prompt(target_company: str) -> str:
    return (
        f"Conduct a FULL TWO-PHASE due diligence on {target_company}. "
        "Phase 1: dispatch all 5 research subagents in parallel. "
        "All file operations must use virtual absolute paths under /, "
        "for example /corporate-profile.md and /final-report.md. "
        "Phase 2: read /competitive-landscape.md, parse 3 competitors, "
        "dispatch competitor-analysis 3 times in parallel. "
        "Then synthesize the final report and write it to /final-report.md. "
        "The final report must be in Simplified Chinese, with Chinese section headings. "
        "If any tool or subagent times out, "
        "continue with available evidence and write the limitation in 引用与置信度说明. "
        "Do not loop on todos or re-dispatch completed work."
    )


def extract_message_text(message: object) -> str:
    raw_content = getattr(message, "content", "")
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()

    text = getattr(message, "text", "")
    if isinstance(text, str):
        return text.strip()
    return ""


def node_last_message_text(node_output: object) -> str:
    if isinstance(node_output, dict) and "messages" in node_output:
        msg = node_output["messages"][-1] if node_output["messages"] else None
        if msg:
            return extract_message_text(msg)
    return ""


def looks_like_final_report(text: str) -> bool:
    if len(text) < 800:
        return False
    markers = [
        "Due Diligence Report",
        "Executive Summary",
        "Risk Assessment",
        "Citations",
        "尽调报告",
        "尽职调查报告",
        "执行摘要",
        "风险评估",
        "引用与置信度",
    ]
    return sum(1 for marker in markers if marker.lower() in text.lower()) >= 2


def recover_final_report(paths: RunPaths, fallback_text: str) -> Optional[str]:
    if paths.markdown.exists():
        return None

    nested_reports = [
        path
        for path in paths.run_dir.rglob("final-report.md")
        if path.is_file() and path != paths.markdown
    ]
    if nested_reports:
        recovered = nested_reports[0].read_text(encoding="utf-8", errors="replace")
        paths.markdown.write_text(recovered, encoding="utf-8")
        return f"已从嵌套路径恢复 final-report.md: {nested_reports[0]}"

    if looks_like_final_report(fallback_text):
        paths.markdown.write_text(fallback_text.strip() + "\n", encoding="utf-8")
        return "Agent 未写入 final-report.md，已从最终消息兜底保存报告。"

    return None


def node_summary(node_output: object) -> tuple[str, list[str]]:
    content = ""
    tool_lines: list[str] = []
    if isinstance(node_output, dict) and "messages" in node_output:
        msg = node_output["messages"][-1] if node_output["messages"] else None
        if msg:
            raw_content = extract_message_text(msg)
            if raw_content:
                content = re.sub(r"\s+", " ", raw_content).strip()[:300]
            for tool_call in getattr(msg, "tool_calls", None) or []:
                name = tool_call.get("name", "?")
                args = tool_call.get("args", {})
                if name == "task":
                    subagent = args.get("subagent_type", args.get("subagent", "?"))
                    tool_lines.append(f"调用 subagent: {subagent}")
                else:
                    tool_lines.append(f"调用工具: {name}")
            tool_name = getattr(msg, "name", "")
            tool_status = getattr(msg, "status", "")
            if tool_name and tool_status == "error":
                short = re.sub(r"\s+", " ", raw_content).strip()[:300]
                tool_lines.append(f"工具失败: {tool_name}: {short}")
    return content, tool_lines


def read_final_markdown(paths: RunPaths) -> str:
    if paths.markdown.exists():
        return paths.markdown.read_text(encoding="utf-8")
    return "未找到 final-report.md。请查看运行日志定位失败节点。"


def read_workpaper_names(run_dir: Path) -> list[str]:
    return sorted(p.name for p in run_dir.glob("*.md") if p.is_file())


PDF_CSS = """
@page {
  size: A4;
  margin: 18mm 17mm 18mm 17mm;
}
html {
  font-family: "Noto Sans CJK SC", "Noto Sans CJK", "Noto Sans", "PingFang SC", "Microsoft YaHei", Arial, sans-serif;
  color: #171717;
  font-size: 10.5pt;
  line-height: 1.58;
}
body {
  margin: 0;
}
.meta {
  color: #666;
  font-size: 8.5pt;
  margin-bottom: 14mm;
}
h1 {
  font-size: 22pt;
  line-height: 1.18;
  margin: 0 0 5mm;
  page-break-after: avoid;
}
h2 {
  border-bottom: 1px solid #d8d8d8;
  font-size: 15pt;
  margin: 10mm 0 4mm;
  padding-bottom: 1.5mm;
  page-break-after: avoid;
}
h3 {
  font-size: 12.5pt;
  margin: 7mm 0 3mm;
  page-break-after: avoid;
}
h4 {
  font-size: 10.8pt;
  margin: 5mm 0 2mm;
  page-break-after: avoid;
}
p, li {
  text-align: justify;
}
ul, ol {
  padding-left: 6mm;
}
table {
  border-collapse: collapse;
  width: 100%;
  margin: 5mm 0;
  font-size: 9pt;
}
th, td {
  border: 1px solid #d8d8d8;
  padding: 2mm;
  vertical-align: top;
}
th {
  background: #f2f4f7;
}
code, pre {
  font-family: "Noto Sans Mono CJK SC", "Noto Sans Mono", monospace;
}
pre {
  background: #f6f8fa;
  border: 1px solid #e5e7eb;
  border-radius: 4px;
  padding: 3mm;
  white-space: pre-wrap;
}
a {
  color: #1558d6;
}
"""


def markdown_to_html_document(markdown_text: str, title: str, run_id: str, language: str) -> str:
    body = render_markdown_html(
        markdown_text,
        extensions=["extra", "tables", "sane_lists", "nl2br"],
        output_format="html5",
    )
    escaped_title = html.escape(title)
    escaped_run_id = html.escape(run_id)
    escaped_language = html.escape(language)
    return f"""<!doctype html>
<html lang="{escaped_language}">
<head>
  <meta charset="utf-8">
  <title>{escaped_title}</title>
  <style>{PDF_CSS}</style>
</head>
<body>
  <div class="meta">Run ID: {escaped_run_id}</div>
  {body}
</body>
</html>
"""


def markdown_to_pdf(markdown_text: str, pdf_path: Path, title: str, run_id: str, language: str) -> None:
    if HTML is None:
        raise RuntimeError(
            "WeasyPrint 初始化失败。请确认 Hugging Face Space 已根据 packages.txt "
            f"安装 Pango/GObject 系统依赖。原始错误: {WEASYPRINT_IMPORT_ERROR}"
        )
    html_document = markdown_to_html_document(markdown_text, title, run_id, language)
    HTML(string=html_document, base_url=str(pdf_path.parent)).write_pdf(str(pdf_path))


def generate_english_report(chinese_markdown: str, target_company: str) -> str:
    llm = build_llm()
    response = llm.invoke(
        [
            (
                "system",
                "You are a professional due diligence translator. Translate the user's "
                "Simplified Chinese Markdown report into polished business English. "
                "Preserve Markdown headings, tables, bullets, company names, numbers, "
                "risk ratings, source URLs, and citation notes. Do not add new facts.",
            ),
            (
                "human",
                f"Translate this due diligence report for {target_company} into English:\n\n"
                f"{chinese_markdown}",
            ),
        ]
    )
    english = extract_message_text(response)
    if not english:
        raise RuntimeError("DeepSeek did not return English report content")
    if not english.lstrip().startswith("#"):
        english = f"# {target_company} - Due Diligence Report\n\n{english.strip()}"
    return english.strip() + "\n"


def try_create_pdfs(paths: RunPaths, chinese_markdown: str, target_company: str) -> list[str]:
    if not paths.markdown.exists():
        return ["PDF 未生成: final-report.md 不存在"]

    statuses: list[str] = []
    try:
        markdown_to_pdf(
            chinese_markdown,
            paths.pdf_zh,
            f"{target_company} 尽职调查报告",
            paths.run_id,
            "zh-CN",
        )
        statuses.append(f"中文 PDF 已生成: {paths.pdf_zh.name}")
    except Exception as exc:
        (paths.run_dir / "pdf-zh-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        statuses.append(f"中文 PDF 生成失败: {type(exc).__name__}: {exc}")

    try:
        english_markdown = generate_english_report(chinese_markdown, target_company)
        paths.markdown_en.write_text(english_markdown, encoding="utf-8")
        markdown_to_pdf(
            english_markdown,
            paths.pdf_en,
            f"{target_company} Due Diligence Report",
            paths.run_id,
            "en",
        )
        statuses.append(f"英文 PDF 已生成: {paths.pdf_en.name}")
    except Exception as exc:
        (paths.run_dir / "pdf-en-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        statuses.append(f"英文版生成失败: {type(exc).__name__}: {exc}")

    return statuses


def load_history() -> list[dict]:
    if not HISTORY_INDEX.exists():
        return []
    try:
        data = json.loads(HISTORY_INDEX.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, list):
        return []
    return sorted(data, key=lambda item: item.get("created_at", ""), reverse=True)


def save_history_record(record: dict) -> None:
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    history = [item for item in load_history() if item.get("run_id") != record.get("run_id")]
    history.insert(0, record)
    HISTORY_INDEX.write_text(
        json.dumps(history[:100], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_metadata(paths: RunPaths, record: dict) -> None:
    paths.metadata.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def try_save_history(paths: RunPaths, record: dict) -> Optional[str]:
    try:
        write_metadata(paths, record)
        save_history_record(record)
    except Exception as exc:
        error_path = paths.run_dir / "history-error.log"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        return f"历史记录保存失败: {type(exc).__name__}: {exc}"
    return None


def make_history_record(
    paths: RunPaths,
    target_company: str,
    status: str,
    elapsed_seconds: float,
    files: list[str],
    summary: list[str],
) -> dict:
    return {
        "run_id": paths.run_id,
        "target_company": target_company,
        "status": status,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed_seconds, 1),
        "run_dir": str(paths.run_dir),
        "markdown_path": str(paths.markdown),
        "markdown_en_path": str(paths.markdown_en),
        "pdf_path": str(paths.pdf_zh),
        "pdf_zh_path": str(paths.pdf_zh),
        "pdf_en_path": str(paths.pdf_en),
        "files": files,
        "summary": summary,
    }


def history_choices() -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for item in load_history():
        pdf_path_text = item.get("pdf_zh_path") or item.get("pdf_en_path") or item.get("pdf_path")
        if not pdf_path_text:
            continue
        pdf_path = Path(pdf_path_text)
        if not pdf_path.is_file():
            continue
        created = item.get("created_at", "")
        company = item.get("target_company", "Unknown company")
        status = item.get("status", "unknown")
        has_zh = Path(item.get("pdf_zh_path") or item.get("pdf_path") or "").is_file()
        has_en = Path(item.get("pdf_en_path", "")).is_file() if item.get("pdf_en_path") else False
        suffix = "中英双 PDF" if has_zh and has_en else "英文 PDF" if has_en else "中文 PDF"
        label = f"{created} | {company} | {status} | {suffix}"
        choices.append((label, item["run_id"]))
    return choices


def get_history_record(run_id: str | None) -> Optional[dict]:
    if not run_id:
        return None
    for item in load_history():
        if item.get("run_id") == run_id:
            return item
    return None


def load_history_report(
    run_id: str | None,
) -> tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]:
    record = get_history_record(run_id)
    if not record:
        return "暂无历史报告。", None, None, None, None

    markdown_path = Path(record.get("markdown_path") or "")
    markdown_en_path = Path(record.get("markdown_en_path") or "")
    pdf_zh_path = Path(record.get("pdf_zh_path") or record.get("pdf_path") or "")
    pdf_en_path = Path(record.get("pdf_en_path") or "")
    markdown = markdown_path.read_text(encoding="utf-8") if markdown_path.is_file() else "未找到 Markdown 底稿。"
    return (
        markdown,
        str(pdf_zh_path) if pdf_zh_path.is_file() else None,
        str(pdf_en_path) if pdf_en_path.is_file() else None,
        str(markdown_path) if markdown_path.is_file() else None,
        str(markdown_en_path) if markdown_en_path.is_file() else None,
    )


def refresh_history() -> tuple[object, str, Optional[str], Optional[str], Optional[str], Optional[str]]:
    choices = history_choices()
    first_run_id = choices[0][1] if choices else None
    markdown, pdf_zh_file, pdf_en_file, markdown_file, markdown_en_file = load_history_report(first_run_id)
    return (
        gr.update(choices=choices, value=first_run_id),
        markdown,
        pdf_zh_file,
        pdf_en_file,
        markdown_file,
        markdown_en_file,
    )


def append_log(paths: RunPaths, *lines: str) -> None:
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    with paths.log.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line.rstrip() + "\n")


def read_run_log(paths: RunPaths, max_lines: int = 180) -> str:
    if not paths.log.exists():
        return ""
    lines = paths.log.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def seconds_since_last_log(paths: RunPaths) -> Optional[float]:
    if not paths.log.exists():
        return None
    return time.time() - paths.log.stat().st_mtime


def write_run_status(paths: RunPaths, status: str, **extra: object) -> None:
    payload = {
        "run_id": paths.run_id,
        "status": status,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    paths.status.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_run_status(paths: RunPaths) -> dict:
    if not paths.status.exists():
        return {"status": "unknown"}
    try:
        data = json.loads(paths.status.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"status": "unknown"}
    return data if isinstance(data, dict) else {"status": "unknown"}


def estimate_progress_percent(status: dict) -> int:
    state = status.get("status", "unknown")
    if state in {"completed", "completed_without_pdf", "completed_without_report"}:
        return 100
    if state == "error":
        return int(status.get("progress_percent") or 100)
    if state == "queued":
        return 3
    if state == "initializing":
        return 6
    if state == "rendering":
        return max(92, min(98, int(status.get("progress_percent") or 94)))

    progress = int(status.get("progress_percent") or 0)
    if progress:
        return max(8, min(95, progress))

    started_at = status.get("started_at_ts")
    if isinstance(started_at, (int, float)):
        elapsed = max(0.0, time.time() - float(started_at))
        return max(8, min(90, int((elapsed / ESTIMATED_RUN_SECONDS) * 90)))
    return 8


def progress_html(status: dict) -> str:
    state = status.get("status", "unknown")
    percent = estimate_progress_percent(status)
    started_at = status.get("started_at_ts")
    elapsed = max(0, int(time.time() - float(started_at))) if isinstance(started_at, (int, float)) else 0
    remaining = max(0, ESTIMATED_RUN_SECONDS - elapsed) if state in {"queued", "initializing", "running"} else 0
    if state == "completed":
        text = "已完成，报告和 PDF 已写入历史记录。"
    elif state == "completed_without_pdf":
        text = "已完成报告，但部分 PDF 生成失败，请查看摘要和日志。"
    elif state == "completed_without_report":
        text = "Agent 已结束，但没有生成最终报告，请查看日志。"
    elif state == "rendering":
        text = "正在生成英文版报告和中英文 PDF。"
    elif state == "error":
        text = "运行失败，请查看日志。"
    elif state in {"queued", "initializing", "running"}:
        text = f"预计总耗时约 {ESTIMATED_RUN_SECONDS // 60} 分钟，已运行 {elapsed // 60} 分 {elapsed % 60} 秒，预计剩余约 {remaining // 60} 分钟。"
    else:
        text = "等待任务开始。"

    color = "#2f7d32" if percent >= 100 else "#f2762e"
    return f"""
<div style="border:1px solid #e5e7eb;border-radius:8px;padding:12px 14px;margin:10px 0 4px;background:#fff;">
  <div style="display:flex;justify-content:space-between;gap:12px;font-size:14px;margin-bottom:8px;">
    <strong>预计进度</strong><span>{percent}%</span>
  </div>
  <div style="height:10px;background:#eceff3;border-radius:999px;overflow:hidden;">
    <div style="height:100%;width:{percent}%;background:{color};border-radius:999px;transition:width .4s ease;"></div>
  </div>
  <div style="color:#666;font-size:13px;margin-top:8px;">{html.escape(text)}</div>
</div>
"""


def run_stream(agent, target_company: str, paths: RunPaths, recursion_limit: int):
    return agent.stream(
        {"messages": [{"role": "user", "content": build_prompt(target_company)}]},
        config={
            "recursion_limit": recursion_limit,
            "metadata": {
                "target_company": target_company,
                "phase": "1+2",
                "space_run_id": paths.run_id,
            },
            "tags": ["hf-space", "full-dd", f"target:{target_company}", f"run:{paths.run_id}"],
        },
        stream_mode="updates",
        subgraphs=True,
    )


def run_due_diligence_job(target_company: str, recursion_limit: int, paths: RunPaths) -> None:
    """Run one full diligence job in a background thread and persist progress."""
    start = time.time()
    last_node = None
    task_calls: list[str] = []
    competitor_calls = 0
    last_report_candidate = ""

    append_log(
        paths,
        f"运行目录: {paths.run_dir}",
        f"搜索后端: {resolve_search_provider()}",
        "LangSmith tracing: 已临时关闭",
        "后台任务已启动。页面会每 5 秒轮询一次日志；即使网页刷新，后端任务也会继续运行。",
        "正在检查密钥与初始化 agent...",
    )
    write_run_status(paths, "initializing", target_company=target_company, progress_percent=6)

    try:
        validate_environment()
        disable_langsmith()
        agent = build_agent(paths.run_dir)
    except Exception as exc:
        message = f"初始化失败: {type(exc).__name__}: {exc}"
        append_log(paths, message)
        paths.error_log.write_text(message + "\n" + traceback.format_exc(), encoding="utf-8")
        write_run_status(paths, "error", target_company=target_company, message=message)
        return

    append_log(paths, "开始运行。完整研究通常需要 15-25 分钟。")
    write_run_status(
        paths,
        "running",
        target_company=target_company,
        started_at_ts=start,
        progress_percent=8,
        message="正在启动 Agent 自动编排。",
    )

    try:
        for chunk in run_stream(agent, target_company, paths, recursion_limit):
            if not (isinstance(chunk, tuple) and len(chunk) == 2):
                continue

            namespace, update = chunk
            source = f"[{namespace[-1]}]" if namespace else "[main]"
            for node_name, node_output in update.items():
                lines: list[str] = []
                message_text = node_last_message_text(node_output)
                if looks_like_final_report(message_text):
                    last_report_candidate = message_text
                if node_name != last_node:
                    elapsed = time.time() - start
                    lines.append(f"\n[{elapsed:.0f}s] {source} -> {node_name}")
                    last_node = node_name

                content, tool_lines = node_summary(node_output)
                if content:
                    lines.append(f"  {content}")
                for line in tool_lines:
                    lines.append(f"  {line}")
                    if "competitor-analysis" in line:
                        competitor_calls += 1
                    if "subagent:" in line:
                        task_calls.append(line.rsplit(":", 1)[-1].strip())

                if lines:
                    append_log(paths, *lines)
                    elapsed = time.time() - start
                    progress = max(
                        8,
                        min(
                            90,
                            int((elapsed / ESTIMATED_RUN_SECONDS) * 82)
                            + min(len(task_calls) * 5, 40)
                            + min(competitor_calls * 4, 12),
                        ),
                    )
                    write_run_status(
                        paths,
                        "running",
                        target_company=target_company,
                        started_at_ts=start,
                        progress_percent=progress,
                        last_node=node_name,
                        task_calls=len(task_calls),
                        competitor_calls=competitor_calls,
                    )

    except Exception as exc:
        message = f"运行失败: {type(exc).__name__}: {exc}"
        error_text = traceback.format_exc()
        append_log(paths, "", message, error_text)
        paths.error_log.write_text(read_run_log(paths, max_lines=10000), encoding="utf-8")
        write_run_status(paths, "error", target_company=target_company, message=message)
        return

    elapsed = time.time() - start
    recovery_note = recover_final_report(paths, last_report_candidate)
    if recovery_note:
        append_log(paths, recovery_note)
    final_report = read_final_markdown(paths)
    write_run_status(
        paths,
        "rendering",
        target_company=target_company,
        started_at_ts=start,
        progress_percent=94,
        message="正在生成英文报告和中英文 PDF。",
    )
    append_log(paths, "正在生成英文版报告和中英文 WeasyPrint PDF...")
    pdf_statuses = try_create_pdfs(paths, final_report, target_company)
    files = read_workpaper_names(paths.run_dir)

    summary = [
        f"完成，总耗时 {elapsed:.1f} 秒 ({elapsed / 60:.1f} 分钟)",
        f"生成文件: {', '.join(files) if files else '无'}",
        *pdf_statuses,
        f"subagent 调用数: {len(task_calls)}",
        f"competitor-analysis 调用数: {competitor_calls} (期望: 3)",
    ]
    record = make_history_record(
        paths=paths,
        target_company=target_company,
        status=(
            "completed"
            if paths.pdf_zh.exists() and paths.pdf_en.exists()
            else "completed_without_report"
            if not paths.markdown.exists()
            else "completed_without_pdf"
        ),
        elapsed_seconds=elapsed,
        files=files,
        summary=summary,
    )
    history_warning = try_save_history(paths, record)
    if history_warning:
        summary.append(history_warning)

    append_log(paths, "", *summary)
    write_run_status(
        paths,
        record["status"],
        target_company=target_company,
        summary=summary,
        markdown_path=str(paths.markdown),
        markdown_en_path=str(paths.markdown_en) if paths.markdown_en.exists() else None,
        pdf_path=str(paths.pdf_zh) if paths.pdf_zh.exists() else None,
        pdf_zh_path=str(paths.pdf_zh) if paths.pdf_zh.exists() else None,
        pdf_en_path=str(paths.pdf_en) if paths.pdf_en.exists() else None,
        progress_percent=100,
    )


def start_due_diligence(
    target_company: str,
    recursion_limit: int,
) -> tuple[str, str, str, Optional[str], Optional[str], object, str, str]:
    target_company = target_company.strip()
    if not target_company:
        return "请输入目标公司名。", "", "", None, None, gr.update(), "", progress_html({"status": "unknown"})

    paths = create_run_paths(target_company)
    write_run_status(paths, "queued", target_company=target_company, progress_percent=3)
    append_log(
        paths,
        f"目标公司: {target_company}",
        f"运行 ID: {paths.run_id}",
        "任务已提交到后台。页面将自动轮询日志；请不要反复点击开始按钮。",
    )

    worker = threading.Thread(
        target=run_due_diligence_job,
        args=(target_company, recursion_limit, paths),
        daemon=True,
    )
    worker.start()

    return (
        read_run_log(paths),
        "",
        "任务已在后台启动。日志会自动刷新。",
        None,
        None,
        gr.update(),
        paths.run_id,
        progress_html(read_run_status(paths)),
    )


def poll_run(run_id: str | None) -> tuple[object, object, object, object, object, object, object]:
    if not run_id:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), progress_html({"status": "unknown"})

    paths = paths_for_run_id(run_id)
    status = read_run_status(paths)
    log_text = read_run_log(paths)
    state = status.get("status", "unknown")
    progress = progress_html(status)

    if state in {"queued", "initializing", "running", "rendering", "unknown"}:
        stale_seconds = seconds_since_last_log(paths)
        if stale_seconds is not None and stale_seconds > STALL_WARNING_SECONDS:
            summary = (
                f"当前状态: {state}。Agent 已经 {stale_seconds:.0f} 秒没有产生新日志，"
                "通常表示内部模型调用或工具调用仍在等待。已启用模型/研究超时保护；"
                "如果超过超时仍无进展，请停止当前 Space 并重试。"
            )
        else:
            summary = f"当前状态: {state}。后台任务仍在运行，页面会自动刷新日志。"
        return log_text, gr.update(), summary, gr.update(), gr.update(), gr.update(), progress

    if state == "error":
        summary = f"当前状态: error。{status.get('message', '请查看运行日志。')}"
        return log_text, gr.update(), summary, gr.update(), gr.update(), gr.update(), progress

    final_report = read_final_markdown(paths)
    pdf_zh_file = str(paths.pdf_zh) if paths.pdf_zh.exists() else None
    pdf_en_file = str(paths.pdf_en) if paths.pdf_en.exists() else None
    summary_lines = status.get("summary") or []
    summary = "\n".join(summary_lines) if isinstance(summary_lines, list) else str(summary_lines)
    return (
        log_text,
        final_report,
        summary,
        pdf_zh_file,
        pdf_en_file,
        gr.update(choices=history_choices(), value=run_id),
        progress,
    )


with gr.Blocks(title=APP_TITLE) as demo:
    gr.Markdown(f"# {APP_TITLE}\n\n{APP_SUBTITLE}")

    with gr.Row():
        with gr.Column(scale=2):
            target_input = gr.Textbox(
                label="目标公司",
                placeholder="例如: Figma, Inc.",
                value="Figma, Inc.",
            )
        with gr.Column(scale=1):
            gr.Markdown("LangSmith tracing 已临时关闭。")
            recursion_input = gr.Slider(
                label="Recursion limit",
                minimum=50,
                maximum=150,
                step=10,
                value=DEFAULT_RECURSION_LIMIT,
            )

    run_button = gr.Button("开始尽调", variant="primary")
    progress_output = gr.HTML(value=progress_html({"status": "unknown"}))
    current_run_state = gr.State("")
    poll_timer = gr.Timer(value=POLL_SECONDS, active=True)

    with gr.Tabs():
        with gr.Tab("最终报告"):
            report_output = gr.Markdown(label="Final Report")
            with gr.Row():
                pdf_zh_output = gr.File(label="下载中文 PDF")
                pdf_en_output = gr.File(label="下载英文 PDF")
        with gr.Tab("运行日志"):
            log_output = gr.Textbox(label="Log", lines=24, max_lines=40)
        with gr.Tab("运行摘要"):
            summary_output = gr.Textbox(label="Summary", lines=8)
        with gr.Tab("历史记录"):
            refresh_button = gr.Button("刷新历史记录")
            history_dropdown = gr.Dropdown(
                label="历史报告",
                choices=history_choices(),
                value=None,
                interactive=True,
            )
            history_preview = gr.Markdown(label="历史报告预览")
            with gr.Row():
                history_pdf_zh_output = gr.File(label="下载历史中文 PDF")
                history_pdf_en_output = gr.File(label="下载历史英文 PDF")
            with gr.Row():
                history_markdown_output = gr.File(label="下载中文 Markdown 底稿")
                history_markdown_en_output = gr.File(label="下载英文 Markdown 底稿")

    gr.Markdown(
        "需要在 Hugging Face Space Secrets 中配置 `DEEPSEEK_API_KEY` 和 "
        "`TAVILY_API_KEY`。未配置 Tavily 时可用 `PARALLEL_API_KEY` fallback。"
        "LangSmith tracing 当前已临时关闭。"
    )

    run_button.click(
        fn=start_due_diligence,
        inputs=[target_input, recursion_input],
        outputs=[
            log_output,
            report_output,
            summary_output,
            pdf_zh_output,
            pdf_en_output,
            history_dropdown,
            current_run_state,
            progress_output,
        ],
    )
    poll_timer.tick(
        fn=poll_run,
        inputs=current_run_state,
        outputs=[
            log_output,
            report_output,
            summary_output,
            pdf_zh_output,
            pdf_en_output,
            history_dropdown,
            progress_output,
        ],
        queue=False,
    )
    refresh_button.click(
        fn=refresh_history,
        outputs=[
            history_dropdown,
            history_preview,
            history_pdf_zh_output,
            history_pdf_en_output,
            history_markdown_output,
            history_markdown_en_output,
        ],
    )
    history_dropdown.change(
        fn=load_history_report,
        inputs=history_dropdown,
        outputs=[
            history_preview,
            history_pdf_zh_output,
            history_pdf_en_output,
            history_markdown_output,
            history_markdown_en_output,
        ],
    )
    demo.load(
        fn=refresh_history,
        outputs=[
            history_dropdown,
            history_preview,
            history_pdf_zh_output,
            history_pdf_en_output,
            history_markdown_output,
            history_markdown_en_output,
        ],
    )


if __name__ == "__main__":
    server_port = int(env_text("GRADIO_SERVER_PORT", env_text("PORT", "7860")))
    demo.queue(default_concurrency_limit=1).launch(
        server_name=env_text("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=server_port,
    )
