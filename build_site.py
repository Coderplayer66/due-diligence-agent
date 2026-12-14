"""Build the static GitHub Pages site (docs/index.html) for the Due Diligence Agent.

Usage:
    python3 build_site.py
"""

from __future__ import annotations

import html
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
EXAMPLE_FULL = ROOT / "examples" / "figma-inc-full-report.md"

HF_SPACE_URL = "https://huggingface.co/spaces/KentXU8/Due_diligence_agent"
REPO_URL = "https://github.com/Coderplayer66/due-diligence-agent"
PORTFOLIO_URL = "https://coderplayer66.github.io/hk-web3-portfolio/"

PHASE1 = [
    ("corporate-profile", "Corporate Profile", "Legal entity, founding history, leadership, HQ, headcount, parent / subsidiaries"),
    ("financial-health", "Financial Health", "Funding rounds or market cap, latest revenue, profitability, notable financial events"),
    ("litigation-regulatory", "Litigation & Regulatory", "Active / settled lawsuits, SEC filings, OFAC / sanctions screening, regulatory actions"),
    ("news-reputation", "News & Reputation", "12–24 months of tier-1 press, controversies, leadership changes, sentiment trend"),
    ("competitive-landscape", "Competitive Landscape", "Exactly 3 direct competitors (same category & segment) and target positioning"),
]

ENGINEERING = [
    ("Orchestration", "DeepAgents orchestrator dispatches all 5 Phase-1 subagents in parallel, parses 3 direct competitors, then fans out Phase-2 <code>competitor-analysis</code> subagents."),
    ("Search backend", "Tavily search by default (<code>SEARCH_PROVIDER=auto</code>), with automatic fallback to Parallel Task API when no Tavily key is configured."),
    ("Timeout guardrails", "240s default per LLM call and per research task; a timed-out branch is recorded as a confidence limitation and the run continues."),
    ("Long-running jobs", "Runs execute in a background thread; the Gradio UI polls <code>run.log</code> / <code>status.json</code> every ~5s with an estimated progress bar, avoiding Spaces request disconnects."),
    ("Sandboxed file writes", "Agent virtual paths (e.g. <code>/final-report.md</code>) are mapped via <code>FilesystemBackend</code> to <code>reports/&lt;run-id&gt;/</code>, never the system root."),
    ("Bilingual output", "Chinese report synthesized by DeepSeek, translated to English, and rendered to ZH/EN PDFs with WeasyPrint + Noto CJK fonts."),
    ("History", "Each successful run is indexed in <code>reports/history.json</code> (latest 100 runs) with downloadable PDFs and Markdown workpapers."),
]

STACK = ["Python", "DeepAgents 0.6.1", "LangChain", "DeepSeek (OpenAI-compatible API)", "Tavily", "Parallel", "Gradio 6.14", "WeasyPrint 66", "Hugging Face Spaces"]


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    report_md = EXAMPLE_FULL.read_text(encoding="utf-8") if EXAMPLE_FULL.exists() else "_Example report not found._"
    report_html = markdown.markdown(report_md, extensions=["tables", "sane_lists"])

    phase1_cards = "".join(
        f"<div class='card'><div class='tag'>{html.escape(slug)}</div><h4>{html.escape(title)}</h4><p>{html.escape(desc)}</p></div>"
        for slug, title, desc in PHASE1
    )
    eng_rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{v}</td></tr>" for k, v in ENGINEERING)
    stack_pills = "".join(f"<span class='pill'>{html.escape(s)}</span>" for s in STACK)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Due Diligence Agent — Multi-Agent Company Research</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --text:#1a202c; --muted:#4a5568; --accent:#3730a3; --accent2:#1d4ed8; --border:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}
  header {{ background:linear-gradient(135deg,#1e1b4b,#1d4ed8); color:#fff; padding:2.6rem 1.5rem 2.2rem; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:0 1rem; }}
  h1 {{ margin:0 0 .4rem; font-size:2rem; }}
  .sub {{ opacity:.92; max-width:820px; }}
  .btn-row {{ display:flex; flex-wrap:wrap; gap:.6rem; margin-top:1.2rem; }}
  .btn {{ background:rgba(255,255,255,.16); color:#fff; text-decoration:none; padding:.5rem .95rem; border-radius:6px; font-weight:600; font-size:.9rem; }}
  .btn:hover {{ background:rgba(255,255,255,.3); }}
  main {{ padding:2rem 0 4rem; }}
  section {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:1.5rem; margin-bottom:1.5rem; }}
  h2 {{ margin-top:0; color:var(--accent); border-bottom:2px solid var(--border); padding-bottom:.45rem; font-size:1.3rem; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:.9rem; }}
  .card {{ background:#f1f5f9; border-left:4px solid var(--accent2); border-radius:8px; padding:.85rem 1rem; }}
  .card h4 {{ margin:.25rem 0 .3rem; }}
  .card p {{ margin:0; color:var(--muted); font-size:.88rem; }}
  .tag {{ font-family:ui-monospace,Menlo,monospace; font-size:.75rem; color:var(--accent2); }}
  .flow {{ display:flex; flex-wrap:wrap; align-items:center; gap:.5rem; margin:1rem 0; font-weight:600; }}
  .flow span.step {{ background:#eef2ff; border:1px solid #c7d2fe; padding:.45rem .8rem; border-radius:6px; }}
  .flow span.arrow {{ color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
  th, td {{ border:1px solid var(--border); padding:.55rem .7rem; text-align:left; vertical-align:top; }}
  table.eng th {{ background:#eef2ff; width:190px; }}
  .pill {{ display:inline-block; background:#eef2ff; color:var(--accent); border-radius:999px; padding:.25rem .7rem; margin:.2rem; font-size:.84rem; font-weight:600; }}
  code {{ background:#f1f5f9; padding:.08rem .3rem; border-radius:4px; font-size:.85em; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:.9rem; border-radius:6px; overflow-x:auto; font-size:.82rem; }}
  pre code {{ background:none; color:inherit; }}
  .note {{ background:#fffbeb; border-left:4px solid #d97706; padding:.75rem 1rem; border-radius:6px; font-size:.9rem; color:#78350f; }}
  details {{ border:1px solid var(--border); border-radius:8px; padding:.6rem 1rem; background:#fafafa; }}
  summary {{ cursor:pointer; font-weight:700; color:var(--accent); }}
  .report {{ max-height:none; }}
  .report h1 {{ font-size:1.5rem; }} .report h2 {{ font-size:1.2rem; color:var(--accent2); }}
  .report table {{ margin:.6rem 0; }}
  footer {{ text-align:center; color:var(--muted); font-size:.85rem; padding-bottom:2rem; }}
  footer a {{ color:var(--accent2); }}
</style>
</head>
<body>
<header><div class="wrap">
  <h1> Due Diligence Agent</h1>
  <div class="sub">A multi-agent company due-diligence app: enter a company name, and an orchestrator runs 5 parallel research subagents, fans out to 3 direct competitors, and synthesizes a cited, confidence-rated bilingual (ZH/EN) report with PDF export.</div>
  <div class="btn-row">
    <a class="btn" href="{REPO_URL}" target="_blank">GitHub Source</a>
    <a class="btn" href="{HF_SPACE_URL}" target="_blank">Hugging Face Space</a>
    <a class="btn" href="#example">Example Report (Figma, Inc.)</a>
    <a class="btn" href="{PORTFOLIO_URL}" target="_blank">Main Portfolio</a>
  </div>
</div></header>

<main class="wrap">
  <section>
    <h2>1. Workflow</h2>
    <div class="flow">
      <span class="step">Company name</span><span class="arrow">→</span>
      <span class="step">Phase 1: 5 parallel subagents</span><span class="arrow">→</span>
      <span class="step">Parse 3 direct competitors</span><span class="arrow">→</span>
      <span class="step">Phase 2: competitor fan-out</span><span class="arrow">→</span>
      <span class="step">Synthesis + risk assessment</span><span class="arrow">→</span>
      <span class="step">ZH/EN Markdown + PDF</span>
    </div>
    <div class="grid">{phase1_cards}</div>
  </section>

  <section>
    <h2>2. Engineering &amp; Reliability</h2>
    <table class="eng">{eng_rows}</table>
  </section>

  <section>
    <h2>3. Tech Stack</h2>
    <div>{stack_pills}</div>
  </section>

  <section>
    <h2>4. Run Locally</h2>
<pre><code>pip install -r requirements.txt
export DEEPSEEK_API_KEY="..."
export TAVILY_API_KEY="..."      # or PARALLEL_API_KEY as fallback
python app.py                    # open the local Gradio URL</code></pre>
    <p style="color:var(--muted);font-size:.9rem">API keys are read from environment variables / Hugging Face Space Secrets only; no keys are stored in this repository.</p>
  </section>

  <section id="example">
    <h2>5. Example Output — Figma, Inc. (May 2026)</h2>
    <div class="note">This sample was generated in May 2026. It is AI-generated research output shown to demonstrate report structure, sourcing and confidence notes — it is <strong>not</strong> investment advice, and figures should be checked against primary filings before use.</div>
    <details style="margin-top:1rem" open>
      <summary>Show full report</summary>
      <div class="report">{report_html}</div>
    </details>
  </section>
</main>
<footer><a href="{PORTFOLIO_URL}">Portfolio</a> · <a href="{REPO_URL}">Source</a></footer>
</body>
</html>
"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("Built site at:", DOCS / "index.html")


if __name__ == "__main__":
    main()
