"""Build the static GitHub Pages showcase (docs/index.html) for Due Diligence Agent.

Usage:
    python3 build_site.py
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
EXAMPLE_FULL = ROOT / "examples" / "figma-inc-full-report.md"

HF_SPACE_URL = "https://huggingface.co/spaces/KentXU8/Due_diligence_agent"
REPO_URL = "https://github.com/Coderplayer66/due-diligence-agent"
PORTFOLIO_URL = "https://coderplayer66.github.io/hk-web3-portfolio/"
VISION_QC_URL = "https://coderplayer66.github.io/industrial-vision-qc/"
TICKET_AGENT_URL = "https://github.com/Coderplayer66/ticket-agent"

PHASE1 = [
    ("01 · corporate-profile", "Corporate Profile", "Legal entity, founding history, executive team, HQ, headcount, and subsidiaries."),
    ("02 · financial-health", "Financial Health", "Funding history or market cap, latest revenue, profitability, cash balance, and filings."),
    ("03 · litigation-regulatory", "Litigation & Regulatory", "Active and settled lawsuits, SEC 10-K/8-K disclosures, OFAC sanctions, and antitrust reviews."),
    ("04 · news-reputation", "News & Reputation", "12–24 months of primary press coverage, leadership turnover, controversies, and sentiment."),
    ("05 · competitive-landscape", "Competitive Landscape", "Identifies 3 direct competitors under ## Top 3 Competitors to trigger Phase 2."),
]

PHASE2_PEERS = [
    ("Sketch B.V.", "Desktop Incumbent", "macOS-native UI design tool; contrasts pricing model and OS lock-in."),
    ("Penpot (Kaleidos)", "Open-Source Peer", "Web-native SVG/CSS open-source platform targeting self-hosted enterprise teams."),
    ("Framer B.V.", "Adjacent Peer", "Interactive web publishing and site builder overlapping with Figma Sites."),
]

RELIABILITY_CARDS = [
    ("Tavily + Parallel Fallback", "Search Backend", "Uses Tavily search by default (<code>SEARCH_PROVIDER=auto</code>) and falls back to Parallel Task API when no Tavily key is set."),
    ("240s Branch Timeouts", "Fault Isolation", "Each LLM call and research branch enforces a 240s deadline; timed-out tracks are recorded as confidence limitations so runs finish."),
    ("Background Thread + 5s Poll", "Long-Running Jobs", "Analyses run in a worker thread while Gradio polls <code>run.log</code> and <code>status.json</code> every ~5s to avoid Spaces HTTP disconnects."),
    ("FilesystemBackend Sandbox", "Path Isolation", "Virtual agent paths (e.g. <code>/final-report.md</code>) map into <code>reports/&lt;run-id&gt;/</code> rather than the host filesystem root."),
    ("Bilingual ZH/EN + PDF", "WeasyPrint + Noto CJK", "Synthesizes the Chinese report via DeepSeek, translates to English, and renders both versions to PDF."),
    ("100-Run Audit History", "Reproducible Trail", "Indexes the latest 100 runs in <code>reports/history.json</code> with workpapers, Markdown drafts, and downloadable PDFs."),
]

STACK = [
    "Python 3.12",
    "DeepAgents 0.6.1",
    "LangChain",
    "DeepSeek API",
    "Tavily Search",
    "Parallel Task API",
    "Gradio 6.14",
    "WeasyPrint 66",
    "Hugging Face Spaces",
]


def split_report_chapters(md_text: str) -> list[tuple[str, str]]:
    """Split Markdown report into (chapter_title, rendered_html) pairs by H2."""
    cleaned = re.sub(r"^#\s+.*?\n+", "", md_text.strip(), count=1)
    parts = re.split(r"(?m)^##\s+", cleaned)
    chapters: list[tuple[str, str]] = []
    for part in parts:
        chunk = part.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        title = lines[0].strip()
        body_md = "\n".join(lines[1:]).strip()
        body_html = markdown.markdown(body_md, extensions=["tables", "sane_lists"])
        chapters.append((title, body_html))
    return chapters


def build_svg_architecture() -> str:
    """Inline SVG topology diagram for Phase 1 (5x) -> Phase 2 (3x) -> Deliverables."""
    return """<svg viewBox="0 0 460 270" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Multi-agent architecture diagram">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#6366f1"/>
    </marker>
  </defs>
  <rect x="8" y="8" width="444" height="254" rx="12" fill="#0f172a"/>
  <text x="24" y="32" fill="#94a3b8" font-size="11" font-family="ui-monospace,Menlo,monospace">DEEPAGENTS ORCHESTRATION TOPOLOGY</text>

  <rect x="24" y="108" width="84" height="54" rx="8" fill="#1e293b" stroke="#475569"/>
  <text x="66" y="131" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">Target</text>
  <text x="66" y="147" text-anchor="middle" fill="#a5b4fc" font-size="10">Company</text>

  <rect x="132" y="46" width="128" height="178" rx="8" fill="#1e1b4b" stroke="#4f46e5"/>
  <text x="196" y="65" text-anchor="middle" fill="#c7d2fe" font-size="10" font-weight="700">PHASE 1 · 5 PARALLEL</text>
  <rect x="142" y="74" width="108" height="24" rx="4" fill="#312e81"/><text x="196" y="90" text-anchor="middle" fill="#e0e7ff" font-size="9.5">corporate-profile</text>
  <rect x="142" y="102" width="108" height="24" rx="4" fill="#312e81"/><text x="196" y="118" text-anchor="middle" fill="#e0e7ff" font-size="9.5">financial-health</text>
  <rect x="142" y="130" width="108" height="24" rx="4" fill="#312e81"/><text x="196" y="146" text-anchor="middle" fill="#e0e7ff" font-size="9.5">litigation-regulatory</text>
  <rect x="142" y="158" width="108" height="24" rx="4" fill="#312e81"/><text x="196" y="174" text-anchor="middle" fill="#e0e7ff" font-size="9.5">news-reputation</text>
  <rect x="142" y="186" width="108" height="24" rx="4" fill="#4338ca"/><text x="196" y="202" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">competitive-landscape</text>

  <rect x="284" y="46" width="152" height="104" rx="8" fill="#0f2942" stroke="#0284c7"/>
  <text x="360" y="65" text-anchor="middle" fill="#bae6fd" font-size="10" font-weight="700">PHASE 2 · 3x FAN-OUT</text>
  <rect x="294" y="75" width="132" height="20" rx="4" fill="#0369a1"/><text x="360" y="88.5" text-anchor="middle" fill="#fff" font-size="9">competitor-analysis #1</text>
  <rect x="294" y="99" width="132" height="20" rx="4" fill="#0369a1"/><text x="360" y="112.5" text-anchor="middle" fill="#fff" font-size="9">competitor-analysis #2</text>
  <rect x="294" y="123" width="132" height="20" rx="4" fill="#0369a1"/><text x="360" y="136.5" text-anchor="middle" fill="#fff" font-size="9">competitor-analysis #3</text>

  <rect x="284" y="168" width="152" height="56" rx="8" fill="#064e3b" stroke="#10b981"/>
  <text x="360" y="191" text-anchor="middle" fill="#ecfdf5" font-size="10.5" font-weight="700">Synthesis &amp; Confidence</text>
  <text x="360" y="208" text-anchor="middle" fill="#a7f3d0" font-size="9.5">ZH + EN Markdown · WeasyPrint PDF</text>

  <line x1="108" y1="135" x2="130" y2="135" stroke="#6366f1" stroke-width="1.8" marker-end="url(#arr)"/>
  <path d="M 250 198 C 268 198, 266 98, 282 98" fill="none" stroke="#6366f1" stroke-width="1.8" marker-end="url(#arr)"/>
  <line x1="360" y1="150" x2="360" y2="166" stroke="#10b981" stroke-width="1.8" marker-end="url(#arr)"/>
  <text x="234" y="246" text-anchor="middle" fill="#64748b" font-size="9.5">Tavily Search (auto) / Parallel Fallback · 240s per-task timeout</text>
</svg>"""


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    report_md = EXAMPLE_FULL.read_text(encoding="utf-8") if EXAMPLE_FULL.exists() else "## Empty\nNo report found."
    chapters = split_report_chapters(report_md)

    phase1_cards = "".join(
        f"<div class='agent-card'><div class='agent-tag'>{html.escape(slug)}</div><h4>{html.escape(title)}</h4><p>{html.escape(desc)}</p></div>"
        for slug, title, desc in PHASE1
    )
    peer_cards = "".join(
        f"<div class='peer-card'><div class='peer-tier'>{html.escape(tier)}</div><h4>{html.escape(name)}</h4><p>{html.escape(desc)}</p></div>"
        for name, tier, desc in PHASE2_PEERS
    )
    rel_cards = "".join(
        f"<div class='rel-card'><div class='rel-badge'>{html.escape(badge)}</div><h4>{html.escape(title)}</h4><p>{desc}</p></div>"
        for title, badge, desc in RELIABILITY_CARDS
    )
    stack_pills = "".join(f"<span class='pill'>{html.escape(s)}</span>" for s in STACK)

    nav_buttons = []
    chapter_panels = []
    for idx, (title, body_html) in enumerate(chapters):
        active_cls = " active" if idx == 0 else ""
        nav_buttons.append(
            f"<button class='chap-btn{active_cls}' onclick='showChapter({idx}, this)'>{idx + 1}. {html.escape(title)}</button>"
        )
        chapter_panels.append(
            f"<article class='chap-panel{active_cls}' data-chap='{idx}'>"
            f"<div class='chap-kicker'>SECTION {idx + 1} OF {len(chapters)} · SAMPLE OUTPUT</div>"
            f"<h3>{html.escape(title)}</h3>"
            f"{body_html}"
            f"</article>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Due Diligence Agent — Multi-Agent Research Orchestrator</title>
<style>
  :root {{
    --bg:#f8fafc; --surface:#ffffff; --subtle:#f1f5f9;
    --ink:#0f172a; --muted:#475569; --faint:#64748b;
    --accent:#4f46e5; --accent-dark:#3730a3; --accent-soft:#eef2ff;
    --border:#e2e8f0;
    --shadow:0 1px 3px rgba(15,23,42,.05), 0 8px 24px rgba(15,23,42,.04);
  }}
  * {{ box-sizing:border-box; }}
  html {{ scroll-behavior:smooth; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif; background:var(--bg); color:var(--ink); line-height:1.6; }}
  a {{ color:var(--accent); }}

  /* Sticky Top Bar (Shared Portfolio Design System) */
  .topbar {{ position:sticky; top:0; z-index:40; background:rgba(255,255,255,.92); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); }}
  .topbar-inner {{ max-width:1160px; margin:0 auto; padding:.65rem 1.25rem; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:.75rem; }}
  .brand {{ font-weight:700; color:var(--ink); text-decoration:none; font-size:.95rem; display:flex; align-items:center; gap:.5rem; }}
  .brand-dot {{ width:9px; height:9px; border-radius:50%; background:var(--accent); display:inline-block; }}
  .nav-links {{ display:flex; flex-wrap:wrap; align-items:center; gap:.45rem; }}
  .nav-pill {{ text-decoration:none; color:var(--muted); font-size:.84rem; font-weight:600; padding:.36rem .75rem; border-radius:7px; transition:all .15s; }}
  .nav-pill:hover {{ background:var(--subtle); color:var(--ink); }}
  .nav-pill.current {{ background:var(--accent-soft); color:var(--accent-dark); }}
  .nav-cta {{ background:var(--ink); color:#fff; text-decoration:none; font-size:.82rem; font-weight:600; padding:.38rem .85rem; border-radius:7px; }}
  .nav-cta:hover {{ opacity:.9; }}

  .wrap {{ max-width:1160px; margin:0 auto; padding:0 1.25rem; }}

  /* Asymmetric Hero */
  .hero {{ padding:2.6rem 0 2.2rem; }}
  .hero-grid {{ display:grid; grid-template-columns:1.12fr .88fr; gap:2rem; align-items:center; }}
  @media (max-width:900px) {{ .hero-grid {{ grid-template-columns:1fr; }} }}
  .eyebrow {{ display:inline-block; font-size:.76rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--accent-dark); background:var(--accent-soft); padding:.26rem .7rem; border-radius:999px; margin-bottom:.8rem; }}
  h1 {{ margin:0 0 .75rem; font-size:2.25rem; line-height:1.15; letter-spacing:-.02em; }}
  .hero-sub {{ color:var(--muted); font-size:1.02rem; margin:0 0 1.2rem; max-width:58ch; }}
  .hero-actions {{ display:flex; flex-wrap:wrap; gap:.65rem; margin-bottom:1.3rem; }}
  .btn-primary {{ background:var(--accent); color:#fff; text-decoration:none; padding:.6rem 1.15rem; border-radius:8px; font-weight:600; font-size:.92rem; box-shadow:0 2px 8px rgba(79,70,229,.25); }}
  .btn-primary:hover {{ background:var(--accent-dark); }}
  .btn-ghost {{ background:var(--surface); color:var(--ink); border:1px solid var(--border); text-decoration:none; padding:.58rem 1.05rem; border-radius:8px; font-weight:600; font-size:.9rem; }}
  .btn-ghost:hover {{ background:var(--subtle); }}
  .hero-kpis {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.65rem; }}
  @media (max-width:600px) {{ .hero-kpis {{ grid-template-columns:repeat(2,1fr); }} }}
  .hkpi {{ background:var(--surface); border:1px solid var(--border); border-radius:9px; padding:.65rem .8rem; }}
  .hkpi .n {{ font-size:1.1rem; font-weight:800; color:var(--ink); }}
  .hkpi .l {{ font-size:.73rem; color:var(--faint); font-weight:600; }}
  .hero-visual {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:.75rem; box-shadow:var(--shadow); }}

  /* Sections */
  section {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:1.75rem; margin-bottom:1.6rem; box-shadow:var(--shadow); }}
  .sec-head {{ display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between; gap:.5rem; margin-bottom:1.1rem; border-bottom:1px solid var(--border); padding-bottom:.75rem; }}
  .sec-head h2 {{ margin:0; font-size:1.3rem; letter-spacing:-.01em; }}
  .sec-sub {{ color:var(--faint); font-size:.88rem; }}
  .sec-sub code {{ background:var(--subtle); padding:.06rem .3rem; border-radius:4px; font-size:.84em; }}

  /* Workflow Cards */
  .phase-label {{ font-size:.76rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--accent-dark); margin:.2rem 0 .6rem; }}
  .agent-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.8rem; }}
  .agent-card {{ background:var(--subtle); border-radius:10px; padding:.9rem 1rem; border-top:3px solid var(--accent); }}
  .agent-tag {{ font-family:ui-monospace,Menlo,monospace; font-size:.73rem; color:var(--accent-dark); font-weight:700; }}
  .agent-card h4 {{ margin:.25rem 0 .35rem; font-size:.98rem; }}
  .agent-card p {{ margin:0; font-size:.84rem; color:var(--muted); }}

  .handoff-bar {{ margin:1.1rem 0; background:#f0f9ff; border:1px solid #bae6fd; color:#0369a1; border-radius:9px; padding:.65rem 1rem; font-size:.86rem; font-weight:600; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:.5rem; }}
  .handoff-bar code {{ background:rgba(2,132,199,.12); padding:.06rem .3rem; border-radius:4px; }}
  .peer-grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.85rem; }}
  @media (max-width:740px) {{ .peer-grid {{ grid-template-columns:1fr; }} }}
  .peer-card {{ background:#f8fafc; border:1px solid var(--border); border-left:4px solid #0284c7; border-radius:10px; padding:.85rem 1rem; }}
  .peer-tier {{ font-size:.72rem; font-weight:700; text-transform:uppercase; color:#0369a1; }}
  .peer-card h4 {{ margin:.2rem 0 .3rem; font-size:.98rem; }}
  .peer-card p {{ margin:0; font-size:.84rem; color:var(--muted); }}

  /* Reliability Grid + Workspace Preview */
  .eng-split {{ display:grid; grid-template-columns:1.3fr .7fr; gap:1.25rem; align-items:start; }}
  @media (max-width:900px) {{ .eng-split {{ grid-template-columns:1fr; }} }}
  .rel-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.8rem; }}
  @media (max-width:600px) {{ .rel-grid {{ grid-template-columns:1fr; }} }}
  .rel-card {{ background:var(--subtle); border-radius:10px; padding:.9rem 1rem; }}
  .rel-badge {{ display:inline-block; font-size:.72rem; font-weight:700; color:var(--accent-dark); background:#fff; border:1px solid #c7d2fe; border-radius:999px; padding:.14rem .55rem; margin-bottom:.4rem; }}
  .rel-card h4 {{ margin:0 0 .3rem; font-size:.96rem; }}
  .rel-card p {{ margin:0; font-size:.83rem; color:var(--muted); }}
  .rel-card code {{ background:#e2e8f0; padding:.06rem .28rem; border-radius:4px; font-size:.85em; }}

  .ui-mock {{ background:#0f172a; color:#e2e8f0; border-radius:12px; padding:1rem; font-size:.82rem; }}
  .ui-mock-bar {{ display:flex; gap:6px; align-items:center; margin-bottom:.8rem; padding-bottom:.55rem; border-bottom:1px solid #1e293b; }}
  .dot {{ width:9px; height:9px; border-radius:50%; background:#475569; }}
  .ui-tabs {{ display:flex; gap:.4rem; flex-wrap:wrap; margin-bottom:.75rem; }}
  .ui-tab {{ background:#1e293b; color:#94a3b8; padding:.22rem .55rem; border-radius:5px; font-size:.74rem; }}
  .ui-tab.on {{ background:var(--accent); color:#fff; font-weight:600; }}
  .ui-progress {{ background:#1e293b; border-radius:999px; height:8px; overflow:hidden; margin:.45rem 0 .75rem; }}
  .ui-progress > div {{ width:82%; height:100%; background:linear-gradient(90deg,#6366f1,#10b981); }}
  .ui-tree {{ font-family:ui-monospace,Menlo,monospace; font-size:.75rem; color:#cbd5e1; background:#020617; border-radius:8px; padding:.7rem .8rem; line-height:1.5; overflow-x:auto; }}

  /* Chaptered Report Viewer */
  .viewer-shell {{ display:grid; grid-template-columns:245px minmax(0,1fr); gap:1.25rem; margin-top:1rem; align-items:start; }}
  @media (max-width:860px) {{ .viewer-shell {{ grid-template-columns:1fr; }} }}
  .chap-nav {{ display:flex; flex-direction:column; gap:.35rem; position:sticky; top:68px; }}
  .chap-btn {{ text-align:left; border:1px solid var(--border); background:var(--subtle); color:var(--muted); padding:.52rem .75rem; border-radius:8px; cursor:pointer; font-size:.84rem; font-weight:600; transition:all .15s; }}
  .chap-btn:hover {{ background:#e2e8f0; color:var(--ink); }}
  .chap-btn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .chap-btn.all-btn {{ margin-top:.4rem; background:#fff; border-style:dashed; }}
  .chap-panel {{ display:none; border:1px solid var(--border); border-radius:12px; padding:1.35rem 1.5rem; background:#fcfcfd; }}
  .chap-panel.active {{ display:block; }}
  .chap-panel.show-all {{ display:block; margin-bottom:1rem; }}
  .chap-kicker {{ font-family:ui-monospace,Menlo,monospace; font-size:.72rem; color:var(--accent-dark); margin-bottom:.25rem; }}
  .chap-panel h3 {{ margin:.1rem 0 .85rem; font-size:1.22rem; color:var(--ink); border-bottom:1px solid var(--border); padding-bottom:.45rem; }}
  .chap-panel table {{ width:100%; border-collapse:collapse; font-size:.86rem; margin:.75rem 0; }}
  .chap-panel th, .chap-panel td {{ border:1px solid var(--border); padding:.48rem .65rem; text-align:left; }}
  .chap-panel th {{ background:var(--subtle); }}
  .chap-panel ul {{ padding-left:1.25rem; }}

  .caveat {{ background:#fffbeb; border-left:4px solid #f59e0b; padding:.8rem 1rem; border-radius:8px; font-size:.88rem; color:#78350f; }}
  .caveat code {{ background:rgba(180,83,9,.12); padding:.06rem .28rem; border-radius:4px; }}
  .two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; }}
  @media (max-width:780px) {{ .two-col {{ grid-template-columns:1fr; }} }}
  .pill {{ display:inline-block; background:var(--accent-soft); color:var(--accent-dark); border-radius:999px; padding:.28rem .75rem; margin:.22rem; font-size:.82rem; font-weight:600; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:1rem; border-radius:10px; overflow-x:auto; font-size:.83rem; margin:0; }}
  footer {{ text-align:center; color:var(--faint); font-size:.84rem; padding:1rem 0 2.5rem; }}
  footer a {{ color:var(--accent-dark); text-decoration:none; font-weight:600; }}
  footer a:hover {{ text-decoration:underline; }}
</style>
</head>
<body>

<nav class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="{PORTFOLIO_URL}"><span class="brand-dot"></span>Kent_XU · Portfolio</a>
    <div class="nav-links">
      <a class="nav-pill" href="{PORTFOLIO_URL}">Web3 &amp; RWA Hub</a>
      <a class="nav-pill current" href="#">Due Diligence Agent</a>
      <a class="nav-pill" href="{VISION_QC_URL}">Industrial Vision QC</a>
      <a class="nav-pill" href="{TICKET_AGENT_URL}" target="_blank">Ticket Agent</a>
      <a class="nav-cta" href="{REPO_URL}" target="_blank">GitHub Repo ↗</a>
    </div>
  </div>
</nav>

<div class="wrap">
  <header class="hero">
    <div class="hero-grid">
      <div>
        <div class="eyebrow">Multi-Agent Research App · DeepAgents + Gradio</div>
        <h1>Due Diligence Agent</h1>
        <p class="hero-sub">Enter a company name to dispatch 5 parallel Phase-1 research tracks, parse 3 direct competitors for Phase-2 fan-out, and compile a cited, confidence-rated bilingual (ZH/EN) report with WeasyPrint PDF export.</p>
        <div class="hero-actions">
          <a class="btn-primary" href="{HF_SPACE_URL}" target="_blank">Open Hugging Face Space</a>
          <a class="btn-ghost" href="#example">Inspect Sample Dossier</a>
          <a class="btn-ghost" href="#reliability">Engineering Design</a>
        </div>
        <div class="hero-kpis">
          <div class="hkpi"><div class="n">5 Tracks</div><div class="l">Phase-1 Parallel</div></div>
          <div class="hkpi"><div class="n">3 Peers</div><div class="l">Phase-2 Fan-Out</div></div>
          <div class="hkpi"><div class="n">7 / 7</div><div class="l">Offline Unit Tests</div></div>
          <div class="hkpi"><div class="n">ZH + EN</div><div class="l">WeasyPrint PDF</div></div>
        </div>
      </div>
      <div class="hero-visual">
        {build_svg_architecture()}
      </div>
    </div>
  </header>

  <section id="workflow">
    <div class="sec-head">
      <h2>1. Two-Stage Orchestration Pipeline</h2>
      <span class="sec-sub">Sequential barrier between primary company profiling and peer benchmarking</span>
    </div>
    <div class="phase-label">Phase 1 · 5 Parallel Research Subagents</div>
    <div class="agent-grid">{phase1_cards}</div>
    <div class="handoff-bar">
      <span>Programmatic Handoff → Orchestrator parses <code>## Top 3 Competitors</code> from <code>/competitive-landscape.md</code></span>
      <span>Dispatches 3 Phase-2 Subagents</span>
    </div>
    <div class="phase-label">Phase 2 · Competitor Fan-Out (Example: Figma, Inc. Run)</div>
    <div class="peer-grid">{peer_cards}</div>
  </section>

  <section id="reliability">
    <div class="sec-head">
      <h2>2. Reliability &amp; Gradio Space Architecture</h2>
      <span class="sec-sub">Built for Hugging Face Spaces stability (<code>app.py</code>, 1,437 lines)</span>
    </div>
    <div class="eng-split">
      <div class="rel-grid">{rel_cards}</div>
      <div class="ui-mock" aria-label="Gradio app UI layout summary">
        <div class="ui-mock-bar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span style="margin-left:auto;color:#94a3b8;font-size:.74rem">Gradio 6.14 · Live Job Monitor</span></div>
        <div class="ui-tabs">
          <span class="ui-tab on">最终报告</span>
          <span class="ui-tab">运行日志 (5s poll)</span>
          <span class="ui-tab">运行摘要</span>
          <span class="ui-tab">历史记录 (100)</span>
        </div>
        <div style="font-size:.78rem;color:#cbd5e1">Phase 2 · Benchmarking 3 direct peers (~82%)</div>
        <div class="ui-progress"><div></div></div>
        <div class="ui-tree">reports/&lt;run-id&gt;/
├── corporate-profile.md
├── financial-health.md
├── litigation-regulatory.md
├── news-reputation.md
├── competitive-landscape.md
├── final-report.md / .en.md
├── final-report.zh.pdf / .en.pdf
└── run.log &amp; status.json</div>
      </div>
    </div>
  </section>

  <section id="example">
    <div class="sec-head">
      <h2>3. Interactive Sample Dossier — Figma, Inc. (May 2026)</h2>
      <span class="sec-sub">Browse by chapter or expand all · {len(chapters)} sections compiled</span>
    </div>
    <div class="caveat">
      <strong>Scope &amp; Verification Note:</strong> This sample was generated in May 2026. Current <code>app.py</code> defaults to <code>deepseek-v4-flash</code> + Tavily search (falling back to Parallel Task API when configured). Content is AI-generated research shown to demonstrate report structure, citations, and confidence notes — it is <strong>not</strong> investment advice, and figures should be verified against primary filings before use.
    </div>
    <div class="viewer-shell">
      <div class="chap-nav">
        {''.join(nav_buttons)}
        <button class="chap-btn all-btn" onclick="showAllChapters(this)">Show All {len(chapters)} Chapters</button>
      </div>
      <div class="chap-content">
        {''.join(chapter_panels)}
      </div>
    </div>
  </section>

  <section>
    <div class="two-col">
      <div>
        <div class="sec-head"><h2>4. Run Locally &amp; Tests</h2></div>
<pre><code>pip install -r requirements.txt
export DEEPSEEK_API_KEY="..."
export TAVILY_API_KEY="..."      # or PARALLEL_API_KEY
python app.py                    # open local Gradio UI
python -m unittest discover -s tests -v</code></pre>
        <p style="color:var(--faint);font-size:.84rem;margin-top:.65rem">API keys are read only from environment variables or Space Secrets; no credentials are stored in this repository.</p>
      </div>
      <div>
        <div class="sec-head"><h2>5. Tech Stack</h2></div>
        <div>{stack_pills}</div>
      </div>
    </div>
  </section>

  <footer><a href="{PORTFOLIO_URL}">Web3 &amp; RWA Hub</a> · <a href="{VISION_QC_URL}">Industrial Vision QC</a> · <a href="{TICKET_AGENT_URL}" target="_blank">Ticket Agent</a> · <a href="{REPO_URL}" target="_blank">GitHub Source</a></footer>
</div>

<script>
function showChapter(idx, btn) {{
  document.querySelectorAll('.chap-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.chap-panel').forEach(p => {{
    p.classList.remove('show-all');
    p.classList.toggle('active', Number(p.dataset.chap) === idx);
  }});
}}
function showAllChapters(btn) {{
  document.querySelectorAll('.chap-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.chap-panel').forEach(p => {{
    p.classList.remove('active');
    p.classList.add('show-all');
  }});
}}
</script>
</body>
</html>
"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("Built modern showcase at:", DOCS / "index.html")


if __name__ == "__main__":
    main()
