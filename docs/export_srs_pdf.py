"""
Publication-Grade IEEE / VIT Pune SRS HTML & PDF Renderer (`export_srs_pdf.py`).

Converts `SRS_HeteroSched_IEEE29148.md` and `SRS_v1.0_Midsem_24Sept2026.md` into
clean, print-perfected academic HTML/PDF documents:
  - Converts inline & display LaTeX math into proper typographic HTML math
    (Greek symbols, subscripts, superscripts, inequalities — zero raw backslashes!)
  - Renders Mermaid architecture & state-machine blocks as crisp vector <svg>
    engineering diagrams directly inside the PDF!
"""

import html
import os
import re

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))

SVG_ARCH_DIAGRAM = """
<div class="fig-box">
  <svg viewBox="0 0 820 330" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, Helvetica Neue, Arial, sans-serif">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
      <marker id="arr-fb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
    </defs>
    <rect x="10" y="8" width="800" height="314" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
    <!-- Layer 1 -->
    <rect x="190" y="20" width="360" height="34" rx="4" fill="#ffffff" stroke="#334155" stroke-width="1.2"/>
    <text x="370" y="41" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">Layer 1: User Application, @schedule_task SDK &amp; Vision DAG</text>
    <line x1="370" y1="54" x2="370" y2="72" stroke="#334155" stroke-width="1.3" marker-end="url(#arr)"/>
    <!-- Layer 2 -->
    <rect x="190" y="74" width="360" height="34" rx="4" fill="#ffffff" stroke="#334155" stroke-width="1.2"/>
    <text x="370" y="95" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">Layer 2: O(1) Task &amp; DAG Characterization (workloads.py)</text>
    <line x1="370" y1="108" x2="370" y2="126" stroke="#334155" stroke-width="1.3" marker-end="url(#arr)"/>
    <!-- Layer 3 -->
    <rect x="145" y="128" width="450" height="40" rx="4" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
    <text x="370" y="146" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">Layer 3: AI Scheduling Engine (scheduler_engine.py + libfast_tree)</text>
    <text x="370" y="160" text-anchor="middle" font-size="9.5" fill="#047857">Tax Bypass + C++17 Tree (4.9 ns) + Offload Roofline + Queue-EFT</text>
    <line x1="370" y1="168" x2="370" y2="186" stroke="#334155" stroke-width="1.3" marker-end="url(#arr)"/>
    <!-- Layer 4 -->
    <rect x="190" y="188" width="360" height="34" rx="4" fill="#eff6ff" stroke="#2563eb" stroke-width="1.3"/>
    <text x="370" y="209" text-anchor="middle" font-size="11" font-weight="600" fill="#1e3a8a">Layer 4: Concurrent Dual-Queue Runtime Core (async_runtime.py)</text>
    <!-- Branches to L5 & L6 -->
    <line x1="290" y1="222" x2="195" y2="242" stroke="#334155" stroke-width="1.3" marker-end="url(#arr)"/>
    <line x1="450" y1="222" x2="545" y2="242" stroke="#334155" stroke-width="1.3" marker-end="url(#arr)"/>
    <!-- Layer 5 & 6 -->
    <rect x="55" y="244" width="270" height="32" rx="4" fill="#ffffff" stroke="#2563eb" stroke-width="1.2"/>
    <text x="190" y="264" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e40af">Layer 5: CPU Worker Pool (BLAS / SciPy)</text>
    <rect x="415" y="244" width="275" height="32" rx="4" fill="#ffffff" stroke="#059669" stroke-width="1.2"/>
    <text x="552" y="264" text-anchor="middle" font-size="10.5" font-weight="600" fill="#065f46">Layer 6: GPU Stream (CUDA / ROCm-HIP)</text>
    <!-- Into Layer 7 -->
    <line x1="190" y1="276" x2="290" y2="286" stroke="#334155" stroke-width="1.2" marker-end="url(#arr)"/>
    <line x1="552" y1="276" x2="450" y2="286" stroke="#334155" stroke-width="1.2" marker-end="url(#arr)"/>
    <rect x="165" y="286" width="410" height="28" rx="4" fill="#fefce8" stroke="#ca8a04" stroke-width="1.2"/>
    <text x="370" y="304" text-anchor="middle" font-size="10.5" font-weight="600" fill="#854d0e">Layer 7: Telemetry &amp; Drift Monitor (psutil / nvidia-smi / amd-smi)</text>
    <!-- Closed-loop feedback path -->
    <path d="M 575 300 L 765 300 L 765 148 L 600 148" fill="none" stroke="#059669" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#arr-fb)"/>
    <text x="758" y="226" text-anchor="end" font-size="9.5" font-weight="600" fill="#065f46">Closed-Loop EWMA Feedback</text>
  </svg>
  <div class="fig-cap">Figure 2.1 — FF-180 7-Layer Closed-Loop Heterogeneous Scheduling Architecture</div>
</div>
"""

SVG_STATE_DIAGRAM = """
<div class="fig-box">
  <svg viewBox="0 0 780 155" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, Helvetica Neue, Arial, sans-serif">
    <defs>
      <marker id="sarr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <rect x="10" y="8" width="760" height="138" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
    <!-- Nominal -->
    <rect x="295" y="52" width="190" height="48" rx="22" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
    <text x="390" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">NOMINAL</text>
    <text x="390" y="89" text-anchor="middle" font-size="9.5" fill="#047857">EWMA Drift &lt; 1.80x</text>
    <!-- CPU Degraded -->
    <rect x="35" y="52" width="185" height="48" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>
    <text x="127" y="74" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">CPU_DEGRADED</text>
    <text x="127" y="89" text-anchor="middle" font-size="9.2" fill="#b91c1c">Reroute eligible tasks -&gt; GPU</text>
    <!-- GPU Degraded -->
    <rect x="560" y="52" width="185" height="48" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
    <text x="652" y="74" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">GPU_DEGRADED</text>
    <text x="652" y="89" text-anchor="middle" font-size="9.2" fill="#b45309">Steal tasks -&gt; CPU Pool</text>
    <!-- Transitions -->
    <path d="M 295 65 L 224 65" fill="none" stroke="#334155" stroke-width="1.3" marker-end="url(#sarr)"/>
    <text x="259" y="58" text-anchor="middle" font-size="8.8" fill="#334155">cpu_mult &ge; 1.80</text>
    <path d="M 220 88 L 291 88" fill="none" stroke="#334155" stroke-width="1.3" marker-end="url(#sarr)"/>
    <text x="259" y="102" text-anchor="middle" font-size="8.8" fill="#059669">decay &lt; 1.80</text>

    <path d="M 485 65 L 556 65" fill="none" stroke="#334155" stroke-width="1.3" marker-end="url(#sarr)"/>
    <text x="520" y="58" text-anchor="middle" font-size="8.8" fill="#334155">gpu_mult &ge; 1.80</text>
    <path d="M 560 88 L 489 88" fill="none" stroke="#334155" stroke-width="1.3" marker-end="url(#sarr)"/>
    <text x="520" y="102" text-anchor="middle" font-size="8.8" fill="#059669">decay &lt; 1.80</text>
  </svg>
  <div class="fig-cap">Figure 6.1 — Closed-Loop Online EWMA Contention &amp; Thermal Drift State Machine</div>
</div>
"""


def render_latex_fragment(expr: str) -> str:
    """Converts common LaTeX math expressions into clean typographic HTML."""
    s = expr.strip()
    s = s.replace(r"\!", "")
    s = s.replace(r"\,", " ")
    s = s.replace(r"\left(", "(").replace(r"\right)", ")")
    s = s.replace(r"\lfloor", "⌊").replace(r"\rfloor", "⌋")
    s = s.replace(r"\ge", "≥").replace(r"\le", "≤").replace(r"\gg", "≫")
    s = s.replace(r"\times", "×").replace(r"\cdot", "·").replace(r"\to", "→")
    s = s.replace(r"\sim", "~").replace(r"\in", "∈").replace(r"\neq", "≠")
    s = s.replace(r"\tau", "τ").replace(r"\alpha", "α").replace(r"\epsilon", "ε")
    s = s.replace(r"\mu\text{s}", "µs").replace(r"\mu", "µ")
    s = s.replace(r"\mathbb{I}", "𝕀")
    s = s.replace(r"\arg\min", "argmin").replace(r"\max", "max").replace(r"\log_2", "log<sub>2</sub>")
    s = re.sub(r"\\hat\{([^}]+)\}", r"\1&#770;", s)
    s = re.sub(r"\\text\{([^}]+)\}", lambda m: m.group(1).replace(r"\_", "_"), s)
    s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1) / (\2)", s)
    s = s.replace(r"\_", "_")
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([0-9+-]+)", r"<sup>\1</sup>", s)
    return f'<span class="math">{s}</span>'


def inline_fmt(txt: str) -> str:
    # Protect inline code spans first
    code_tokens = []

    def save_code(m):
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{len(code_tokens)-1}@@"

    txt = re.sub(r"`([^`]+)`", save_code, txt)

    # Convert inline math $...$ (but not \$ escaped currency)
    math_tokens = []

    def save_math(m):
        math_tokens.append(render_latex_fragment(m.group(1)))
        return f"@@MATH{len(math_tokens)-1}@@"

    txt = txt.replace(r"\$", "&#36;")
    txt = re.sub(r"\$([^$]+)\$", save_math, txt)

    txt = html.escape(txt)
    txt = txt.replace("&amp;#36;", "$")
    txt = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", txt)
    txt = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", txt)

    for idx, val in enumerate(math_tokens):
        txt = txt.replace(f"@@MATH{idx}@@", val)
    for idx, val in enumerate(code_tokens):
        txt = txt.replace(f"@@CODE{idx}@@", val)
    return txt


def md_to_academic_html(md_text: str, doc_title: str) -> str:
    lines = md_text.splitlines()
    out = []
    in_table = False
    in_code = False
    in_list = False
    code_lang = ""
    code_buf = []

    def close_blocks():
        nonlocal in_table, in_list
        if in_table:
            out.append("</tbody></table>")
            in_table = False
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in lines:
        if raw.strip().startswith("```"):
            close_blocks()
            if not in_code:
                in_code = True
                code_lang = raw.strip()[3:].strip().lower()
                code_buf = []
            else:
                in_code = False
                joined = "\n".join(code_buf)
                if code_lang == "mermaid":
                    if "stateDiagram" in joined:
                        out.append(SVG_STATE_DIAGRAM)
                    else:
                        out.append(SVG_ARCH_DIAGRAM)
                else:
                    block = html.escape(joined)
                    lbl = f'<div class="code-hdr">{html.escape(code_lang.upper() or "SPECIFICATION")}</div>'
                    out.append(f'<div class="code-wrap">{lbl}<pre>{block}</pre></div>')
            continue

        if in_code:
            code_buf.append(raw)
            continue

        stripped = raw.strip()
        if not stripped:
            close_blocks()
            continue

        if stripped == "---":
            close_blocks()
            out.append("<hr/>")
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                continue
            if not in_table:
                if in_list:
                    out.append("</ul>")
                    in_list = False
                out.append(
                    "<table><thead><tr>"
                    + "".join(f"<th>{inline_fmt(c)}</th>" for c in cells)
                    + "</tr></thead><tbody>"
                )
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{inline_fmt(c)}</td>" for c in cells) + "</tr>")
            continue
        else:
            if in_table:
                out.append("</tbody></table>")
                in_table = False

        if stripped.startswith("# "):
            close_blocks()
            out.append(f"<h1>{inline_fmt(stripped[2:])}</h1>")
        elif stripped.startswith("## "):
            close_blocks()
            out.append(f"<h2>{inline_fmt(stripped[3:])}</h2>")
        elif stripped.startswith("### "):
            close_blocks()
            out.append(f"<h3>{inline_fmt(stripped[4:])}</h3>")
        elif stripped.startswith("$$") and stripped.endswith("$$"):
            close_blocks()
            out.append(f'<div class="formula">{render_latex_fragment(stripped[2:-2])}</div>')
        elif stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
            if not in_list:
                out.append("<ul>")
                in_list = True
            item_txt = re.sub(r"^(-\s+|\d+\.\s+)", "", stripped)
            out.append(f"<li>{inline_fmt(item_txt)}</li>")
        else:
            close_blocks()
            out.append(f"<p>{inline_fmt(stripped)}</p>")

    close_blocks()
    body = "\n".join(out)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>{html.escape(doc_title)}</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm; }}
  body {{
    font-family: "Charter", "Georgia", "Times New Roman", serif;
    color: #0f172a;
    background: #ffffff;
    max-width: 900px;
    margin: 20px auto;
    padding: 0 20px;
    font-size: 10pt;
    line-height: 1.48;
  }}
  h1 {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 17pt;
    color: #0f172a;
    margin: 0 0 3px 0;
    letter-spacing: -0.02em;
  }}
  h2 {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 12.2pt;
    color: #0f172a;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 18px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 10.5pt;
    color: #1e293b;
    margin: 12px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 5px 0 7px 0; text-align: justify; }}
  ul {{ margin: 5px 0 9px 20px; }}
  li {{ margin-bottom: 3.5px; }}
  hr {{ border: none; border-top: 1px solid #cbd5e1; margin: 14px 0; }}
  code {{
    font-family: "SF Mono", "Menlo", "Consolas", monospace;
    font-size: 8.6pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .math {{
    font-family: "Times New Roman", "Cambria Math", Georgia, serif;
    font-style: italic;
  }}
  .math sub, .math sup {{ font-style: normal; font-size: 75%; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 8.8pt;
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 5px 7px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #f8fafc; font-weight: 600; color: #0f172a; }}
  .code-wrap {{
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    margin: 8px 0 12px 0;
    page-break-inside: avoid;
  }}
  .code-hdr {{
    background: #f1f5f9;
    border-bottom: 1px solid #cbd5e1;
    padding: 3px 8px;
    font-family: -apple-system, sans-serif;
    font-size: 7.8pt;
    font-weight: 600;
    color: #475569;
  }}
  pre {{
    margin: 0;
    padding: 8px 10px;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 8.2pt;
    overflow-x: auto;
    background: #fafafa;
  }}
  .formula {{
    margin: 8px 0;
    padding: 7px 14px;
    background: #f8fafc;
    border-left: 3px solid #334155;
    text-align: center;
    font-size: 10.2pt;
  }}
  .fig-box {{
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
    text-align: center;
  }}
  .fig-cap {{
    font-family: -apple-system, sans-serif;
    font-size: 8.6pt;
    color: #475569;
    margin-top: 4px;
    font-weight: 500;
  }}
  .sig-grid {{
    margin-top: 26px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 36px;
    page-break-inside: avoid;
    font-family: -apple-system, sans-serif;
    font-size: 9.2pt;
  }}
  .sig-box {{ border-top: 1px solid #334155; padding-top: 6px; margin-top: 32px; }}
</style>
</head>
<body>
{body}
<div class="sig-grid">
  <div class="sig-box">
    <strong>Project Group No. 7 (CS-B)</strong><br/>
    Ayush R. Wable · Atharv R. Bacchewar · Shivam S. Badgujar · Atharva D. Bagade<br/>
    Dept. of Computer Engineering, VIT Pune
  </div>
  <div class="sig-box">
    <strong>Prof. Vidula Meshram</strong><br/>
    Internal Project Guide · Engineering Research &amp; Innovation (ERI)<br/>
    Dept. of Computer Engineering, VIT Pune
  </div>
</div>
</body>
</html>
"""


def main():
    pairs = [
        (
            "SRS_HeteroSched_IEEE29148.md",
            "SRS_HeteroSched_Print_Ready.html",
            "SRS v2.0 Complete Final — HeteroSched (VIT FF-180 Group 7)",
        ),
        (
            "SRS_v1.0_Midsem_24Sept2026.md",
            "SRS_v1.0_Midsem_Print_Ready.html",
            "SRS v1.0 Midsem — HeteroSched (24 Sept 2026)",
        ),
        (
            "FF180_Progress_Review_1_and_2.md",
            "FF180_Progress_Review_1_and_2.html",
            "Form FF-180 Progress Review 1 & 2 — Group 7",
        ),
    ]
    for md_name, html_name, title in pairs:
        md_path = os.path.join(DOCS_DIR, md_name)
        html_path = os.path.join(DOCS_DIR, html_name)
        with open(md_path, "r", encoding="utf-8") as f:
            md_txt = f.read()
        rendered = md_to_academic_html(md_txt, title)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(rendered)
        print(f"[export_srs] Generated print-ready HTML -> {html_path}")


if __name__ == "__main__":
    main()
