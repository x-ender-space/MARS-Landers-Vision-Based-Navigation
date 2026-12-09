#!/usr/bin/env python3
"""Build the web edition of the paper from the LaTeX source (same text, same tables, same figures).

Handles the LaTeX subset the paper uses: sections, paragraphs, equation/itemize/enumerate/figure/table
environments, \\input tables, citations, references, inline formatting. Math is left as TeX and typeset
in the browser by MathJax 3 (SVG output: no external stylesheet or font files). Figures are embedded
as data URIs. Run: python3 docs/paper/build_html.py  -> docs/paper/paper.html
"""
import base64
import html
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "trn_real_descent.tex")
OUT = os.path.join(ROOT, "paper.html")

tex = open(SRC).read()
body = tex.split("\\begin{document}", 1)[1].split("\\end{document}", 1)[0]
title = re.search(r"\\title\{\\textbf\{(.*?)\}\}", tex, re.S).group(1).replace("\\\\", " ")
author = re.search(r"\\author\{(.*?)\}", tex, re.S).group(1).replace("\\\\", "·")
date = re.search(r"\\date\{(.*?)\}", tex).group(1)

# ---------------- bibliography & citation numbers (order of first citation)
bib = dict(re.findall(r"\\bibitem\{(.*?)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", body, re.S))
order = []
for keys in re.findall(r"\\cite\{(.*?)\}", body.split("\\begin{thebibliography}")[0]):
    for k in keys.split(","):
        k = k.strip()
        if k not in order:
            order.append(k)
cnum = {k: i + 1 for i, k in enumerate(order)}

# ---------------- labels -> numbers
sec_n, eq_n, fig_n, tab_n = 0, 0, 0, 0
labels = {}
sub_n = 0
for m in re.finditer(r"\\(section|subsection)\{.*?\}(?:\s*\\label\{(.*?)\})?|\\begin\{(equation|figure|table)\}(.*?)\\end\{\3\}", body, re.S):
    if m.group(1) == "section":
        sec_n += 1
        sub_n = 0
        if m.group(2):
            labels[m.group(2)] = str(sec_n)
    elif m.group(1) == "subsection":
        sub_n += 1
        if m.group(2):
            labels[m.group(2)] = f"{sec_n}.{sub_n}"
    else:
        env, inner = m.group(3), m.group(4)
        lab = re.search(r"\\label\{(.*?)\}", inner)
        if env == "equation":
            eq_n += 1
            n = eq_n
        elif env == "figure":
            fig_n += 1
            n = fig_n
        else:
            tab_n += 1
            n = tab_n
        if lab:
            labels[lab.group(1)] = str(n)

# ---------------- inline conversion (math protected)
MATH = []


def protect(s):
    def keep(m):
        MATH.append(m.group(0))
        return f"\x00{len(MATH) - 1}\x00"
    return re.sub(r"\$[^$]+\$", keep, s)


def restore(s):
    return re.sub(r"\x00(\d+)\x00", lambda m: html.escape(MATH[int(m.group(1))], quote=False), s)


def inline(s):
    s = protect(s)
    s = html.escape(s, quote=False)
    s = re.sub(r"\\cite\{(.*?)\}", lambda m: "[" + ", ".join(
        f'<a href="#ref-{k.strip()}">{cnum[k.strip()]}</a>' for k in m.group(1).split(",")) + "]", s)
    s = re.sub(r"\\path\{([^{}]*)\}", lambda m: f'<code>{m.group(1)}</code>', s)
    s = re.sub(r"\\url\{([^{}]*)\}", lambda m: f'<a href="{m.group(1)}">{m.group(1)}</a>', s)
    s = re.sub(r"\\eqref\{(.*?)\}", lambda m: f'(<a href="#{m.group(1)}">{labels.get(m.group(1), "?")}</a>)', s)
    s = re.sub(r"\\ref\{(.*?)\}", lambda m: f'<a href="#{m.group(1)}">{labels.get(m.group(1), "?")}</a>', s)
    for _ in range(3):
        s = re.sub(r"\\emph\{([^{}]*)\}", r"<em>\1</em>", s)
        s = re.sub(r"\\textbf\{([^{}]*)\}", r"<strong>\1</strong>", s)
        s = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", s)
    s = s.replace("\\_", "_").replace("\\%", "%").replace("\\&amp;", "&amp;").replace("\\,", "\u2009")
    s = s.replace("~", "\u00a0").replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    s = s.replace("\\'c", "ć").replace("\\'e", "é").replace("\\`a", "à")
    s = re.sub(r"\\label\{.*?\}", "", s)
    s = re.sub(r"\\(small|centering|noindent)\b", "", s)
    s = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", s)
    return restore(s).strip()


def table_html(path):
    t = open(os.path.join(ROOT, path)).read()
    inner = re.search(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*)\\end\{tabular\}", t, re.S).group(1)
    rows, head_done = [], False
    out = ['<div class="tablewrap"><table>']
    lines = [r.strip() for r in re.split(r"\\\\", inner)]
    section = "thead"
    out.append("<thead>")
    for raw in lines:
        if not raw:
            continue
        mid = "\\midrule" in raw
        raw = raw.replace("\\toprule", "").replace("\\bottomrule", "")
        if mid and section == "thead":
            parts = raw.split("\\midrule")
            for p in parts[:-1]:
                if p.strip():
                    out.append(row_html(p, "th"))
            out.append("</thead><tbody>")
            section = "tbody"
            raw = parts[-1]
        elif mid:
            raw = raw.replace("\\midrule", "")
            out.append('<tr class="gap"><td colspan="20"></td></tr>')
        if raw.strip():
            out.append(row_html(raw, "th" if section == "thead" else "td"))
    if section == "thead":
        out.append("</thead><tbody>")
    out.append("</tbody></table></div>")
    del rows, head_done
    return "\n".join(out)


def row_html(raw, tag):
    cells = []
    for c in raw.split("&"):
        c = c.strip()
        m = re.match(r"\\multicolumn\{(\d+)\}\{.*?\}\{(.*)\}", c)
        if m:
            cells.append(f'<{tag} colspan="{m.group(1)}" class="mc">{inline(m.group(2))}</{tag}>')
        else:
            cells.append(f"<{tag}>{inline(c)}</{tag}>")
    return "<tr>" + "".join(cells) + "</tr>"


def img_uri(path):
    b = open(os.path.join(ROOT, path), "rb").read()
    return "data:image/png;base64," + base64.b64encode(b).decode()


# ---------------- block conversion
main = body.split("\\begin{thebibliography}")[0]
main = main.replace("\\maketitle", "")
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main, re.S).group(1)
main = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", main, flags=re.S)

blocks = []
toc = []
sec_c = sub_c = 0
eq_c = fig_c = tab_c = 0
pos = 0
pattern = re.compile(r"\\section\{(.*?)\}(?:\s*\\label\{(.*?)\})?|\\subsection\{(.*?)\}(?:\s*\\label\{(.*?)\})?|"
                     r"\\begin\{(equation|figure|table|itemize|enumerate)\}(.*?)\\end\{\5\}", re.S)


def paragraphs(text):
    out = []
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        if not p:
            continue
        m = re.match(r"\\paragraph\{(.*?)\}\s*(.*)", p, re.S)
        if m:
            out.append(f'<p><strong class="runin">{inline(m.group(1))}</strong> {inline(m.group(2))}</p>')
        else:
            out.append(f"<p>{inline(p)}</p>")
    return out


for m in pattern.finditer(main):
    blocks += paragraphs(main[pos:m.start()])
    pos = m.end()
    if m.group(1):
        sec_c += 1
        sub_c = 0
        sid = m.group(2) or f"s{sec_c}"
        toc.append((sid, f"{sec_c}", inline(m.group(1))))
        blocks.append(f'<h2 id="{sid}"><span class="num">{sec_c}</span>{inline(m.group(1))}</h2>')
    elif m.group(3):
        sub_c += 1
        sid = m.group(4) or f"s{sec_c}_{sub_c}"
        blocks.append(f'<h3 id="{sid}"><span class="num">{sec_c}.{sub_c}</span>{inline(m.group(3))}</h3>')
    else:
        env, inner = m.group(5), m.group(6)
        if env == "equation":
            eq_c += 1
            lab = re.search(r"\\label\{(.*?)\}", inner)
            eq = re.sub(r"\\label\{.*?\}", "", inner).strip()
            eid = lab.group(1) if lab else f"eq{eq_c}"
            blocks.append(f'<div class="eq" id="{eid}"><div class="eqbody">\\[{html.escape(eq, quote=False)}\\]</div>'
                          f'<span class="eqn">({eq_c})</span></div>')
        elif env in ("itemize", "enumerate"):
            items = [i.strip() for i in re.split(r"\\item", inner) if i.strip()]
            tag = "ul" if env == "itemize" else "ol"
            blocks.append(f"<{tag}>" + "".join(f"<li>{inline(i)}</li>" for i in items) + f"</{tag}>")
        elif env == "figure":
            fig_c += 1
            src = re.search(r"\\includegraphics\[.*?\]\{(.*?)\}", inner).group(1)
            cap = re.search(r"\\caption\{(.*)\}\s*\\label", inner, re.S).group(1)
            lab = re.search(r"\\label\{(.*?)\}", inner).group(1)
            blocks.append(f'<figure id="{lab}"><img src="{img_uri(src)}" alt="Figure {fig_c}" loading="lazy">'
                          f'<figcaption><span class="flabel">Figure {fig_c}.</span> {inline(cap)}</figcaption></figure>')
        elif env == "table":
            tab_c += 1
            cap = re.search(r"\\caption\{(.*?)\}\s*\\label", inner, re.S).group(1)
            lab = re.search(r"\\label\{(.*?)\}", inner).group(1)
            inp = re.search(r"\\input\{(.*?)\}", inner)
            if inp:
                tb = table_html(inp.group(1))
            else:
                tmp = os.path.join(ROOT, f".inline_table_{tab_c}.tex")
                open(tmp, "w").write(re.search(r"(\\begin\{tabular\}.*\\end\{tabular\})", inner, re.S).group(1))
                tb = table_html(os.path.basename(tmp))
                os.remove(tmp)
            blocks.append(f'<figure class="tbl" id="{lab}"><figcaption><span class="flabel">Table {tab_c}.</span> '
                          f'{inline(cap)}</figcaption>{tb}</figure>')
blocks += paragraphs(main[pos:])

refs = "".join(f'<li id="ref-{k}">{inline(bib[k].strip())}</li>' for k in order)
tochtml = "".join(f'<li><a href="#{sid}"><span class="num">{n}</span>{t}</a></li>' for sid, n, t in toc)

page = f"""<title>Mars Descent TRN Paper</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column (~66ch) with figures and tables breaking out to a wider measure. */
:root {{
  --bg: #f6f6f3; --paper: #ffffff; --ink: #1f2226; --muted: #5f646c; --rule: #dcdcd6;
  --accent: #9a4a22; --accent-soft: #f1e5dc; --tbl-head: #f0efea;
  --f-display: "Newsreader", "Iowan Old Style", Georgia, serif;
  --f-body: "Source Serif 4", "Iowan Old Style", Georgia, serif;
  --f-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
  --measure: 68ch; --wide: 980px;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #121417; --paper: #181b1f; --ink: #e5e3de; --muted: #a2a6ad; --rule: #2c3036;
  --accent: #e39a68; --accent-soft: #2a211b; --tbl-head: #1f2328; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #121417; --paper: #181b1f; --ink: #e5e3de; --muted: #a2a6ad; --rule: #2c3036;
  --accent: #e39a68; --accent-soft: #2a211b; --tbl-head: #1f2328; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--ink); font-family: var(--f-body); font-size: 17px; line-height: 1.62;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
.page {{ max-width: var(--wide); margin: 0 auto; padding-block: 48px 96px; }}
article > p, article > h2, article > h3, article > ul, article > ol, article > .eq {{ max-width: var(--measure); margin-left: auto; margin-right: auto; }}
header.paper {{ max-width: var(--measure); margin: 0 auto 40px; }}
.kicker {{ font-family: var(--f-mono); font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--accent); }}
h1 {{ font-family: var(--f-display); font-weight: 600; font-size: clamp(30px, 4.6vw, 44px); line-height: 1.12;
  text-wrap: balance; margin: 10px 0 14px; letter-spacing: -.01em; }}
.byline {{ color: var(--muted); font-size: 15px; }}
.abstract {{ background: var(--paper); border: 1px solid var(--rule); padding: 20px 24px; margin: 28px 0 8px; font-size: 16px; }}
.abstract h4 {{ font-family: var(--f-mono); font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin: 0 0 8px; font-weight: 500; }}
nav.toc {{ margin: 24px 0 8px; font-size: 15px; }}
nav.toc ol {{ list-style: none; padding: 0; margin: 0; columns: 2; column-gap: 32px; }}
nav.toc li {{ break-inside: avoid; padding: 2px 0; }}
nav.toc a {{ color: var(--ink); text-decoration: none; }} nav.toc a:hover {{ color: var(--accent); }}
.num {{ font-family: var(--f-mono); font-size: .78em; color: var(--accent); margin-right: .7em; font-weight: 500; }}
h2 {{ font-family: var(--f-display); font-weight: 600; font-size: 27px; line-height: 1.2; margin: 56px 0 12px; text-wrap: balance; }}
h3 {{ font-family: var(--f-display); font-weight: 500; font-size: 21px; margin: 32px 0 8px; text-wrap: balance; }}
p {{ margin: 0 0 14px; }} .runin {{ font-weight: 600; }}
a {{ color: var(--accent); }}
code {{ font-family: var(--f-mono); font-size: .86em; background: var(--accent-soft); padding: 1px 4px; border-radius: 3px; }}
ul, ol {{ padding-left: 1.3em; margin: 0 0 14px; }} li {{ margin: 4px 0; }}
.eq {{ display: grid; grid-template-columns: minmax(0,1fr) auto; align-items: center; gap: 12px; margin: 14px 0 18px; }}
.eqbody {{ overflow-x: auto; overflow-y: hidden; min-width: 0; }}
.eqn {{ font-family: var(--f-mono); font-size: 13px; color: var(--muted); }}
figure {{ margin: 34px auto; max-width: var(--wide); }}
figure img {{ display: block; width: 100%; height: auto; background: #fff; border: 1px solid var(--rule); }}
figcaption {{ max-width: var(--measure); margin: 10px auto 0; font-size: 14.5px; color: var(--muted); line-height: 1.5; }}
.flabel {{ font-family: var(--f-mono); font-size: 12.5px; color: var(--ink); font-weight: 500; }}
figure.tbl figcaption {{ margin: 0 auto 10px; }}
.tablewrap {{ overflow-x: auto; max-width: 100%; }}
td a {{ overflow-wrap: anywhere; word-break: break-all; }}
code {{ overflow-wrap: anywhere; }}
table {{ border-collapse: collapse; margin: 0 auto; font-size: 14px; font-variant-numeric: tabular-nums; background: var(--paper); }}
th, td {{ padding: 6px 12px; text-align: right; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; }} th {{ background: var(--tbl-head); font-weight: 600; font-family: var(--f-body); }}
th.mc {{ text-align: center; }} tr.gap td {{ padding: 0; border-bottom: 2px solid var(--rule); }}
ol.refs {{ font-size: 14.5px; color: var(--muted); padding-left: 1.6em; }} ol.refs li {{ margin: 6px 0; }}
.demo-note {{ border-left: 3px solid var(--accent); padding: 4px 0 4px 14px; color: var(--muted); font-size: 15px; }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
mjx-container[display="true"] {{ margin: 0 !important; }}
@media (max-width: 640px) {{ body {{ font-size: 16px; }} nav.toc ol {{ columns: 1; }} h2 {{ font-size: 23px; }} th, td {{ padding: 5px 8px; }} }}
</style>
<script>
window.MathJax = {{ tex: {{ macros: {{ R: "\\\\mathbb{{R}}", Exp: "\\\\operatorname{{Exp}}", Log: "\\\\operatorname{{Log}}",
  skw: ["[#1]_{{\\\\times}}", 1], bm: ["\\\\boldsymbol{{#1}}", 1] }}, inlineMath: [["$", "$"]], displayMath: [["\\\\[", "\\\\]"]] }},
  svg: {{ fontCache: "global" }}, options: {{ enableMenu: false }} }};
</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg-full.min.js"></script>
<div class="page">
<header class="paper">
  <div class="kicker">Research paper · Mars entry, descent and landing</div>
  <h1>{inline(title)}</h1>
  <div class="byline">{inline(author)} · {date}</div>
  <section class="abstract"><h4>Abstract</h4><p>{inline(abstract.strip())}</p></section>
  <nav class="toc" aria-label="Contents"><ol>{tochtml}</ol></nav>
</header>
<article class="col">
{chr(10).join(blocks)}
<h2 id="references">References</h2>
<ol class="refs">{refs}</ol>
</article>
</div>
"""
page = page.replace('<article class="col">', '<article>')  # text keeps the reading measure; figures/tables run wide
open(OUT, "w").write(page)
print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.2f} MB", "figures", fig_c, "tables", tab_c, "equations", eq_c)
