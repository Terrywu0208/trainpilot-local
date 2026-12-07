"""Render the final Markdown report to printable HTML."""
from pathlib import Path
import re
import sys
import markdown

root = Path(__file__).resolve().parents[1]
source_path = root / (sys.argv[1] if len(sys.argv) > 1 else 'submission/final/REPORT.md')
source = source_path.read_text(encoding='utf-8')
diagram = '''<div class="architecture">
<div>User request → Intake (nano) → Planner (mini) → Coder (mini) → Preflight (code)</div>
<div>↓</div><div>Approval → Executor → Monitor and logs → Verifier (code)</div>
<div>↓ on failure</div><div>Critic (mini) → Repair router (code) → Planner (up to 3 launches)</div>
<div>↓ on success or stop</div><div>Final reporter (nano) → User</div></div>'''
source = re.sub(r'```mermaid\s*.*?```', lambda _: diagram, source, flags=re.S)
source = re.sub(r'(?m)^(?![-*] |\d+\. )(.*\S)\n(?=- |\d+\. )', r'\1\n\n', source)
body = markdown.markdown(source, extensions=['tables', 'fenced_code'])
html = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<style>@page{size:letter;margin:0.65in}body{font:9.5pt/1.35 Arial,sans-serif;color:#181818}
h1{font-size:19pt}h2{font-size:14pt;border-bottom:1px solid #bbb;padding-bottom:4px}
h3{font-size:11pt}h2,h3{break-after:avoid}table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:10px 0;break-inside:avoid}
th,td{border:1px solid #bbb;padding:5px;text-align:left;vertical-align:top}
th{background:#eee}tr,pre,.architecture{break-inside:avoid}code{font-size:8pt}
pre{white-space:pre-wrap}blockquote{border-left:3px solid #aaa;padding-left:12px}
.architecture{text-align:center;border:1px solid #777;padding:12px;line-height:1.8;break-after:avoid}
a{color:#174f87;overflow-wrap:anywhere}</style></head><body>''' + body + '</body></html>'
source_path.with_suffix('.html').write_text(html, encoding='utf-8')
