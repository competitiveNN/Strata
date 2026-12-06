#!/usr/bin/env python3
"""Generate the HTML documentation site from the Intel Arc deployment guide."""
import re
import html
from pathlib import Path

def md_to_html(md_text: str) -> str:
    """Basic markdown to HTML converter."""
    lines = md_text.split("\n")
    html_lines = []
    in_code = False
    in_list = False
    code_lang = ""

    for line in lines:
        # Code blocks
        if line.strip().startswith("```"):
            if in_code:
                html_lines.append("</code></pre>")
                in_code = False
            else:
                lang = line.strip()[3:].strip()
                html_lines.append(f'<pre><code class="language-{lang}">')
                in_code = True
            continue

        if in_code:
            html_lines.append(html.escape(line))
            continue

        # Headers
        if line.startswith("# "):
            html_lines.append(f"<h1>{html.escape(line[2:])}</h1>")
            continue
        if line.startswith("## "):
            html_lines.append(f"<h2>{html.escape(line[3:])}</h2>")
            continue
        if line.startswith("### "):
            html_lines.append(f"<h3>{html.escape(line[4:])}</h3>")
            continue

        # Horizontal rule
        if line.strip() == "---":
            html_lines.append("<hr>")
            continue

        # List items
        if line.strip().startswith("- "):
            if not in_list:
                html_lines.append("<ul>")
                in_list = True
            content = line.strip()[2:]
            # Bold
            content = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", content)
            # Inline code
            content = re.sub(r"`(.+?)`", r"<code>\1</code>", content)
            html_lines.append(f"<li>{content}</li>")
            continue
        else:
            if in_list:
                html_lines.append("</ul>")
                in_list = False

        # Empty line
        if not line.strip():
            html_lines.append("<br>")
            continue

        # Paragraph with inline formatting
        content = html.escape(line)
        content = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", content)
        content = re.sub(r"`(.+?)`", r"<code>\1</code>", content)
        html_lines.append(f"<p>{content}</p>")

    if in_list:
        html_lines.append("</ul>")
    if in_code:
        html_lines.append("</code></pre>")

    return "\n".join(html_lines)

def main():
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "docs"
    out_dir.mkdir(exist_ok=True)

    candidates = [root / "docs" / "INTEL_ARC.md", root / "INTEL_B580_DEPLOYMENT.md"]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise SystemExit(f"[docs] no source doc found (looked for {[str(p) for p in candidates]})")

    md_text = src.read_text()
    body = md_to_html(md_text)

    html_page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Strata Intel Arc B580 Deployment Guide</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.6; color: #333; }}
h1 {{ color: #1a1a2e; border-bottom: 2px solid #16213e; padding-bottom: 10px; }}
h2 {{ color: #16213e; margin-top: 30px; }}
h3 {{ color: #0f3460; }}
code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
pre {{ background: #1e1e1e; color: #d4d4d4; padding: 15px; border-radius: 5px; overflow-x: auto; }}
pre code {{ background: none; padding: 0; color: inherit; }}
ul {{ padding-left: 20px; }}
li {{ margin: 5px 0; }}
hr {{ border: none; border-top: 1px solid #ddd; margin: 30px 0; }}
strong {{ color: #1a1a2e; }}
</style>
</head>
<body>
{body}
<footer style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #666; font-size: 0.8em;">
Generated from docs/INTEL_ARC.md
</footer>
</body>
</html>"""

    out_path = out_dir / "index.html"
    out_path.write_text(html_page)
    print(f"[docs] Generated documentation site: {out_path}")
    print(f"[docs] Open in browser: file://{out_path.resolve()}")

if __name__ == "__main__":
    main()
