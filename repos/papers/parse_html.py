#!/usr/bin/env python3
"""Convert arXiv LaTeXML HTML to plain text, keeping math as LaTeX alttext."""
import sys, re
from html import unescape

def convert(path, out):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        html = f.read()

    # Replace <math ...> elements with their alttext (LaTeX)
    def math_repl(m):
        tag = m.group(0)
        alt = re.search(r'alttext="([^"]*)"', tag)
        if alt:
            return ' $' + unescape(alt.group(1)) + '$ '
        return ' [MATH] '
    # math elements can be long; use non-greedy dotall
    html = re.sub(r'<math\b[^>]*alttext="[^"]*".*?</math>', math_repl, html, flags=re.S)
    html = re.sub(r'<math\b.*?</math>', ' [MATH] ', html, flags=re.S)

    # Drop scripts/styles/head
    html = re.sub(r'<(script|style|head)\b.*?</\1>', ' ', html, flags=re.S|re.I)

    # Tables: keep cell separators
    html = re.sub(r'</t[dh]>', ' | ', html, flags=re.I)
    html = re.sub(r'</tr>', '\n', html, flags=re.I)
    # Display math blocks
    html = re.sub(r'<div[^>]*class="[^"]*ltx_equation[^"]*"[^>]*>', '\n\n[EQUATION BLOCK] ', html, flags=re.I)
    # Paragraph/section breaks
    html = re.sub(r'<(h[1-6]|p|div|li|figcaption|table|section)\b', r'\n<\1', html, flags=re.I)
    html = re.sub(r'<br\s*/?>', '\n', html, flags=re.I)
    # Strip all remaining tags
    text = re.sub(r'<[^>]+>', '', html)
    text = unescape(text)
    # Collapse whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n[ \t]+', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"{out}: {len(text)} chars")

if __name__ == '__main__':
    convert(sys.argv[1], sys.argv[2])
