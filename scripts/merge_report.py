#!/usr/bin/env python3
"""Merge Template 07 cover + report body into the final deliverable PDF."""
from pypdf import PdfReader, PdfWriter

A4_W, A4_H = 595.28, 841.89

def normalize_page_to_a4(page):
    box = page.mediabox
    w, h = float(box.width), float(box.height)
    if abs(w - A4_W) > 0.1 or abs(h - A4_H) > 0.1:
        page.scale_to(A4_W, A4_H)
    return page

ASSETS = '/home/z/my-project/scripts/report_assets'
OUT = '/home/z/my-project/download/perp_mm_v0.7_production_readiness.pdf'

writer = PdfWriter()
cover_page = PdfReader(f'{ASSETS}/cover.pdf').pages[0]
writer.add_page(normalize_page_to_a4(cover_page))
for page in PdfReader(f'{ASSETS}/body.pdf').pages:
    writer.add_page(normalize_page_to_a4(page))
writer.add_metadata({
    '/Title': 'perp-mm v0.7 Production Readiness and Path to Profitability',
    '/Author': 'Z.ai',
    '/Creator': 'Z.ai',
    '/Subject': 'Production-readiness gap analysis, fee-tier sensitivity study and profitability diagnosis for the perp-mm RL market-making system',
})
with open(OUT, 'wb') as f:
    writer.write(f)
print('final pdf:', OUT, 'pages:', len(writer.pages))
