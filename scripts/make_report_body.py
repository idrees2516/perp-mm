#!/usr/bin/env python3
"""perp-mm v0.7 — Production Readiness & the Path to Profitability (body PDF).
Report route: ReportLab, Template 07 Crystal Blue palette, TOC + multiBuild."""
import os, sys, hashlib

PDF_SKILL_DIR = "/home/z/my-project/skills/pdf"
sys.path.insert(0, os.path.join(PDF_SKILL_DIR, "scripts"))

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
                                Table, TableStyle, Image, KeepTogether, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

# ---------------- fonts ----------------
FONT_DIR = '/usr/share/fonts'
pdfmetrics.registerFont(TTFont('NotoSerifSC', f'{FONT_DIR}/truetype/noto-serif-sc/NotoSerifSC-Regular.ttf'))
pdfmetrics.registerFont(TTFont('NotoSerifSC-Bold', f'{FONT_DIR}/truetype/noto-serif-sc/NotoSerifSC-Bold.ttf'))
pdfmetrics.registerFont(TTFont('Noto Sans SC', f'{FONT_DIR}/truetype/chinese/NotoSansSC-Regular.ttf'))
pdfmetrics.registerFont(TTFont('Noto Sans SC Bold', f'{FONT_DIR}/truetype/chinese/NotoSansSC-Bold.ttf'))
pdfmetrics.registerFont(TTFont('FreeSerif', f'{FONT_DIR}/truetype/freefont/FreeSerif.ttf'))
pdfmetrics.registerFont(TTFont('FreeSerif-Bold', f'{FONT_DIR}/truetype/freefont/FreeSerifBold.ttf'))
pdfmetrics.registerFont(TTFont('FreeSerif-Italic', f'{FONT_DIR}/truetype/freefont/FreeSerifItalic.ttf'))
pdfmetrics.registerFont(TTFont('FreeSerif-BoldItalic', f'{FONT_DIR}/truetype/freefont/FreeSerifBoldItalic.ttf'))
pdfmetrics.registerFont(TTFont('DejaVuSans', f'{FONT_DIR}/truetype/dejavu/DejaVuSansMono.ttf'))
registerFontFamily('NotoSerifSC', normal='NotoSerifSC', bold='NotoSerifSC-Bold')
registerFontFamily('Noto Sans SC', normal='Noto Sans SC', bold='Noto Sans SC Bold')
registerFontFamily('FreeSerif', normal='FreeSerif', bold='FreeSerif-Bold',
                   italic='FreeSerif-Italic', boldItalic='FreeSerif-BoldItalic')
from pdf import install_font_fallback
install_font_fallback()

# ---------------- Template 07 Crystal Blue body palette ----------------
PAGE_BG      = colors.HexColor('#f5f8fc')
SECTION_BG   = colors.HexColor('#edf2f9')
CARD_BG      = colors.HexColor('#e4ecf5')
TABLE_STRIPE = colors.HexColor('#eef3fa')
HEADER_FILL  = colors.HexColor('#1a4a7a')
BORDER       = colors.HexColor('#c0d0e2')
ACCENT       = colors.HexColor('#2d7ab3')
TEXT_PRIMARY = colors.HexColor('#142840')
TEXT_MUTED   = colors.HexColor('#5a7a96')
POS = colors.HexColor('#2d7ab3')
NEG = colors.HexColor('#a85a5a')

MARGIN = 0.9 * inch
PAGE_W, PAGE_H = A4
AVAIL_W = PAGE_W - 2 * MARGIN
AVAIL_H = PAGE_H - 2 * MARGIN

# ---------------- styles ----------------
S = {}
S['body'] = ParagraphStyle('body', fontName='FreeSerif', fontSize=10.3, leading=15.5,
                           alignment=TA_JUSTIFY, textColor=TEXT_PRIMARY, spaceAfter=8)
S['h1'] = ParagraphStyle('h1', fontName='FreeSerif', fontSize=17.5, leading=22,
                         textColor=HEADER_FILL, spaceBefore=16, spaceAfter=8)
S['h2'] = ParagraphStyle('h2', fontName='FreeSerif', fontSize=13, leading=17,
                         textColor=TEXT_PRIMARY, spaceBefore=12, spaceAfter=6)
S['h3'] = ParagraphStyle('h3', fontName='FreeSerif', fontSize=11, leading=15,
                         textColor=TEXT_PRIMARY, spaceBefore=9, spaceAfter=5)
S['caption'] = ParagraphStyle('caption', fontName='FreeSerif', fontSize=8.5, leading=12,
                              alignment=TA_CENTER, textColor=TEXT_MUTED, spaceBefore=3, spaceAfter=6)
S['th'] = ParagraphStyle('th', fontName='FreeSerif', fontSize=9, leading=12,
                         alignment=TA_CENTER, textColor=colors.white)
S['td'] = ParagraphStyle('td', fontName='FreeSerif', fontSize=9, leading=12,
                         alignment=TA_LEFT, textColor=TEXT_PRIMARY)
S['tdc'] = ParagraphStyle('tdc', parent=S['td'], alignment=TA_CENTER)
S['quote'] = ParagraphStyle('quote', fontName='FreeSerif-Italic', fontSize=10.5, leading=16,
                            leftIndent=24, textColor=TEXT_MUTED, spaceBefore=6, spaceAfter=10,
                            borderColor=ACCENT, borderWidth=0, borderPadding=0)
S['stat'] = ParagraphStyle('stat', fontName='FreeSerif', fontSize=17, leading=20,
                           textColor=ACCENT, alignment=TA_CENTER)
S['statlbl'] = ParagraphStyle('statlbl', fontName='FreeSerif', fontSize=8, leading=11,
                              textColor=TEXT_MUTED, alignment=TA_CENTER)
S['toc_title'] = ParagraphStyle('toc_title', fontName='FreeSerif', fontSize=17, leading=22,
                                textColor=HEADER_FILL, spaceAfter=12)

# ---------------- doc template with TOC ----------------
class TocDocTemplate(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if hasattr(flowable, 'bookmark_name'):
            level = getattr(flowable, 'bookmark_level', 0)
            text = getattr(flowable, 'bookmark_text', '')
            key = getattr(flowable, 'bookmark_key', '')
            self.notify('TOCEntry', (level, text, self.page, key))

def heading(text, style, level=0):
    key = 'h_%s' % hashlib.md5(text.encode()).hexdigest()[:8]
    p = Paragraph('<a name="%s"/><b>%s</b>' % (key, text), style)
    p.bookmark_name = key
    p.bookmark_level = level
    p.bookmark_text = text
    p.bookmark_key = key
    return p

H1_THRESHOLD = AVAIL_H * 0.25

def h1(story, text):
    story.append(CondPageBreak(H1_THRESHOLD))
    story.append(heading(text, S['h1'], 0))

def h2(story, text):
    story.append(CondPageBreak(AVAIL_H * 0.12))
    story.append(heading(text, S['h2'], 1))

def body(story, text):
    story.append(Paragraph(text, S['body']))

def fit_image(path, max_w, max_h):
    im = PILImage.open(path)
    ow, oh = im.size
    r = min(max_w / ow if ow > max_w else 1.0, max_h / oh if oh > max_h else 1.0)
    return Image(path, width=ow * r, height=oh * r)

def chart(story, path, caption):
    story.append(Spacer(1, 14))
    story.append(fit_image(path, AVAIL_W, A4[1] * 0.33))
    story.append(Paragraph(caption, S['caption']))
    story.append(Spacer(1, 10))

def make_table(header, rows, ratios, aligns=None, fontsize=9, header_fs=9):
    """header: list[str]; rows: list[list[str]]; ratios sum to 1.0."""
    th = ParagraphStyle('thx', parent=S['th'], fontSize=header_fs)
    col_w = [r * AVAIL_W for r in ratios]
    data = [[Paragraph('<b>%s</b>' % h, th) for h in header]]
    for row in rows:
        cells = []
        for j, c in enumerate(row):
            st = ParagraphStyle('tdx%d' % j, parent=S['td'], fontSize=fontsize,
                                alignment=TA_CENTER if (aligns and aligns[j] == 'c') else TA_LEFT)
            cells.append(Paragraph(str(c), st))
        data.append(cells)
    t = Table(data, colWidths=col_w, hAlign='CENTER', repeatRows=1)
    style = [
        ('BACKGROUND', (0, 0), (-1, 0), HEADER_FILL),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]
    for i in range(1, len(data)):
        style.append(('BACKGROUND', (0, i), (-1, i), colors.white if i % 2 == 1 else TABLE_STRIPE))
    t.setStyle(TableStyle(style))
    return t

def table_block(story, title, header, rows, ratios, caption=None, aligns=None, fontsize=9):
    story.append(Spacer(1, 10))
    t = make_table(header, rows, ratios, aligns, fontsize)
    if len(rows) <= 12:
        story.append(KeepTogether([Paragraph('<b>%s</b>' % title, S['h3']), t]))
    else:
        story.append(Paragraph('<b>%s</b>' % title, S['h3']))
        story.append(t)
    if caption:
        story.append(Paragraph(caption, S['caption']))
    story.append(Spacer(1, 8))

def callout_row(story, items):
    """items: list of (big_stat, label). Renders as a row of stat boxes."""
    n = len(items)
    box_w = (AVAIL_W - (n - 1) * 10) / n
    cells = []
    for stat, lbl in items:
        inner = Table([[Paragraph('<b>%s</b>' % stat, S['stat'])],
                       [Paragraph(lbl, S['statlbl'])]], colWidths=[box_w - 8])
        inner.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), CARD_BG),
            ('BOX', (0, 0), (-1, -1), 0.8, ACCENT),
            ('TOPPADDING', (0, 0), (-1, 0), 7),
            ('BOTTOMPADDING', (0, 1), (-1, 1), 7),
            ('TOPPADDING', (0, 1), (-1, 1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 2),
        ]))
        cells.append(inner)
    row = Table([cells], colWidths=[box_w] * n, hAlign='CENTER')
    row.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.append(Spacer(1, 8))
    story.append(KeepTogether(row))
    story.append(Spacer(1, 10))

# ================= document =================
OUT = '/home/z/my-project/scripts/report_assets/body.pdf'
doc = TocDocTemplate(OUT, pagesize=A4,
                     leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
                     title='perp-mm v0.7 Production Readiness and Path to Profitability',
                     author='Z.ai', creator='Z.ai',
                     subject='Production-readiness gap analysis and profitability diagnosis for the perp-mm RL market-making system')

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(MARGIN, 0.62 * inch, PAGE_W - MARGIN, 0.62 * inch)
    canvas.setFont('FreeSerif', 7.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(MARGIN, 0.44 * inch, 'perp-mm v0.7 - Production Readiness & the Path to Profitability')
    canvas.drawRightString(PAGE_W - MARGIN, 0.44 * inch, str(canvas.getPageNumber()))
    canvas.restoreState()

story = []

# ---- TOC ----
story.append(Paragraph('<b>Table of Contents</b>', S['toc_title']))
toc = TableOfContents()
toc.levelStyles = [
    ParagraphStyle('TOC1', fontName='FreeSerif', fontSize=11, leading=16, leftIndent=16,
                   textColor=TEXT_PRIMARY),
    ParagraphStyle('TOC2', fontName='FreeSerif', fontSize=9.5, leading=14, leftIndent=34,
                   textColor=TEXT_MUTED),
]
story.append(toc)
story.append(PageBreak())

# ================= 1. Executive summary =================
h1(story, '1. Executive Summary')
body(story, 'This report answers two questions the desk asked after the v0.7 sweep: what does it take to make '
     'perp-mm production-ready, and why is the system not yet consistently profitable. The answers are grounded '
     'in fresh data: a 39.5-minute rolling capture across Gate, Kraken, Bitget, OKX, Coinbase and Deribit '
     '(46 tapes, 16,206 Gate BTC trades alone), a full RL regrade of every pair at the desk fee tier of 1.5 bps '
     'maker, and a new fee-tier sensitivity study that re-prices the same held-out trade sequences at six maker '
     'fee tiers, from the desk rate down to a -0.5 bps rebate tier.')
body(story, 'Three findings drive everything else. First, the largest PnL lever is not fees but ladder geometry: '
     'moving each pair from the uniform desk 2-sigma quote distance to its own best distance improves the whole '
     'book from -15,009 USD to -4,180 USD on identical fills, at the same fee tier. Second, the fee tier is a '
     'real but secondary lever: at a 0.5 bps maker tier the book reaches -1,905 USD, and only at a rebate tier '
     'does the aggregate turn positive (+1,432 USD); 15 of 43 pairs are profitable at the desk tier, 19 at 0.5 bps '
     'or lower. Third, the system already contains its own protection: the profitability gate blocked every major '
     'this window (0 TRADE_LIVE, 22 WATCH, 21 PASS), so the simulated losses are research losses, not live ones.')
body(story, 'On production readiness, the system is a strong research platform with real exchange connectivity '
     'for market data, a rigorous per-trade ledger, RL training pipelines, and a full web terminal - but it has '
     'no live order gateway, no authenticated order entry, no reconciliation loop, and no kill-switch '
     'infrastructure. Section 6 details the feature gap across nine layers with priorities; Section 7 lays out a '
     'four-phase rollout (paper gateway, canary, scale, production) with concrete acceptance criteria. The '
     'recommended immediate moves are at the end of Section 8: negotiate a 0.5 bps-or-better maker tier where '
     'volume justifies it, deploy per-pair d0 from the ladder sweep, restrict live quoting to gate-passing '
     'pairs, and build the order gateway with pre-trade risk before any live capital.')
callout_row(story, [
    ('-15.0k to -4.2k USD', 'whole-book PnL from per-pair ladder geometry alone (same fee tier, same fills)'),
    ('15 to 19 of 43', 'pairs profitable as the maker fee tier drops from 1.5 to 0.5 bps or lower'),
    ('1 pair flips LIVE', 'coinbase AVAX earns TRADE_LIVE when regraded at the 0.5 bps tier'),
])

# ================= 2. Where the system stands =================
h1(story, '2. Where the System Stands (v0.7)')
body(story, 'perp-mm is a Rust research and paper-trading system for market making, with a Next.js web terminal. '
     'It spans twelve crates: an engine with a risk-gated quoting core, an order-book simulator, options and '
     'perp analytics, a volatility layer, the Laya System-1 supervision heads, the RL layer (PPO+, SAC, '
     'Laya-guided PPO+), a TAPS hindsight-labeling pipeline, and an exchange-connectivity layer (xconn) with '
     'public REST clients for Gate, Kraken, OKX, Bitget, Coinbase, Deribit, Hyperliquid, Binance, Bybit and '
     'others. The web terminal exposes eleven tabs - terminal, live exchanges, option chain, vol surface, '
     'greeks and hedging, RFQ and margin, strategy, Laya System-1, RL tuner, performance analytics, and a '
     'micro-risk PnL view.')
body(story, 'The research loop is now complete and repeatable. A capture script pulls normalized trade tapes '
     'from five venues in resumable chunks (the 30-plus-minute rolling window is accumulated across calls with '
     'on-disk state, side conventions empirically verified per venue). Every tape is then graded by the pairs '
     'study: hindsight-PnL supervision trains the Laya heads, three RL policies train on the first 65 percent '
     'of the tape, and every policy is graded once, deterministically, on the held-out tail with real per-trade '
     'fees, edge, and 1s/5s/60s markouts in a performance ledger. A pair only earns TRADE_LIVE when supervision '
     'is profitable out-of-sample (head net at least +1.0 bps), the best RL policy makes money on its own '
     'held-out tape (PnL positive, Sharpe per hour above 0.25, at least 100 fills). This session added the '
     'fee-tier dimension: every grade now carries an exact re-pricing at 1.0, 0.5, 0.25 and 0.0 bps maker, and '
     'a per-pair break-even fee and flip tier.')
body(story, 'What does not exist yet is anything that touches a real order book. The "live" legs are live '
     'market data plus simulated fills: the Deribit session quotes around the real book and ledgered every paper '
     'fill, but no authenticated order has ever been sent. That is the correct state for a research system and '
     'the wrong state for production - the rest of this report is about closing that distance safely.')
table_block(story, 'Component inventory: what exists today',
    ['Layer', 'Status', 'What it does today'],
    [
        ['Market data (xconn)', 'Live, public REST', 'Venue book/ticker/trade pulls for 10+ venues; normalized tapes; capture pipeline with resumable rolling window'],
        ['Tape research', 'Strong', 'Pairs profitability grading, ladder x fee-tier sweeps, hindsight supervision, power-suite stress studies'],
        ['RL training', 'Working', 'PPO+, SAC (2x budget), Laya-guided PPO+ per pair; deterministic held-out grading; per-trade ledgers'],
        ['Paper trading', 'Working', 'Deribit live-book paper session with full ledger: price, fee, edge, 1s/5s/60s markouts per fill'],
        ['Web terminal', 'Working', '11 tabs, in-browser tape replay, fee-tier matrix UI, live venue polls'],
        ['Order gateway', 'Missing', 'No authenticated order entry, no order state machine, no cancels/replace, no reconciliation'],
        ['Risk infrastructure', 'Partial', 'Engine-level gates (inventory, margin, risk-gated asks); no global kill switch, no pre-trade fat-finger checks, no drawdown governor'],
        ['Ops and monitoring', 'Missing', 'No alerting, no on-call runbooks, no deployment automation, no secrets management'],
    ],
    [0.20, 0.14, 0.66],
    caption='The v0.7 stack: research-complete, execution-empty. Section 6 details the gaps.')

# ================= 3. Honest diagnosis =================
h1(story, '3. The Honest Profitability Diagnosis')
body(story, 'The desk reports the system as "not profitable and always losing money". The data says something '
     'more precise and more useful: the naive policies lose money on the majors in choppy windows, the losses '
     'decompose into three identifiable drags, the gate has so far kept those losses out of any live deployment, '
     'and a small set of pairs - new OKX listings above all - are consistently profitable on held-out data '
     'across windows. The aggregate numbers for this window: the neutral 2-sigma ladder across all 43 graded '
     'pairs loses 15,009 USD at the desk fee tier, and still loses 12,616 USD at a zero maker fee. That second '
     'number is the diagnosis: even with zero fees, quoting the whole book at the uniform desk distance does not '
     'pay in this regime.')
body(story, 'Drag one is adverse selection. At tight quote distances the fills are toxic: the 1s markout at '
     'd0 of 0.75 sigma is negative on the fee-dominated majors, and break-even maker fees at that distance are '
     'only 0.07 to 0.36 bps on coinbase BTC/ETH and Deribit ETH-PERP. The sweep answer is unambiguous - on '
     'every fee-dominated major this window, widening wins and tightening loses at every fee tier, including '
     'the rebate tier. Tightening the ladder is not a fee problem; it is a toxicity problem.')
body(story, 'Drag two is inventory risk in trends. The largest single-pair losses on the long Coinbase tapes '
     '(BCH -791 USD, AVAX -778 USD on Kraken, LTC -679 USD) come from the ladder accumulating inventory against '
     'a move and being marked to mid at the end of the eval window. The gamma-inventory skew and the quadratic '
     'inventory penalty in the RL reward mitigate this but do not eliminate it; a production system needs hard '
     'position caps and an active unwind path, which the engine gates partially provide.')
body(story, 'Drag three is fees on the majors, and it is the smallest of the three. Exact re-pricing of the '
     'same fills shows the whole book at desk distance improves by about 800 USD per 0.25 bps of maker fee '
     'reduction - real money, but small against the 10,800 USD that geometry recovers.')
body(story, 'What actually earns money is consistent across the two windows studied so far. New OKX listings: '
     'XANT +527 USD held-out this window (head +23.9 bps, Sharpe 4.32), AERO +231 (head +13.1), XPDD +219 '
     '(head +6.4; it was the single TRADE_LIVE pair last window at +669). Mid-cap venue pairs: gate ADA +571 '
     'this window (Sharpe 4.81), gate XRP and LINK positive both windows. Bitget BTC/ETH positive in both '
     'windows. The pattern: fresh listings with wide spreads and undeveloped flow, and selected mid-caps, pay '
     'the desk; mature majors with 1-2 bps spreads do not, at any fee tier this study tested.')
chart(story, '/home/z/my-project/scripts/report_assets/chart_pairs.png',
      'Figure 1: Best-policy held-out PnL by pair, desk fee tier, 39.5-minute window. '
      'New OKX listings and gate mid-caps dominate the positive tail; majors cluster negative.')
story.append(Paragraph('The gate is the reason "always losing money" is not yet a live reality: in this window '
    'it blocked every major (0 TRADE_LIVE, 22 WATCH, 21 PASS, 1 PASS_THIN, 2 SKIP_THIN). A pair only trades '
    'live when supervision is profitable out-of-sample AND the best RL policy is profitable with real fees, '
    'positive Sharpe and at least 100 fills on tape it never trained on. The correct reading of the negative '
    'aggregate is therefore: the research system correctly measures that the naive book loses money, and '
    'refuses to trade it.', S['quote']))

# ================= 4. Levers =================
h1(story, '4. The Path to Profitability: Levers, Quantified')
h2(story, '4.1 Lever one - ladder geometry (free, largest)')
body(story, 'Per-pair d0 selection from the ladder sweep moves the whole book from -15,009 USD to -4,180 USD '
     'at the desk fee tier, on identical fill sequences. This costs nothing but measurement: the sweep already '
     'runs per capture (43 pairs x 6 tiers x 8 distances in 2.5 seconds), and the UI exposes the best d0 per '
     'pair per tier. Production action: retire the uniform 2-sigma default; quote each pair at its measured '
     'best distance, refreshed per capture, and let the RL multipliers ride on top of that base.')
h2(story, '4.2 Lever two - the fee tier (real, negotiable)')
body(story, 'At the best-d0 ladder, the book goes -4,180 USD at 1.5 bps, -1,905 at 0.5 bps, -586 at zero maker, '
     'and +1,432 at a -0.5 bps rebate. Pairs profitable: 15 of 43 at the desk tier, 17 at 1.0 bps, 19 at 0.5 '
     'bps and below. The retrained 0.5 bps regrade produced the first fee-driven TRADE_LIVE flip: coinbase AVAX '
     '(head +2.5 bps, PPO+ +178.6 USD, Sharpe 0.31, 139 fills) - the cheaper fee let the policy quote tighter, '
     'crossing the 100-fill activity bar. Negotiation guidance is in Section 5.')
h2(story, '4.3 Lever three - pair and venue selection (already built)')
body(story, 'The gate already restricts live quoting to pairs that earn it. The consistent winners across '
     'windows are OKX new listings (first 14 days), gate mid-caps, and Bitget BTC/ETH. The consistent losers '
     'are mature majors on Kraken and Gate in choppy windows. Production action: keep the gate, add the '
     'new-listing detector to the deployment loop so fresh OKX listings enter grading automatically, and add '
     'a per-pair retirement rule (two consecutive PASS windows removes a pair from the live set).')
h2(story, '4.4 Lever four - the RL overlay')
body(story, 'The RL layer earns its keep on the pairs worth quoting: on the positive tail this window the best '
     'RL policy beats the neutral ladder on 9 of 10 pairs (for example coinbase DOT +306 vs neutral -154; gate '
     'ADA +571 vs +438 neutral; bitget BTC +93 vs +63). It does not rescue the majors - no policy family '
     'made kraken or gate majors net positive this window. Treat the RL overlay as an execution tuner on '
     'winning pairs, not a rescue machine for losing ones.')
callout_row(story, [
    ('+10,829 USD', 'recovered by per-pair d0 geometry at the desk fee tier (identical fills)'),
    ('+2,275 USD', 'additional from 1.5 to 0.5 bps maker on the best-d0 book'),
    ('9 of 10', 'positive-tail pairs where the best RL policy beats the neutral ladder'),
])

# ================= 5. Fee-tier study =================
h1(story, '5. The Fee-Tier Study: Lower Fee Tiers for Pairs and Assets')
body(story, 'The desk asked to lower the fee tier for pairs and assets. The study re-prices every held-out '
     'trade sequence at six maker tiers - 1.5 bps (the desk assumption), 1.0, 0.5, 0.25, 0.0 and -0.5 bps - '
     'grounded in public 2026 venue schedules: Kraken Pro tops out at 0.00 percent maker, OKX VIP pays maker '
     'rebates at high 30-day volume (for example -0.0050 percent at 125M USD), Gate and Bitget run VIP tiers '
     'down from a 0.10 percent base. Because fills never depend on the fee, each (tier, distance) cell is the '
     'same fill sequence re-priced exactly - the identities used are PnL(f) = PnL(t) - (f - t)/10,000 x '
     'notional and head-net-bps(f) = head-net-bps + 2(t - f), not approximations.')
table_block(story, 'The whole book per fee tier (43 pairs, neutral ladder, held-out tails)',
    ['Maker fee tier', 'Best-d0 PnL total', 'Desk 2-sigma total', 'Pairs profitable', 'Tighten wins (PnL)'],
    [
        ['+1.50 bps (desk)', '-4,180 USD', '-15,009 USD', '15 / 43', '12 / 43'],
        ['+1.00 bps', '-3,068 USD', '-14,211 USD', '17 / 43', '14 / 43'],
        ['+0.50 bps', '-1,905 USD', '-13,414 USD', '19 / 43', '16 / 43'],
        ['+0.25 bps', '-1,281 USD', '-13,015 USD', '19 / 43', '18 / 43'],
        ['0.00 bps (zero-maker)', '-586 USD', '-12,616 USD', '19 / 43', '20 / 43'],
        ['-0.50 bps (rebate)', '+1,432 USD', '-11,818 USD', '20 / 43', '25 / 43'],
    ],
    [0.24, 0.20, 0.20, 0.18, 0.18],
    aligns=['l', 'c', 'c', 'c', 'c'],
    caption='Fees are linear in the tier; the geometry gap (column 2 vs 3) is not. Chart 2 shows the same data.')
chart(story, '/home/z/my-project/scripts/report_assets/chart_tiers.png',
      'Figure 2: Aggregate held-out PnL per fee tier - best-d0 ladder vs the uniform desk 2-sigma ladder.')
h2(story, '5.1 Per-pair answers: what each pair needs')
body(story, 'The sweep produces a per-pair break-even maker fee and a tier-needed-to-profit number. At the '
     'tightened distance of 0.75 sigma, break-even fees on the fee-dominated majors are: coinbase ETH 0.36 bps, '
     'coinbase BTC 0.07 bps, Deribit ETH-PERP 0.22 bps - meaning even a zero-maker tier leaves a tightened '
     'coinbase BTC quote roughly at break-even. At the desk 2-sigma distance the break-evens are higher '
     '(1.45, 0.59 and 1.02 bps respectively) but the markout still makes widening the better choice this '
     'window. Fifteen pairs are profitable at the desk tier with their best distance, led by XANT (+1,534 '
     'neutral best-d0), bitget BTC (+547), AERO (+460), gate ADA (+438) and XPDD (+433); coinbase BTC/ETH need '
     'a 1.0 bps tier to flip, Deribit ETH-PERP and gate BTC need 0.5 bps, coinbase XRP only flips at rebate, '
     'and 22 pairs do not flip even at rebate - they are unquotable in this regime regardless of fees.')
h2(story, '5.2 Negotiation guidance')
body(story, 'The numbers say: do not buy a lower tier to save the majors - at 0.5 bps only four additional '
     'pairs become quotable and the majors stay negative. Buy a lower tier where it unlocks volume you already '
     'want: the gate mid-caps and Bitget books, where positive edge survives 0.5 bps comfortably and fee '
     'savings scale with the flow you are already capturing. Priorities: (1) Gate VIP / market-maker program '
     'for the mid-cap set - the winners list is Gate-heavy; (2) Bitget maker tier for BTC/ETH, positive in '
     'both windows; (3) an OKX market-maker agreement - the new-listing edge is real and OKX VIP schedules '
     'reach rebate territory at volume; (4) Kraken and Coinbase only if the desk later runs tight-quoting '
     'strategies there, since their majors need sub-0.5 bps to matter. Every tier discussion should be '
     'anchored on the per-pair break-even table the sweep now produces per capture.')

# ================= 6. Production gap =================
h1(story, '6. Production-Readiness Gap Analysis')
body(story, 'This section is the feature guidance the desk asked for: what has to be built, hardened or bought '
     'before real orders flow, layer by layer, with priorities. P0 means blocks any live deployment; P1 means '
     'needed before scaling beyond canary; P2 means needed for durable 24/7 operation. Effort is a rough '
     'engineering estimate for one strong engineer (S = short, under a week; M = medium, one to three weeks; '
     'L = large, over a month).')
h2(story, '6.1 Execution and connectivity')
body(story, 'The system currently reads markets well but cannot trade them. A production market maker lives '
     'and dies on the order path: authenticated WebSocket order entry with idempotent client order IDs, '
     'cancel/replace with local state that survives reconnects, partial-fill handling, and a rate-limit '
     'governor per venue that never trips a ban. Feeds need heartbeat and sequence-gap detection with '
     'automatic resnapshot; a stale book must fail safe (pull quotes) rather than quote blind. Latency must be '
     'measured end-to-end (tick-to-quote, quote-to-ack) because the replay fill model assumes instant fills - '
     'the live fill ratio will be lower and must be calibrated per venue.')
table_block(story, 'Execution gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Authenticated order entry (REST + WS) per venue, start Gate + OKX', 'P0', 'L', 'Client order IDs, idempotent retry, ack/reject handling'],
        ['Order state machine + cancel/replace with local reconciliation', 'P0', 'M', 'Every transition journaled; survives restart'],
        ['Market-data fail-safe: staleness, sequence gap, resnapshot, quote pull', 'P0', 'M', 'Hard timeout: no book update for N seconds = cancel all'],
        ['Rate-limit governor per venue (orders, cancels, weight budgets)', 'P0', 'S', 'Token bucket per endpoint; shed to cancels first'],
        ['Latency measurement: tick-to-quote, quote-to-ack, fill lag', 'P1', 'S', 'Feeds the slippage model (6.5)'],
        ['Clock sync (NTP/PTP) + timestamping discipline', 'P1', 'S', 'Markout analytics are only as good as clocks'],
        ['Venue failover / multi-venue session manager', 'P2', 'M', 'Same pair on two venues; quote only the better book'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.2 Risk management')
body(story, 'The engine already carries per-level inventory gates and risk-gated asks, and the RL reward '
     'penalizes inventory quadratically. Production needs the risk layer above the strategy: global pre-trade '
     'checks (max order size, price collar vs mid - fat-finger, max position, max notional per pair and '
     'venue, loss limits per session), a kill switch that is both manual (one key, cancels everything, '
     'disables quoting) and automatic (drawdown, volatility spike, feed staleness, markout deterioration over '
     'a rolling window), and an auto-deleveraging path that trades out of inventory rather than freezing. The '
     'existing "self-recovering: desk trades out instead of halting" behavior is the right instinct - it needs '
     'hard limits around it and drills that prove it works under simulated exchange incidents.')
table_block(story, 'Risk gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Global kill switch (manual + automatic triggers)', 'P0', 'M', 'Cancel-all + quote-disable; drawdown, vol, staleness, markout triggers'],
        ['Pre-trade checks: size, price collar, position, notional, loss caps', 'P0', 'S', 'In the order path, fail-closed'],
        ['Hard inventory caps + active unwind path per pair', 'P0', 'S', 'Skew exists; needs hard caps and an executable unwind ladder'],
        ['Self-trade prevention and quote-to-trade ratio monitor', 'P1', 'S', 'Also a compliance requirement (6.8)'],
        ['Circuit breakers per venue (exchange outage playbook)', 'P1', 'M', 'Detect via order/ack anomalies; pull quotes, alert, journal'],
        ['Kill-switch drills (weekly, scripted, measured)', 'P1', 'S', 'A switch that was never drilled does not work'],
        ['Scenario stress harness on live positions (power-suite extension)', 'P2', 'M', 'Already exists for research; wire to live positions'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.3 State, persistence and recovery')
body(story, 'A market maker must be able to crash and come back knowing exactly what it owes and owns. That '
     'means an event-sourced journal of every order transition and fill, a write-ahead log for quoting state, '
     'crash recovery that resumes from journaled state and immediately reconciles against the exchange (open '
     'orders, positions, balances), and idempotent order operations so a retry after a timeout cannot double '
     'an order. The reconciliation loop should run continuously, not only at startup - drift between local '
     'state and exchange truth is the classic silent killer, and the ledger-everything discipline the system '
     'already has on the research side maps directly onto this.')
table_block(story, 'State and recovery gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Event-sourced order/fill journal (WAL)', 'P0', 'M', 'Replayable; the per-trade ledger design extends naturally'],
        ['Startup + continuous reconciliation vs exchange', 'P0', 'M', 'Open orders, positions, balances; alert on drift'],
        ['Idempotent order ops (client order IDs, exactly-once fills)', 'P0', 'S', 'Retries must be safe by construction'],
        ['Config management + policy version pinning', 'P1', 'S', 'Every live decision reproducible from config + journal'],
        ['Backup/restore drills for the trading host', 'P2', 'S', 'Cold standby host, credentials escrow'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.4 RL deployment safety')
body(story, 'The RL layer is the system\u2019s differentiator and its most dangerous component, because a policy '
     'that overfit a single window will happily lose money in the next one. The deployment path must be: '
     'shadow mode (policy drives quotes against the live book with zero risk, comparing predicted vs realized '
     'fills), then canary (one pair, minimum notional, hard caps), then scale as the gate keeps passing. '
     'Policies need versioning with rollback, walk-forward validation across multiple capture windows before '
     'any promotion (the current held-out tail is one window - necessary, not sufficient), regime gating '
     '(supervision head above threshold, else fall back to the neutral ladder), and drift monitoring that '
     'alarms when realized markouts or fill ratios diverge from replay predictions. The policy guardrails '
     'already exist as clamped multipliers - keep them; an RL policy in production should only ever nudge '
     'geometry, never invent it.')
table_block(story, 'RL safety gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Shadow mode: live-book paper quotes from the policy engine', 'P0', 'M', 'Extends the Deribit paper session to policy-driven quoting'],
        ['Walk-forward validation protocol (rolling multi-window gate)', 'P0', 'M', 'Promote only after N consecutive passing windows'],
        ['Policy registry: versioning, rollback, per-pair pinning', 'P1', 'S', 'A bad policy must be revertible in seconds'],
        ['Drift alarms: realized vs replayed markouts, fill ratios', 'P1', 'M', 'Kill criterion: divergence beyond tolerance pulls the policy'],
        ['Regime gating with neutral-ladder fallback', 'P1', 'S', 'Head below threshold = quote neutral, not brave'],
        ['Canary harness: one pair, min notional, auto-promotion rules', 'P1', 'S', 'Gate-driven; AVAX at 0.5 bps is the template case'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.5 Backtest realism and quantitative hygiene')
body(story, 'The tape-crossing fill model (a quote fills when the bar\u2019s high/low crosses it) is optimistic in '
     'three ways: it ignores queue position (in reality you fill only after the volume ahead of you at that '
     'price trades through), it assumes zero latency between decision and order, and it assumes full fills at '
     'the quote price. The direction of every bias is against live profitability, which is worth stating '
     'plainly: the positive held-out numbers here are upper bounds. Production needs a fill-probability model '
     'calibrated from live canary data (fills per quote-touch by distance and venue), latency-adjusted '
     'replay, per-venue fee models including rebates-in-kind, and a daily PnL attribution split - spread '
     'capture, inventory, fees, rebates - so the desk can see which edge is actually paying. Markout '
     'analytics already exist per trade; they need to become daily dashboards with thresholds.')
table_block(story, 'Quant hygiene gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Fill-probability model (queue position, touch vs through)', 'P0', 'L', 'Calibrate from canary; replay must price quotes honestly'],
        ['Latency-adjusted replay (tick-to-quote in the loop)', 'P1', 'M', 'Shrinks the replay-vs-live gap measurably'],
        ['Per-venue fee model incl. rebates, tiers, funding', 'P1', 'S', 'The fee-tier study is the skeleton; add venue schedules'],
        ['Daily PnL attribution (spread, inventory, fees, rebates)', 'P1', 'S', 'The ledger already records what is needed'],
        ['Multi-window stability reports for every promoted pair', 'P1', 'S', 'One-window PnL is noise, not evidence'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.6 Monitoring and operations')
body(story, 'Everything above needs to be observable or it will fail silently at 3am. The web terminal is an '
     'excellent operator console but it is not an incident system: production needs push alerting (PnL '
     'drawdown, feed staleness, order reject spikes, API error rates, reconciliation drift, kill-switch '
     'state), structured logging with a full order-lifecycle audit trail, runbooks for the routine incidents '
     '(venue maintenance, partial outage, degraded feed, key rotation), and a deployment story - config '
     'as code, staged rollouts, an on-call rotation. Exchange incident behavior deserves its own playbook: '
     'venues do go down for minutes, cancel endpoints fail precisely when needed most, and the correct '
     'response (pull quotes, journal state, reconcile on return) must be rehearsed, not improvised.')
table_block(story, 'Ops gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Push alerting + on-call thresholds', 'P0', 'M', 'Drawdown, staleness, rejects, drift, kill state'],
        ['Structured logging + order lifecycle audit trail', 'P0', 'S', 'Extends the existing ledger discipline'],
        ['Runbooks: outage, degraded feed, key rotation, reconciliation', 'P1', 'S', 'Written, tested, versioned'],
        ['Deployment automation (config as code, staged rollout)', 'P1', 'M', 'No manual edits on a live host'],
        ['Daily research loop automation (capture, grade, gate refresh)', 'P1', 'S', 'The loop exists; cron-ify it and alert on failure'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.7 Security')
body(story, 'API keys are the crown jewels: production credentials must be trade-only (no withdrawal '
     'permission wherever the venue supports scoping), stored in a secrets manager - never in files or '
     'environment variables in plain text - rotated on a schedule, and accessed from allowlisted egress IPs. '
     'The trading host itself should be single-purpose, SSH-key only, with package updates staged. For a '
     'proprietary desk this is a one-time hardening cost, not a program - but a single leaked trade key on an '
     'exchange without withdrawal scoping is a total-loss event, so it belongs in P0.')
table_block(story, 'Security gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Trade-only API keys + IP allowlists per venue', 'P0', 'S', 'No withdrawal scope, ever'],
        ['Secrets management (vault, rotation policy)', 'P0', 'S', 'Keys never in repo, config or logs'],
        ['Hardened single-purpose trading host', 'P1', 'S', 'Minimal surface, key-only access, staged updates'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.8 Compliance and legal')
body(story, 'Market making is a regulated activity in most jurisdictions, and the exchanges police their own '
     'books. The desk needs: legal entities and venue accounts in appropriate jurisdictions with KYC completed '
     'for a proprietary trading business; market-maker agreements with each venue (these are also how the '
     '0.5 bps-and-below tiers in Section 5 are actually obtained - they are contractual, not just volume '
     'tiers); a market-conduct policy that keeps the multi-level ladder clearly away from spoofing and '
     'layering (orders must reflect genuine trading intent; quote-to-trade ratios and order lifetimes should '
     'be monitored as compliance metrics, not just risk ones); self-trade prevention wherever the desk quotes '
     'multiple venues; and an audit trail retention policy consistent with the venues\u2019 MM agreements. None of '
     'this is optional at production, and the MM agreements are on the critical path to the fee tiers the '
     'profitability math wants.')
table_block(story, 'Compliance gaps',
    ['Feature', 'Priority', 'Effort', 'Notes'],
    [
        ['Venue market-maker agreements (Gate, OKX, Bitget first)', 'P0', 'M', 'On the critical path to sub-0.5 bps tiers'],
        ['Market-conduct policy + quote-to-trade monitoring', 'P0', 'S', 'Anti-spoofing/layering by design and by measurement'],
        ['Entity, KYC and jurisdiction setup for proprietary trading', 'P0', 'M', 'Before first live order'],
        ['Audit trail retention + regulatory reporting readiness', 'P1', 'S', 'Journals already capture the right events'],
    ],
    [0.44, 0.10, 0.09, 0.37])
h2(story, '6.9 Capital and accounting')
body(story, 'Spot market making needs pre-funded balances on every venue quoted, which makes capital allocation '
     'a live risk decision: balances on an exchange are unsecured exposure to that exchange. Keep the minimum '
     'working balance per venue, sweep profits on a schedule, and treat exchange-credit risk as a position '
     'with a limit. Inventory financing, mark-to-market accounting, fee and rebate reconciliation against '
     'venue statements, and PnL settlement cycles are unglamorous but they are what turns a strategy into a '
     'business. The per-trade ledger already records fees with every fill - venue statement reconciliation is '
     'a natural extension of it, and the first month of live operation should close the books to the cent '
     'before any scale-up decision.')

# ================= 7. Rollout =================
h1(story, '7. Phased Rollout Plan')
body(story, 'The plan below sequences the gaps into four phases, each with an exit criterion. The principle: '
     'no phase starts until the previous phase\u2019s exit criterion is met on evidence, not optimism. Phase '
     'boundaries are where the desk decides to continue, and the gate - not enthusiasm - is what promotes '
     'pairs into live quoting at every step.')
table_block(story, 'Phases and acceptance criteria',
    ['Phase', 'Scope', 'Exit criteria (evidence required)'],
    [
        ['0 - Research (now)', 'Capture, grading, ladder sweeps, fee-tier studies, UI; Deribit paper session',
         'This report. The loop runs end-to-end and reproducibly.'],
        ['1 - Paper gateway (weeks 1-6)', 'Authenticated read + paper orders on 2 venues (Gate, OKX); order state machine; reconciliation; kill switch; alerting; shadow-mode policy quoting',
         '2 weeks continuous paper: zero unreconciled state, zero unhandled errors, PnL within 1.5x of replay prediction, kill-switch drill under 5 seconds from trigger to flat quotes.'],
        ['2 - Canary live (weeks 7-12)', 'One or two gate-passing pairs (AVAX-class at the negotiated tier; OKX new listings), minimum notional, hard caps, drift alarms on',
         '2 weeks live: realized fees within 2x model, markouts within 1.5x replay, fill ratio calibrated, no risk-limit breach, books close to the cent vs venue statements.'],
        ['3 - Scale (months 3-6)', 'Add pairs only as the gate passes them across 3 consecutive capture windows; per-pair d0 from the sweep; fee tiers live; multi-venue',
         '30-day Sharpe above 1 on live book, max drawdown under the desk limit, capacity measured (size vs edge decay), MM agreements in force at target venues.'],
        ['4 - Production (month 6+)', '24/7 operation, on-call, venue failover, drift-monitoring-driven policy rotation',
         'Quarterly review: attribution shows positive spread capture net of fees on the promoted book.'],
    ],
    [0.16, 0.42, 0.42],
    fontsize=8.6)
body(story, 'Two sequencing notes. First, the fee-tier negotiations (Section 5) should start in Phase 1, '
     'because MM agreements take weeks and the canary economics depend on the tier. Second, the fill-model '
     'calibration in Phase 2 is not a checkbox: the first two weeks of live fills are the most valuable data '
     'the system will ever collect, and the fill-probability model built from them is what makes every later '
     'replay number trustworthy.')

# ================= 8. Checklist =================
h1(story, '8. Prioritized Checklist')
body(story, 'The consolidated list, ordered by priority within each tier. This is the working backlog for '
     'taking perp-mm from research system to production desk.')
table_block(story, 'P0 - blocks any live order',
    ['Item', 'Layer', 'Effort'],
    [
        ['Authenticated order entry + order state machine (Gate, OKX first)', 'Execution', 'L'],
        ['Global kill switch: manual key + automatic triggers, drilled', 'Risk', 'M'],
        ['Pre-trade checks: size, collar, position, notional, loss caps', 'Risk', 'S'],
        ['Event-sourced order/fill journal + continuous reconciliation', 'State', 'M'],
        ['Market-data fail-safe (staleness = pull quotes)', 'Execution', 'M'],
        ['Rate-limit governor per venue', 'Execution', 'S'],
        ['Trade-only keys, IP allowlists, secrets vault', 'Security', 'S'],
        ['Venue MM agreements + entity/KYC (starts now, on critical path)', 'Compliance', 'M'],
        ['Shadow-mode policy quoting against the live book', 'RL safety', 'M'],
        ['Walk-forward gate (N consecutive windows) for any promotion', 'RL safety', 'M'],
        ['Alerting + audit trail before first live order', 'Ops', 'M'],
    ],
    [0.62, 0.20, 0.18], fontsize=8.6)
table_block(story, 'P1 - before scaling beyond canary',
    ['Item', 'Layer', 'Effort'],
    [
        ['Fill-probability model calibrated from canary fills', 'Quant', 'L'],
        ['Latency-adjusted replay', 'Quant', 'M'],
        ['Per-venue fee model incl. rebates and tiers', 'Quant', 'S'],
        ['Daily PnL attribution (spread / inventory / fees / rebates)', 'Quant', 'S'],
        ['Policy registry with rollback + canary harness', 'RL safety', 'S'],
        ['Drift alarms: realized vs replayed markouts and fills', 'RL safety', 'M'],
        ['Runbooks + deployment automation + on-call', 'Ops', 'M'],
        ['Automated daily research loop (capture, grade, gate refresh)', 'Ops', 'S'],
        ['Circuit breakers / venue outage playbook, rehearsed', 'Risk', 'M'],
    ],
    [0.62, 0.20, 0.18], fontsize=8.6)
table_block(story, 'P2 - durable 24/7 operation',
    ['Item', 'Layer', 'Effort'],
    [
        ['Multi-venue session manager + venue failover', 'Execution', 'M'],
        ['Scenario stress harness wired to live positions', 'Risk', 'M'],
        ['Cold-standby host + recovery drills', 'State', 'S'],
        ['Capital sweep automation + venue credit-risk limits', 'Capital', 'S'],
    ],
    [0.62, 0.20, 0.18], fontsize=8.6)
body(story, 'Immediate moves, in order: (1) start the Gate and OKX MM-agreement conversations this week - the '
     'fee math in Section 5 is the negotiation brief; (2) deploy per-pair d0 from the ladder sweep into the '
     'paper session now - it is free PnL and the paper session will validate it against real books; (3) keep '
     'the sweep running on every capture with the gate as the only promotion path; (4) begin Phase 1 '
     'engineering - order gateway, journal, reconciliation, kill switch - since everything else queues '
     'behind it.')

# ================= 9. Methodology =================
h1(story, '9. Methodology, Data and Caveats')
body(story, 'Data: 46 live tapes captured 2026-11-24 over a 39.5-minute rolling window (base backfill plus '
     'four rolling chunks), Gate BTC 16,206 trades, Kraken BTC 6,502, Bitget BTC 10,455; Coinbase deep '
     'history; four OKX new listings (XANT 4.8 days listed, AERO 13.0, XPDD 7.2, XNVDL 14.3). Side '
     'conventions verified empirically per venue per capture. Grading: 1-second bars; supervision trains on '
     'the PnL-weighted soft target with time-ordered split; RL trains on the first 65 percent (50 percent on '
     'thin tapes) and grades once on the held-out tail; SAC runs double the PPO+ budget. The ladder sweep '
     'runs the neutral policy over 8 base distances x 6 fee tiers per pair; fills do not depend on the fee, '
     'so tier cells are exact re-pricings of identical fill sequences.')
body(story, 'Caveats the desk should hold onto. This is one 40-minute window in one regime - the previous '
     'window was trendier and graded one pair (okx XPDD) to TRADE_LIVE; regime sensitivity is real and is '
     'exactly why walk-forward promotion (6.4) is a P0. The fill model is optimistic (no queue, no latency), '
     'so every positive number here is an upper bound on live performance. The fee tiers above the desk rate '
     'are modeled, not contractual; actual schedules vary by venue, volume band and region, and the sub-1.5 '
     'bps tiers effectively require the MM agreements in 6.8. New listings are young books - XANT, AERO, '
     'XPDD have 1-3 weeks of history and thin depth, so position sizing there must be conservative even when '
     'the gate passes them. And the aggregate 43-pair totals mix eval windows of very different lengths '
     '(Coinbase tapes run thousands of bars), so per-pair numbers, not the aggregate, are the decision '
     'quantities.')
story.append(Spacer(1, 14))
story.append(Paragraph('Generated from the v0.7 sweep artifacts: ladder_sensitivity.csv (2,064 rows), '
    'live_pairs_profit.csv (46 pairs), pairs_eval_f0.5.json (the 0.5 bps regrade), and the per-trade ledgers '
    'under data/backtest/live_pairs_trades/. The web terminal exposes all of it on the Performance tab.',
    S['caption']))

doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
print('body written:', OUT)
