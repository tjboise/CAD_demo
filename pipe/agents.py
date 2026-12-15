import json, time, concurrent.futures as cf
import numpy as np, cv2
import config
from llm import parse_json

CLASSES = ['title_block', 'table', 'notes']          # the drawing has no box: it is everything outside these boxes

VISUAL_PROMPT = """This is a scanned NJDOT construction plan sheet. Find the regions of these three types:
title_block (the box with route, contract number, federal project number, sheet number and sheet title, usually at the bottom right),
table (a ruled table with rows and columns, for example TO BE CONSTRUCTED, ties and alignment, curve data),
notes (blocks of notes or general notes written as text).
Return only JSON: {"sheet_type": "<short name>", "regions": [{"class": "<type>", "box": [x0, y0, x1, y1]}]}
Box values are fractions of the image width and height (0 to 1), top-left origin. One box for each separate region."""

TEXT_PROMPT = """This image is a crop of a scanned construction plan sheet ({cls}). Read ALL text in the crop.
Return only JSON: {{"items": [{{"text": "<one line of text, exactly as printed>", "box": [x0, y0, x1, y1]}}]}}
Box values are fractions of this image width and height (0 to 1), top-left origin; box is tight around the line.
One item per printed line (for a table: one item per cell, with "r" and "c" as row and column numbers).
{extra}Do not describe the picture. Skip text that is cut by the crop edge."""
EXTRA = {'title_block': 'Also add "fields": {"route":..., "contract_no":..., "federal_project_no":..., "sheet_no":..., "sheet_title":...}. ',
         'table': '', 'notes': '', 'drawing': 'Include dimensions, labels, callouts and stationing. '}

def native_box(be, box):
    """Return [x0, y0, x1, y1] as fractions (0-1) of the image.
    The models answer in more than one format: fractions in the requested order [x0, y0, x1, y1] (all values <= 1),
    or Gemini's own format [ymin, xmin, ymax, xmax] on a 0-1000 scale."""
    b = [float(v) for v in box]
    if len(b) != 4: raise ValueError('box needs 4 numbers')
    if max(b) <= 1.0:
        x0, y0, x1, y1 = b
    elif getattr(be, 'cfg', {}).get('type') == 'gemini':
        x0, y0, x1, y1 = b[1] / 1000, b[0] / 1000, b[3] / 1000, b[2] / 1000
    else:
        x0, y0, x1, y1 = b
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

SYMBOLS = [(r'\\?[Pp]hi\b ?', 'Φ'), (r'\\?varphi ?', 'Φ'), (r'\\?(?:varnothing|emptyset) ?', 'Φ'), (r'\\?[Dd]elta\b ?', 'Δ'), (r'\^\{?\\?circ\}?', '°')]
def fix_symbols(t):
    """The model sometimes spells a symbol out (\\Phi 32, Phi 22): write the symbol."""
    import re
    for pat, sym in SYMBOLS: t = re.sub(pat, sym, t)
    return t.strip()

def item_fields(it):
    """The answer may use 'text' or 'label' / 'name' for the string, and 'box' or 'box_2d' / 'bbox' for the box."""
    t = it.get('text') or it.get('label') or it.get('name')
    b = it.get('box') or it.get('box_2d') or it.get('bbox')
    return t, b

def downscale(img, s):
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else img

def tiles(h, w):
    """Tile grid for an h x w crop (LLM scale). Returns list of (x0,y0,x1,y1)."""
    T, O = config.TILE, config.OVERLAP
    def spans(n):
        if n <= T: return [(0, n)]
        k = int(np.ceil((n - O) / (T - O)))
        step = (n - T) / (k - 1)
        return [(int(round(i * step)), int(round(i * step)) + T) for i in range(k)]
    return [(a, c, b, d) for (c, d) in spans(h) for (a, b) in spans(w)]

BOX = {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 4, 'maxItems': 4,
       'description': '[ymin, xmin, ymax, xmax], integers from 0 to 1000 of the image height and width'}
TEXT_SCHEMA = {'type': 'object', 'properties': {
    'items': {'type': 'array', 'items': {'type': 'object', 'properties': {'text': {'type': 'string'}, 'box_2d': BOX, 'r': {'type': 'integer'}, 'c': {'type': 'integer'}},
                                         'required': ['text', 'box_2d']}},
    'fields': {'type': 'object', 'properties': {k: {'type': 'string'} for k in ('route', 'contract_no', 'federal_project_no', 'sheet_no', 'sheet_title')}}},
    'required': ['items']}
VISUAL_SCHEMA = {'type': 'object', 'properties': {'sheet_type': {'type': 'string'}, 'regions': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'class': {'type': 'string', 'enum': ['title_block', 'table', 'notes']}, 'box': BOX}, 'required': ['class', 'box']}}}, 'required': ['regions']}

def call_logged(be, image, prompt, max_tokens, log, tag, retries=1, schema=None):
    """One call; a second call only if nothing at all could be read from the answer."""
    data = {}
    for k in range(retries + 1):
        txt, u = be.chat(image, prompt, max_tokens, schema=schema if getattr(be, 'cfg', {}).get('type') == 'gemini' else None)
        data, salvaged = parse_json(txt)
        n = len(data.get('items', data.get('regions', [])))
        log.append(dict(tag=tag, attempt=k, parse_salvaged=salvaged, n_items=n, **u))
        if n or k == retries:
            break
    return data

def visual_agent(be, gray, log):
    H, W = gray.shape
    s = 1600 / max(H, W)
    small = downscale(gray, s)
    data = call_logged(be, small, VISUAL_PROMPT, config.MAX_TOKENS_VISUAL, log, 'visual', schema=VISUAL_SCHEMA)
    regs = []
    for r in data.get('regions', []):
        try:
            c = r.get('class') or r.get('label') or r.get('name'); x0, y0, x1, y1 = native_box(be, r['box'])
        except Exception:
            continue
        x0, y0, x1, y1 = [min(max(v, 0.0), 1.0) for v in (x0, y0, x1, y1)]
        if c in CLASSES and x1 - x0 > 0.01 and y1 - y0 > 0.01:
            regs.append(dict(cls=c, box=[int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)]))

    if not any(r['cls'] == 'title_block' for r in regs):
        regs.append(dict(cls='title_block', box=[int(0.72 * W), int(0.8 * H), W, H], fallback=True))
    return dict(sheet_type=data.get('sheet_type'), regions=regs)

def grow_notes(ti, regions, reach=400):
    """A line of writing that runs out of a notes box (the box was drawn a little too narrow) is taken into the box, so that it is read whole and not half in the box and half outside."""
    out = []
    for r in regions:
        r = dict(r, box=list(r['box']))
        if r['cls'] == 'notes':
            x0, y0, x1, y1 = [int(v) for v in r['box']]
            H, W = ti.shape
            lo, hi = max(0, x0 - reach), min(W, x1 + reach)
            sub = ti[max(0, y0):min(H, y1), lo:hi]
            sm = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
            n, lab, st, _ = cv2.connectedComponentsWithStats((sm > 0).astype(np.uint8), 8)
            nx0, nx1 = x0, x1
            for k in range(1, n):
                bx0, bw, bh = st[k, 0] + lo, st[k, 2], st[k, 3]
                bx1 = bx0 + bw
                if bh > 40 or bw > 2 * reach + (x1 - x0) or st[k, 4] < 30: continue
                if bx0 < x0 < bx1 - 4: nx0 = min(nx0, bx0)           # crosses the left edge
                if bx0 + 4 < x1 < bx1: nx1 = max(nx1, bx1)           # crosses the right edge
            r['box'][0], r['box'][2] = nx0, nx1
        out.append(r)
    return out

def split_gaps(items, ti, k=2.5):
    """A line whose ink has a wide empty gap (wider than k letter heights) is several separate writings: when the number of ink groups equals the number of words, each group gets its own text."""
    out = []
    for it in items:
        if 'angle' in it or it.get('vertical') or ' ' not in it['text']: out.append(it); continue
        x0, y0, x1, y1 = [int(round(v)) for v in it['box']]; h = y1 - y0
        if h < 6 or x1 - x0 < 6 * h: out.append(it); continue
        col = (ti[max(0, y0):y1, max(0, x0):x1] > 0).any(axis=0)
        segs, s, gap = [], None, 0
        for i, v in enumerate(col):
            if v:
                if s is None: s = i
                last, gap = i, 0
            elif s is not None:
                gap += 1
                if gap > k * h: segs.append((s, last)); s = None
        if s is not None: segs.append((s, last))
        words = it['text'].split()
        if len(segs) < 2: out.append(it); continue
        # the words go to the groups in order; the number of words that fit a group follows its width
        widths = [e - s_ + 1 for s_, e in segs]; chars = [len(w) for w in words]
        tot_w, tot_c = sum(widths), sum(chars)
        parts, wi = [], 0
        for gi, wd in enumerate(widths):
            want = wd / tot_w * tot_c; take, acc = [], 0
            while wi < len(words) and (not take or acc + chars[wi] / 2 <= want or gi == len(widths) - 1):
                take.append(words[wi]); acc += chars[wi]; wi += 1
            parts.append(take)
        if any(not p for p in parts) or wi < len(words): out.append(it); continue
        for (s_, e), p in zip(segs, parts):
            n = dict(it); n['text'] = ' '.join(p); n['box'] = [x0 + s_, it['box'][1], x0 + e + 1, it['box'][3]]; out.append(n)
    return out

def separate_lines(items, ti):
    """Lines of writing that lie so close that their boxes overlap: the rows of ink between them are used to cut one band per line, and each text takes its own band."""
    n = len(items); par = list(range(n))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    ok = [('angle' not in it and not it.get('vertical')) for it in items]
    for i in range(n):
        if not ok[i]: continue
        a = items[i]['box']
        for j in range(i + 1, n):
            if not ok[j]: continue
            b = items[j]['box']
            ox = min(a[2], b[2]) - max(a[0], b[0]); oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox >= 0.3 * min(a[2] - a[0], b[2] - b[0]) and oy >= 0.25 * min(a[3] - a[1], b[3] - b[1]) and abs((a[1] + a[3]) - (b[1] + b[3])) > 0.5 * min(a[3] - a[1], b[3] - b[1]) * 2 * 0.5:
                par[find(i)] = find(j)
    groups = {}
    for i in range(n):
        if ok[i]: groups.setdefault(find(i), []).append(i)
    for ks in groups.values():
        if not 2 <= len(ks) <= 4: continue
        ux0 = min(items[k]['box'][0] for k in ks); ux1 = max(items[k]['box'][2] for k in ks)
        uy0 = min(items[k]['box'][1] for k in ks) - 2; uy1 = max(items[k]['box'][3] for k in ks) + 2
        bands = detect_lines(ti, [ux0, uy0, ux1, uy1], gap=1, min_h=5)
        if len(bands) != len(ks): continue
        order = sorted(ks, key=lambda k: items[k]['box'][1] + items[k]['box'][3])
        for k, bd in zip(order, bands):
            bx = items[k]['box']; items[k] = dict(items[k], box=[bx[0], float(bd[1]), bx[2], float(bd[3])])
    return items

def text_agent(be, gray, regions, log, threads=1):
    """Read each region (tiled) and return text items with boxes in full-resolution pixels."""
    S = config.LLM_DPI / config.RDPI
    regions = merge_regions([r for r in regions if r['cls'] != 'drawing'])
    H_, W_ = gray.shape
    regions = grow_notes(text_ink(gray), regions)
    regions = regions + [dict(cls='drawing', box=[int(0.02 * W_), int(0.02 * H_), int(0.98 * W_), int(0.98 * H_)])]     # the drawing is the whole sheet; the boxes above are cut out of it
    jobs = []
    for ri, r in enumerate(regions):
        x0, y0, x1, y1 = r['box']
        if x1 - x0 < 20 or y1 - y0 < 20: continue
        if r['cls'] in ('drawing', 'table', 'notes'): continue          # drawing and table text is found in the ink and read piece by piece (see read_drawing_text)
        crop = downscale(gray[y0:y1, x0:x1], S)
        h, w = crop.shape
        for (a, b, c, d) in tiles(h, w):
            jobs.append((ri, r['cls'], crop[b:d, a:c], (a, b, c, d), (x0, y0)))
    def run(job):
        ri, cls, img, (a, b, c, d), (ox, oy) = job
        local = []
        prompt = TEXT_PROMPT.format(cls=cls.replace('_', ' '), extra=EXTRA[cls])
        data = call_logged(be, img, prompt, config.MAX_TOKENS_TEXT, local, f'text:{cls}', schema=TEXT_SCHEMA)
        h, w = img.shape
        items = []
        for it in data.get('items', []):
            try:
                t, rawbox = item_fields(it); t = str(t).strip(); bx = native_box(be, rawbox)
            except Exception:
                continue
            t = fix_symbols(t)
            if not t: continue
            lines = [x.strip() for x in t.split('\n') if x.strip()]      # one box for several lines: share the height
            if len(lines) > 1:
                hh = (bx[3] - bx[1]) / len(lines)
                parts = [(ln, [bx[0], bx[1] + k * hh, bx[2], bx[1] + (k + 1) * hh]) for k, ln in enumerate(lines)]
            else: parts = [(t, bx)]
            for t, bx in parts:
                cxn = (bx[0] + bx[2]) / 2 * w + a; cyn = (bx[1] + bx[3]) / 2 * h + b
                # drop items in the overlap band shared with the neighbouring tile
                O = config.OVERLAP / 2
                if (a > 0 and cxn - a < O) or (b > 0 and cyn - b < O): continue
                px = [(bx[0] * w + a) / S + ox, (bx[1] * h + b) / S + oy, (bx[2] * w + a) / S + ox, (bx[3] * h + b) / S + oy]
                items.append(dict(text=t, box=[round(v, 1) for v in px], cls=cls, ri=ri, r=it.get('r'), c=it.get('c')))
        return local, items, data.get('fields')
    out_items, fields = [], {}
    if threads > 1:
        with cf.ThreadPoolExecutor(threads) as ex: res = list(ex.map(run, jobs))
    else:
        res = [run(j) for j in jobs]
    for local, items, f in res:
        log.extend(local); out_items.extend(items)
        if f: fields.update({k: v for k, v in f.items() if v})
    out_items = [i for i in out_items if i['cls'] != 'title_block']      # from the title block only the fields are taken from this reading; its text is read piece by piece below
    ti = text_ink(gray)
    d_items, d_calls = read_drawing_text(be, gray, ti, regions, log, threads)
    t_items, t_calls = read_table_text(be, gray, ti, regions, log, threads)
    n_items, n_calls = read_notes_text(be, gray, ti, regions, log, threads)
    b_items, b_calls = read_title_text(be, gray, ti, regions, log, threads)
    out_items = out_items + d_items + t_items + n_items + b_items
    d_calls += t_calls + n_calls + b_calls
    return separate_lines(split_gaps(list(clean_items(out_items, gray)), text_ink(gray)), text_ink(gray)), fields, len(jobs) + d_calls

STRIP_PROMPT = """This image is a list of numbered strips cut from a scanned construction drawing. Each strip has its number in a box on the left; the text to read is to the right of the box. Read the text of every strip, exactly as written (numbers, units, Chinese, symbols; write the diameter sign as Φ). A strip may show several lines of text: separate them with a line break. Answer for EVERY strip: a strip that shows only lines, arrows, hatching or other drawing parts and no text gets an empty text (\"\"). Answer with JSON only: {"items":[{"id":<number>,"text":"..."}]}"""
STRIP_SCHEMA = {'type': 'object', 'properties': {'items': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'id': {'type': 'integer'}, 'text': {'type': 'string'}}, 'required': ['id', 'text']}}}, 'required': ['items']}

def diagonal_pieces(ti, angles=(-60, -45, -30, 30, 45, 60), reach=25):
    """Writing that runs along a slanted line (road names, match lines, stationing on a skew). For each slant the ink is smeared along it;
    a long thin group of ink with the right direction is one piece. Returns the pieces and the ink without them."""
    work = ti.copy(); out = []
    for th in angles:
        k = np.zeros((reach, reach), np.uint8); c = reach // 2
        cv2.line(k, (c - int(round(c * np.cos(np.radians(th)))), c - int(round(c * np.sin(np.radians(th))))),
                 (c + int(round(c * np.cos(np.radians(th)))), c + int(round(c * np.sin(np.radians(th))))), 1, 1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(work, k), 8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if max(w, h) < 35 or max(w, h) > 700: continue
            ys, xs = np.nonzero((lab[y:y + h, x:x + w] == i) & (work[y:y + h, x:x + w] > 0))
            if len(xs) < 40: continue
            pts = np.stack([xs + x, ys + y], 1).astype(np.float64); ctr = pts.mean(0)
            w_, v_ = np.linalg.eigh(np.cov((pts - ctr).T)); u = v_[:, 1]
            phi = float(np.degrees(np.arctan2(u[1], u[0])))
            if phi > 90: phi -= 180
            if phi <= -90: phi += 180
            if abs(phi - th) > 15: continue
            u = np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi))]); vv = np.array([-u[1], u[0]])
            pu = (pts - ctr) @ u; pv = (pts - ctr) @ vv
            L, S = float(pu.max() - pu.min()), float(pv.max() - pv.min())
            if L < 40 or L / max(S, 1) < 2.5 or not (8 <= S <= 50): continue
            fill = len(xs) / (L * S)
            if not (0.12 <= fill <= 0.6): continue
            corners = [ctr + u * a_ + vv * b_ for a_ in (pu.min(), pu.max()) for b_ in (pv.min(), pv.max())]
            cs = np.array(corners)
            box = [float(cs[:, 0].min()), float(cs[:, 1].min()), float(cs[:, 0].max()), float(cs[:, 1].max())]
            start = ctr + u * pu.min() + vv * (pv.min() + pv.max()) / 2
            poly = [[round(float(c_[0]), 1), round(float(c_[1]), 1)] for c_ in (corners[0], corners[1], corners[3], corners[2])]
            out.append((box, dict(angle=round(phi, 1), size=round(S, 1), length=round(L, 1), start=[round(float(start[0]), 1), round(float(start[1]), 1)],
                                  center=[round(float(ctr[0]), 1), round(float(ctr[1]), 1)], poly=poly)))
            m = (lab[y:y + h, x:x + w] == i); work[y:y + h, x:x + w][m] = 0
    return out, work

def join_rows(boxes, ratio=0.8, max_w=900):
    """Pieces of one line of writing that are further apart than a small smear reaches (the characters of a title are wide, so their gaps are wide):
    two pieces on the same row, of about the same height, with a gap smaller than ratio x their height are one piece."""
    boxes = sorted([list(b) for b in boxes], key=lambda b: b[0]); merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(len(boxes)):
                if i == j: continue
                a, b = boxes[i], boxes[j]; ha, hb = a[3] - a[1], b[3] - b[1]
                oy = min(a[3], b[3]) - max(a[1], b[1]); gap = b[0] - a[2]
                if 0 <= gap <= ratio * max(ha, hb) and oy >= 0.7 * min(ha, hb) and 0.6 <= ha / hb <= 1.7 and max(a[2], b[2]) - min(a[0], b[0]) <= max_w and max(ha, hb) >= 14:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]; del boxes[j]; merged = True; break
            if merged: break
    return boxes

def drawing_blobs(ti, regions):
    """Pieces of text in the drawing regions: [(box, vertical)]. Places that belong to a table, notes or title block are left to those."""
    draw = [g['box'] for g in regions if g['cls'] == 'drawing']
    other = [g['box'] for g in regions if g['cls'] != 'drawing']
    if not draw: return []
    ti = ti.copy(); Hh, Ww = ti.shape
    for r in other:                                       # what a table, notes or title block box holds is read there, not here
        x0, y0, x1, y1 = [int(v) for v in r]; ti[max(0, y0):max(0, min(Hh, y1)), max(0, x0):max(0, min(Ww, x1))] = 0
    def inside(b, boxes):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in boxes)
    diag, ti = diagonal_pieces(ti)
    H_ = join_rows([b for b in text_blobs(ti, False).tolist() if b[3] - b[1] <= 120 and b[2] - b[0] <= 900])
    V_ = [b for b in text_blobs(ti, True, gap=30).tolist() if (b[3] - b[1]) > 1.5 * (b[2] - b[0]) and b[3] - b[1] <= 500]
    # a tall group of ink is vertical writing when what lies in it are single letters (not a horizontal word)
    drop = set(); keepV = []
    for vb in V_:
        if vb[3] - vb[1] < 40: continue
        inn = [j for j, h in enumerate(H_) if vb[0] <= (h[0] + h[2]) / 2 <= vb[2] and vb[1] <= (h[1] + h[3]) / 2 <= vb[3]]
        if not inn: keepV.append(vb); continue
        singles = sum(1 for j in inn if (H_[j][2] - H_[j][0]) <= 1.4 * (H_[j][3] - H_[j][1]))
        if singles >= 3 and singles >= 0.7 * len(inn): keepV.append(vb); drop.update(inn)
    for j, h in enumerate(H_):
        if any(overlap_min(h, vb) > 0.3 for vb in keepV): drop.add(j)            # pieces of the same writing seen as letters
    out = [(b, False) for j, b in enumerate(H_) if j not in drop] + [(b, True) for b in keepV]
    out = [(b, v) for b, v in out if inside(b, draw)] + [(b, info) for b, info in diag if inside(b, draw)]
    # a large piece of ink is a drawing part, not a label (several strokes joined)
    return [(b, v) for b, v in out if (b[2] - b[0]) * (b[3] - b[1]) < 150000]

def make_strips(gray, blobs, ids, pad=3, max_w=1100, max_h=1700):
    """Contact sheets: the pieces stacked under each other with their numbers. Vertical text is turned to be read left to right."""
    sheets, cur, h_sum = [], [], 0
    parts = []
    for i, (b, v) in zip(ids, blobs):
        x0, y0, x1, y1 = [int(round(t)) for t in b]
        H, W = gray.shape
        c = gray[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
        if isinstance(v, dict):                           # slanted writing: turn it to be read left to right
            cx_, cy_ = v['center']; r_ = int(v['length'] / 2 + v['size'] + 12)
            Hh, Ww = gray.shape
            sub = cv2.copyMakeBorder(gray, r_, r_, r_, r_, cv2.BORDER_CONSTANT, value=255)[int(cy_):int(cy_) + 2 * r_, int(cx_):int(cx_) + 2 * r_]
            rot = cv2.warpAffine(sub, cv2.getRotationMatrix2D((r_, r_), v['angle'], 1), (2 * r_, 2 * r_), borderValue=255)
            hh_, ww_ = int(v['size'] / 2 + pad + 2), int(v['length'] / 2 + pad + 2)
            c = rot[max(0, r_ - hh_):r_ + hh_, max(0, r_ - ww_):r_ + ww_]
        elif v: c = np.rot90(c, k=-1)
        if c.shape[1] > max_w: c = cv2.resize(c, (max_w, max(8, int(c.shape[0] * max_w / c.shape[1]))), interpolation=cv2.INTER_AREA)
        if min(c.shape[:2]) < 28: c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)       # small writing is enlarged
        parts.append((i, c))
    for i, c in parts:
        if cur and h_sum + c.shape[0] + 16 > max_h: sheets.append(cur); cur, h_sum = [], 0
        cur.append((i, c)); h_sum += c.shape[0] + 16
    if cur: sheets.append(cur)
    out = []
    for sh in sheets:
        Wd = 90 + max(c.shape[1] for _, c in sh); Ht = sum(c.shape[0] + 16 for _, c in sh)
        im = np.full((Ht, Wd), 255, np.uint8); y = 0
        for i, c in sh:
            h = c.shape[0]
            cv2.rectangle(im, (2, y + 2), (80, y + max(h, 30) - 2), 0, 2)
            cv2.putText(im, str(i), (8, y + max(h, 30) // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
            im[y:y + h, 90:90 + c.shape[1]] = c
            cv2.line(im, (0, y + h + 8), (Wd, y + h + 8), 160, 1)
            y += h + 16
        out.append(([i for i, _ in sh], im))
    return out

def read_drawing_text(be, gray, ti, regions, log, threads=1):
    """Text in the drawing: its places come from the ink, the model only reads what is written there."""
    ri = next((k for k, g in enumerate(regions) if g['cls'] == 'drawing'), 0)
    return read_pieces(be, gray, drawing_blobs(ti, regions), 'drawing', ri, log, threads)

def table_blobs(gray, ti, regions, min_ink=12):
    """Cells of the tables, found from the ruling lines. Each cell with writing gives one piece (the box of its ink); writing outside the cells (a table title) gives its own pieces."""
    out = []
    for g in regions:
        if g['cls'] != 'table': continue
        H, W = gray.shape
        x0, y0, x1, y1 = [int(v) for v in g['box']]; x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 30 or y1 - y0 < 30: continue
        bw = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
        hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, 40), np.uint8)); vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((40, 1), np.uint8))
        grid = cv2.dilate(hl | vl, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats((1 - grid).astype(np.uint8), 4)
        sub_ti = ti[y0:y1, x0:x1]; cells = []
        for i in range(1, n):
            cx, cy, cw, ch, a = st[i]
            if cw < 20 or ch < 15 or cx == 0 or cy == 0 or cx + cw >= x1 - x0 or cy + ch >= y1 - y0: continue    # the outside and thin gaps are no cells
            m = (lab[cy:cy + ch, cx:cx + cw] == i) & (sub_ti[cy:cy + ch, cx:cx + cw] > 0)
            if m.sum() < min_ink: continue
            ys, xs = np.nonzero(m)
            b = [x0 + cx + float(xs.min()) - 2, y0 + cy + float(ys.min()) - 2, x0 + cx + float(xs.max()) + 3, y0 + cy + float(ys.max()) + 3]
            cells.append((b, False)); 
        # writing outside every cell (the title of the table)
        cellbox = [[x0 + st[i][0], y0 + st[i][1], x0 + st[i][0] + st[i][2], y0 + st[i][1] + st[i][3]] for i in range(1, n)
                   if st[i][2] >= 20 and st[i][3] >= 15 and st[i][0] > 0 and st[i][1] > 0 and st[i][0] + st[i][2] < x1 - x0 and st[i][1] + st[i][3] < y1 - y0]
        for b in text_blobs(ti, False).tolist():
            cx_, cy_ = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if not (x0 <= cx_ <= x1 and y0 <= cy_ <= y1): continue
            if any(c[0] <= cx_ <= c[2] and c[1] <= cy_ <= c[3] for c in cellbox): continue
            if b[3] - b[1] <= 120 and b[2] - b[0] <= 900: cells.append((b, False))
        out.append(cells)
    return out

def read_notes_text(be, gray, ti, regions, log, threads=1):
    """Notes: one piece per line of writing, found from the rows of ink in the notes boxes; the model reads each line."""
    pieces, ri0 = [], None
    for ri, g in enumerate(regions):
        if g['cls'] != 'notes': continue
        ri0 = ri if ri0 is None else ri0
        for b in detect_lines(ti, g['box'], gap=2, min_h=7):
            if not any(iou(list(b), list(q[0])) > 0.5 for q in pieces): pieces.append((list(b), False))     # boxes that overlap give the same line twice
    if not pieces: return [], 0
    return read_pieces(be, gray, pieces, 'notes', ri0, log, threads)

def read_title_text(be, gray, ti, regions, log, threads=1):
    """Title block: the pieces of writing are found from the ink (big and small text alike), the model reads each piece."""
    pieces, ri0 = [], None
    for ri, g in enumerate(regions):
        if g['cls'] != 'title_block': continue
        ri0 = ri if ri0 is None else ri0
        x0, y0, x1, y1 = [int(v) for v in g['box']]
        for b in text_blobs(ti, False, gap=45).tolist():      # wide smear: the words of a title line stay together
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if x0 <= cx <= x1 and y0 <= cy <= y1 and b[3] - b[1] <= 150 and b[2] - b[0] <= 1000 and not any(iou(b, list(q[0])) > 0.5 for q in pieces):
                pieces.append((b, False))
    if not pieces: return [], 0
    return read_pieces(be, gray, pieces, 'title_block', ri0, log, threads)

def read_table_text(be, gray, ti, regions, log, threads=1):
    items, calls = [], 0
    for ri, g in enumerate(regions):
        pass
    tabs = table_blobs(gray, ti, regions); k = 0
    for ri, g in enumerate(regions):
        if g['cls'] != 'table': continue
        blobs = tabs[k]; k += 1
        it, c = read_pieces(be, gray, blobs, 'table', ri, log, threads); items += it; calls += c
    return items, calls

def split_lines(ti, blobs):
    """A piece that holds several lines of writing becomes one piece per line (the lines are found from the rows of ink)."""
    out = []
    for b, v in blobs:
        if v or b[3] - b[1] < 16: out.append((b, v)); continue
        bands = detect_lines(ti, b, gap=2, min_h=8)
        if len(bands) >= 2 and all(bb[2] - bb[0] >= 6 for bb in bands): out += [(list(bb), False) for bb in bands]
        else: out.append((b, v))
    return out

def read_pieces(be, gray, blobs, cls, ri, log, threads=1):
    if not blobs: return [], 0
    blobs = split_lines(text_ink(gray), blobs)
    ids = list(range(1, len(blobs) + 1))
    sheets = make_strips(gray, blobs, ids)
    def run(sh):
        _, im = sh; local = []
        data = call_logged(be, im, STRIP_PROMPT, config.MAX_TOKENS_TEXT, local, f'text:{cls}', schema=STRIP_SCHEMA)
        return local, data.get('items', [])
    def run_all(shs):
        if threads > 1:
            with cf.ThreadPoolExecutor(threads) as ex: return list(ex.map(run, shs))
        return [run(sh) for sh in shs]
    items, seen, got_text = [], set(), set()
    def take(res):
        for local, got in res:
            log.extend(local)
            for it in got:
                try: k = int(it.get('id')) - 1; t = fix_symbols(str(it.get('text', '')))
                except Exception: continue
                if not (0 <= k < len(blobs)): continue
                seen.add(k)
                if not t: continue
                got_text.add(k)
                b, v = blobs[k]
                lines = [x.strip() for x in t.split('\n') if x.strip()]
                if isinstance(v, dict):
                    items.append(dict(text=' '.join(lines), box=[float(x) for x in b], cls=cls, ri=ri, r=None, c=None, angle=v['angle'], size=v['size'], length=v['length'], start=v['start'], poly=v['poly']))
                elif len(lines) > 1 and not v:
                    hh = (b[3] - b[1]) / len(lines)
                    for n_, ln in enumerate(lines): items.append(dict(text=ln, box=[b[0], b[1] + n_ * hh, b[2], b[1] + (n_ + 1) * hh], cls=cls, ri=ri, r=None, c=None))
                else: items.append(dict(text=' '.join(lines), box=[float(x) for x in b], cls=cls, ri=ri, r=None, c=None, vertical=bool(v)))
    take(run_all(sheets)); calls = len(sheets)
    empty = [k for k in range(len(blobs)) if k in seen and k not in got_text]
    # long thin pieces that the model called empty are most likely a line of writing it missed: ask again, with more room around the line
    longs = [k for k in empty if not isinstance(blobs[k][1], dict) and not blobs[k][1] and (blobs[k][0][2] - blobs[k][0][0]) >= 250 and (blobs[k][0][2] - blobs[k][0][0]) >= 10 * (blobs[k][0][3] - blobs[k][0][1]) and cls != 'table']
    if longs and len(longs) <= 40:
        sh3 = make_strips(gray, [blobs[k] for k in longs], [k + 1 for k in longs], pad=8)
        def run2(sh):
            _, im = sh; local = []
            data = call_logged(be, im, STRIP_PROMPT + ' Every numbered strip shows one line of printed words; read it, and answer with an empty text only if it holds no letters at all.', config.MAX_TOKENS_TEXT, local, f'text:{cls}-retry', schema=STRIP_SCHEMA)
            return local, data.get('items', [])
        take([run2(s) for s in sh3]); calls += len(sh3)
    missing = [k for k in range(len(blobs)) if k not in seen]           # strips the model did not answer at all (not the ones it answered with "no text")
    if missing and len(missing) <= 80:
        sh2 = make_strips(gray, [blobs[k] for k in missing], [k + 1 for k in missing])
        take(run_all(sh2)); calls += len(sh2)
    return items, calls

PRIORITY = {'table': 0, 'notes': 1, 'title_block': 2, 'drawing': 3}

def merge_regions(regions, share=0.3):
    """Regions of the same type that overlap are one region (otherwise the same text is read twice)."""
    out = []
    for r in regions:
        r = dict(r, box=list(r['box']))
        for o in out:
            if o['cls'] == r['cls'] and overlap_min(o['box'], r['box']) >= share:
                o['box'] = [min(o['box'][0], r['box'][0]), min(o['box'][1], r['box'][1]), max(o['box'][2], r['box'][2]), max(o['box'][3], r['box'][3])]
                break
        else: out.append(r)
    return out

def drop_covered(items, regions):
    """A text read in a general region (drawing, title block) that lies inside a more specific region (table, notes, ...) belongs to that region, which has read it too."""
    kept = []
    for it in items:
        cx = (it['box'][0] + it['box'][2]) / 2; cy = (it['box'][1] + it['box'][3]) / 2
        if any(PRIORITY[g['cls']] < PRIORITY[it['cls']] and g['box'][0] <= cx <= g['box'][2] and g['box'][1] <= cy <= g['box'][3] for g in regions): continue
        kept.append(it)
    return kept
def plausible(it):
    """A box that is far too large or too wide for its text is a wrong box (the model sometimes places a line far from where it is)."""
    x0, y0, x1, y1 = it['box']; w, h = abs(x1 - x0), abs(y1 - y0)
    n = max(1, len(it['text'].replace(' ', '')))
    along, across = max(w, h), min(w, h)
    if across < 6 or along < 6: return False
    if across > 250: return False
    if along / n > 1.6 * across: return False
    return True

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

def overlap_min(a, b):
    """Intersection as a share of the smaller box (a small box inside a large one gives 1)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / m if m > 0 else 0

def norm_text(t):
    """Same text with different punctuation width, spaces or case counts as the same."""
    import unicodedata
    return ''.join(unicodedata.normalize('NFKC', t).split()).lower()

def is_duplicate(a, b):
    """Two items are the same text read twice: they sit on the same place and the strings are the same, almost the same, or one is a part of the other."""
    na, nb = norm_text(a['text']), norm_text(b['text'])
    if iou(a['box'], b['box']) > 0.6: return True               # same place, whatever was read
    if overlap_min(a['box'], b['box']) < 0.3: return False       # the same label at another place is a different item
    if na in nb or nb in na: return True
    from difflib import SequenceMatcher
    return SequenceMatcher(None, na, nb).ratio() >= 0.8

def detect_lines(ti, box, gap=3, min_h=8):
    """Text lines of a block: rows of text ink grouped into bands. Returns [(x0, y0, x1, y1)] top to bottom, in page pixels."""
    H, W = ti.shape
    x0, y0, x1, y1 = [int(v) for v in box]; x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 10 or y1 - y0 < min_h: return []
    sub = ti[y0:y1, x0:x1]; on = sub.sum(axis=1) >= 2
    bands, start, last = [], None, None
    for y, v in enumerate(on):
        if v:
            if start is None: start = y
            last = y
        elif start is not None and y - last > gap:
            bands.append((start, last)); start = None
    if start is not None: bands.append((start, last))
    # lines that touch (no empty row between them) are cut where the ink is thinnest
    cut = []
    prof = sub.sum(axis=1).astype(float)
    for a, b in bands:
        if b - a + 1 < 2 * min_h + 6: cut.append((a, b)); continue
        p = np.convolve(prof[a:b + 1], np.ones(3) / 3, mode='same'); top = p.max(); start = a
        k = 0
        while k < len(p):
            lo = max(0, k - 1); hi = min(len(p), k + 2)
            if min_h <= k - (start - a) <= len(p) - min_h and p[k] == p[lo:hi].min() and p[k] < 0.35 * top and (k - (start - a)) >= min_h and (len(p) - k) >= min_h:
                cut.append((start, a + k)); start = a + k + 1; k += min_h
            else: k += 1
        cut.append((start, b))
    out = []
    for a, b in cut:
        if b - a + 1 < min_h: continue
        xs = np.nonzero(sub[a:b + 1].sum(axis=0))[0]
        if len(xs) == 0: continue
        out.append((x0 + float(np.percentile(xs, 0.5)), y0 + a, x0 + float(np.percentile(xs, 99.5)) + 1, y0 + b + 1))
    return out

def align_to_lines(items, regions, ti):
    """Notes are one item per line, and the model's boxes drift down a paragraph. Take the position from the ink instead:
    the lines found in the region are matched to the items in reading order (best match by vertical position)."""
    from scipy.optimize import linear_sum_assignment
    out = list(items)
    for ri, g in enumerate(regions):
        if g['cls'] != 'notes': continue
        idx = [k for k, it in enumerate(out) if it.get('ri') == ri]
        lines = detect_lines(ti, g['box'])
        if not idx or not lines: continue
        idx.sort(key=lambda k: (out[k]['box'][1] + out[k]['box'][3]) / 2)
        cy_items = np.array([(out[k]['box'][1] + out[k]['box'][3]) / 2 for k in idx]); cy_lines = np.array([(l[1] + l[3]) / 2 for l in lines])
        cost = np.abs(cy_items[:, None] - cy_lines[None, :])
        # when the numbers agree, reading order decides; otherwise the nearest assignment
        if len(idx) == len(lines): rows, cols = np.arange(len(idx)), np.arange(len(idx))
        else: rows, cols = linear_sum_assignment(cost)
        med_h = float(np.median([l[3] - l[1] for l in lines]))
        for r_, c_ in zip(rows, cols):
            if cost[r_, c_] > 4 * med_h: continue          # too far: leave the model's box to the later checks
            out[idx[r_]] = dict(out[idx[r_]], box=[round(v, 1) for v in lines[c_]])
    return out

def text_blobs(ti, vertical=False, max_h=140, gap=13):
    """Groups of text ink that belong together (characters of one label): the ink is smeared along the writing direction and the connected pieces are boxes."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, gap) if vertical else (gap, 3))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ti, k), 8)
    mx, my = (1, gap // 2) if vertical else (gap // 2, 1)                 # undo the smearing
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]; x, y, w, h = x + mx, y + my, w - 2 * mx, h - 2 * my
        if w < 6 or h < 6 or max(w, h) > 1800 or min(w, h) > max_h: continue
        out.append([float(x), float(y), float(x + w), float(y + h)])
    return np.array(out) if out else np.zeros((0, 4))

def snap_to_blobs(items, ti):
    """For text that is not in a notes block: put each item on the group of ink nearest to the model's box. This fixes boxes that are
    shifted or the wrong size, and two items that fall on the same group with the same text are one text read twice.
    An item with no ink near it is dropped (the model placed it where there is no text)."""
    blobs = {False: text_blobs(ti, False), True: text_blobs(ti, True)}
    out, used = [], {}                                   # used: (vertical, blob index) -> normalised text taken
    order = sorted(range(len(items)), key=lambda k: items[k]['cls'] == 'notes')
    res = {}
    for k in order:
        it = items[k]
        if it['cls'] == 'notes': res[k] = it; continue
        x0, y0, x1, y1 = it['box']; w, h = abs(x1 - x0), abs(y1 - y0); vert = h > 1.5 * w and len(it['text']) > 2
        B = blobs[vert]
        if len(B) == 0: continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bc = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1); d = np.hypot(bc[:, 0] - cx, bc[:, 1] - cy)
        R = max(60.0, 1.3 * max(w, h))
        best = None
        for j in np.argsort(d):
            if d[j] > R: break
            cand = dict(it, box=[float(v) for v in B[j]])
            bw_, bh_ = B[j][2] - B[j][0], B[j][3] - B[j][1]
            along_b, along_m = (bh_, h) if vert else (bw_, w)
            across_b, across_m = (bw_, w) if vert else (bh_, h)
            if across_b > 1.4 * max(across_m, 18): continue          # grew over the next line
            if along_b < 0.5 * along_m or along_b > 1.6 * max(along_m, 20): continue   # a fragment, or several labels joined
            if plausible(cand): best = j; break
        if best is None: continue                         # nothing there: drop
        nt = norm_text(it['text']); key = (vert, int(best))
        if key in used:
            if any(norm_text(u) == nt or norm_text(u) in nt or nt in norm_text(u) for u in used[key]): continue    # the same text read twice
            res[k] = it                                   # two different texts share a group: keep the model's box for this one
            continue
        used[key] = [it['text']]
        res[k] = dict(it, box=[round(float(v), 1) for v in B[best]])
    return [res[k] for k in sorted(res)]

_TI_CACHE = {}
def _line_kernel(length, angle):
    k = np.zeros((length, length), np.uint8); c = length // 2
    dx, dy = np.cos(np.radians(angle)) * c, -np.sin(np.radians(angle)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k

def text_ink(gray, line_len=50, diag_len=60):
    """Dark pixels that are not part of long straight lines (what is left is mostly text, dots and small symbols).
    Long slanted lines (slopes, leaders, hatching) are taken out as well, so that a text that touches one is not joined to it."""
    key = (gray.__array_interface__['data'][0], gray.shape, line_len, diag_len)
    if key in _TI_CACHE: return _TI_CACHE[key]
    ink = (gray < 140).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)))
    lines |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len)))
    if diag_len:
        for ang in list(range(5, 90, 5)) + list(range(-85, 0, 5)):
            lines |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, _line_kernel(diag_len, ang))
    out = ink & (1 - cv2.dilate(lines, np.ones((3, 3), np.uint8)))
    _TI_CACHE.clear(); _TI_CACHE[key] = out
    return out

def snap_box(ti, box, pad=6, min_px=12):
    """Check a model box against the ink: no text ink in it -> None (wrong place); otherwise tighten the box around the ink."""
    H, W = ti.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]; x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    if x1 - x0 < 4 or y1 - y0 < 4: return None
    ys, xs = np.nonzero(ti[y0:y1, x0:x1])
    if len(xs) < min_px: return None
    return [x0 + float(np.percentile(xs, 1)), y0 + float(np.percentile(ys, 1)), x0 + float(np.percentile(xs, 99)) + 1, y0 + float(np.percentile(ys, 99)) + 1]

def clean_items(items, gray=None):
    """Remove wrong boxes, and the same text read twice (regions that overlap, or tiles that overlap). The more specific region wins.
    With the image: a box with no text ink in it is dropped, and the others are tightened around their ink before the size check."""
    norm = lambda t: ''.join(t.split()).lower()
    ti = text_ink(gray) if gray is not None else None
    kept = []
    for it in sorted(items, key=lambda i: PRIORITY.get(i['cls'], 9)):
        if 'angle' in it: kept.append(it) if not any(is_duplicate(k, it) for k in kept) else None; continue          # slanted writing: its box comes from its own ink
        if ti is not None:
            sb = snap_box(ti, it['box'])
            if sb is None: continue
            it = dict(it, box=[round(v, 1) for v in sb])
        if not plausible(it): continue
        if any(is_duplicate(k, it) for k in kept): continue      # same place, read twice
        kept.append(it)
    return kept
