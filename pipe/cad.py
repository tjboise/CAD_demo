"""CAD agent: no model. Erase the text read by the Text agent, trace the linework, write DXF with that text."""
import math
import numpy as np, cv2, ezdxf
import config
from skimage.morphology import skeletonize
from skimage.measure import approximate_polygon
from skan import Skeleton

def vectorize(gray, text_items, pad=3):
    """Trace the lines. Text is erased by its own strokes inside its box, not by the whole rectangle,
    so a line that runs under or through a text box stays."""
    import agents
    bw = (gray < 140).astype(np.uint8)
    er = bw.copy()
    if text_items:
        H, W = gray.shape
        strokes = cv2.dilate(agents.text_ink(gray, line_len=80, diag_len=0), np.ones((3, 3), np.uint8))   # ink that is not part of a long straight line
        for it in text_items:
            if 'poly' in it:                                # slanted writing: only its own strokes inside its slanted rectangle
                m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.array(it['poly'], np.int32)], 1); m = cv2.dilate(m, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
                er &= (1 - (strokes.astype(np.uint8) & m)).astype(np.uint8); continue
            x0, y0, x1, y1 = [int(round(v)) for v in it['box']]
            x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
            if x1 > x0 and y1 > y0: er[y0:y1, x0:x1] &= (1 - strokes[y0:y1, x0:x1]).astype(np.uint8)
    sk = skeletonize(er > 0)
    S_ = Skeleton(sk, keep_images=False)
    segs = []
    for i in range(S_.n_paths):
        c = S_.path_coordinates(i)[:, ::-1].astype(float)
        if len(c) >= 2:
            p = approximate_polygon(c, 1.2)
            for a, b in zip(p[:-1], p[1:]):
                if np.hypot(*(b - a)) >= 2.0: segs.append((a[0], a[1], b[0], b[1]))
    return segs

CHARW = {**{ch: 0.3 for ch in " il1.,:;'|!"}, **{ch: 0.45 for ch in "ftrjI()[]-/"}, **{ch: 0.85 for ch in "MWmw"}}      # width of a letter in letter heights (the others 0.62)

def text_sizes(items):
    """Height of each text in pixels. A box is only as high as the letters in it (capitals, small letters, commas), so the same print gives boxes of different heights.
    Texts of one block (a notes box, a table, the title block) take the block's usual height; texts of the drawing are put into groups of similar height."""
    import numpy as np
    raw = []
    for it in items:
        if 'angle' in it: raw.append(min(it['size'], 2.2 * it['length'] / max(4, len(it['text'])))); continue
        x0, y0, x1, y1 = it['box']; w, h = x1 - x0, y1 - y0
        vertical = h > 1.5 * w and len(it['text']) > 2
        raw.append(min(w if vertical else h, 2.2 * (h if vertical else w) / max(4, len(it['text']))))      # the writing cannot be higher than its length allows
    out = list(raw)
    boxes = [None if 'angle' in it else it['box'] for it in items]
    pitch = [None] * len(items)
    for k, b in enumerate(boxes):
        if b is None: continue
        w, h = b[2] - b[0], b[3] - b[1]
        if h > 1.5 * w and len(items[k]['text']) > 2: continue
        for j, o in enumerate(boxes):
            if j == k or o is None: continue
            if min(b[2], o[2]) - max(b[0], o[0]) < 0.3 * min(w, o[2] - o[0]): continue
            d = o[1] - b[1]
            if d > 0.5 * h and (pitch[k] is None or d < pitch[k]): pitch[k] = d
    groups = {}
    for k, it in enumerate(items):
        if it.get('cls') != 'drawing': groups.setdefault((it.get('cls'), it.get('ri')), []).append(k)
    for ks in groups.values():
        if len(ks) < 3: continue
        med = float(np.median([raw[k] for k in ks]))
        lo = 0.4 if items[ks[0]].get('cls') == 'notes' else 0.6       # in a block of notes the first line of an item is not smaller than the others
        ps = [pitch[k] for k in ks if pitch[k]]
        gsize = min(med, 0.65 * float(np.median(ps))) if len(ps) >= 3 else med     # letters fill about two thirds of the line distance
        for k in ks:
            if lo * med <= raw[k] <= 1.6 * med: out[k] = gsize          # a heading or a big title keeps its own size
    dk = sorted((k for k, it in enumerate(items) if it.get('cls') == 'drawing'), key=lambda k: raw[k])
    cl = []
    for k in dk:
        if cl and raw[k] <= 1.25 * raw[cl[-1][0]]: cl[-1].append(k)
        else: cl.append([k])
    for c in cl:
        med = float(np.median([raw[k] for k in c]))
        for k in c: out[k] = med
    for k in range(len(items)):          # a text is not higher than its distance to the next line below it
        if pitch[k]: out[k] = min(out[k], max(0.6 * out[k], 0.8 * pitch[k]))
    return out

def write_dxf(path, segs, text_items, H, dpi=config.RDPI):
    mm = 25.4 / dpi
    doc = ezdxf.new('R2010', setup=True); doc.units = 4
    LAYER = {'drawing': 'TEXT', 'table': 'TABLES', 'notes': 'NOTES', 'title_block': 'TITLE_BLOCK'}
    for n in ['LINES'] + sorted(set(LAYER.values())): doc.layers.add(n, color=7)
    msp = doc.modelspace()
    for x0, y0, x1, y1 in segs:
        msp.add_line((x0 * mm, (H - y0) * mm), (x1 * mm, (H - y1) * mm), dxfattribs={'layer': 'LINES'})
    sizes = text_sizes(text_items)
    for it, size in zip(text_items, sizes):
        if 'angle' in it:                                   # slanted writing: placed at its start, turned by its angle
            from ezdxf.enums import TextEntityAlignment
            t = msp.add_text(it['text'], height=size * 0.72 * mm, dxfattribs={'layer': LAYER.get(it.get('cls'), 'TEXT'), 'rotation': -it['angle']})
            t.set_placement((it['start'][0] * mm, (H - it['start'][1]) * mm), align=TextEntityAlignment.MIDDLE_LEFT)
            continue
        x0, y0, x1, y1 = it['box']; w, h = x1 - x0, y1 - y0
        vertical = h > 1.5 * w and len(it['text']) > 2
        ch = size * 0.72 * mm
        if ch <= 0: continue
        wf = 1.0
        if not vertical:                                     # the text is stretched or squeezed to the width of its box
            est = sum(CHARW.get(ch_, 0.62) for ch_ in it['text']) * ch
            if est > 0: wf = min(1.4, max(0.55, (x1 - x0) * mm / est))
        t = msp.add_text(it['text'], height=ch, dxfattribs={'layer': LAYER.get(it.get('cls'), 'TEXT'), 'rotation': 90 if vertical else 0, 'width': wf})
        if vertical: t.set_placement(((x1 - (x1 - x0) * 0.15) * mm, (H - y1) * mm))
        else: t.set_placement((x0 * mm, (H - y1 + (y1 - y0) * 0.12) * mm))
    doc.saveas(path)
    return len(segs), len(text_items)
