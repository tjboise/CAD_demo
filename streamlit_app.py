"""Scanned plan sheet -> CAD file. Streamlit page.

1. Upload a scanned sheet (image or PDF) and type your own Gemini API key.
2. The Visual agent draws boxes (notes, tables, title block). The boxes can be edited in the table.
3. The Text agent reads the text, the CAD agent rebuilds the sheet as a DXF file, which can be downloaded.
The key stays in the session of the browser tab; it is not written to disk.
"""
import io, os, sys, time, tempfile
import numpy as np, cv2
import streamlit as st
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pipe'))
import config, agents, cad
from llm import make_backend

COL = {'title_block': (220, 40, 40), 'table': (40, 90, 220), 'notes': (240, 140, 20), 'drawing': (30, 160, 60)}
CLASSES = ['title_block', 'table', 'notes']

st.set_page_config(page_title='Plan sheet to CAD', layout='wide')
st.title('Plan sheet to CAD')
st.caption('Upload a scanned plan sheet. The Visual agent finds the notes, tables and title block; the Text agent reads them; the CAD agent rebuilds the sheet as a DXF file.')

def load_image(up):
    data = up.read()
    if up.name.lower().endswith('.pdf'):
        import pymupdf
        doc = pymupdf.open(stream=data, filetype='pdf')
        pg = doc[0]; pix = pg.get_pixmap(dpi=config.RDPI, colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
    g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None: raise ValueError('The file could not be read as an image.')
    return g

def draw_overlay(gray, regions, items=()):
    S = 1700 / gray.shape[1]
    im = Image.fromarray(gray).convert('RGB').resize((int(gray.shape[1] * S), int(gray.shape[0] * S)))
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
    for g in regions:
        c = COL.get(g['cls'], (0, 0, 0)); dr.rectangle([v * S for v in g['box']], fill=c + (45,), outline=c + (255,), width=4)
    for it in items:
        b = [v * S for v in it['box']]; c = COL.get(it['cls'], (0, 0, 0))
        dr.rectangle([min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])], outline=c + (255,), width=1)
    return Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')

def render_dxf(path, w_mm, h_mm):
    """Draw the DXF the way a viewer would (black on white)."""
    import ezdxf
    from ezdxf.addons.drawing import matplotlib as ezmpl
    doc = ezdxf.readfile(path); out = path + '.png'
    ezmpl.qsave(doc.modelspace(), out, bg='#FFFFFF', fg='#000000', dpi=110, size_inches=(17, 17 * h_mm / w_mm))
    return open(out, 'rb').read()

with st.sidebar:
    st.header('Settings')
    key = st.text_input('Gemini API key', type='password', help='Your own key. It is used only for this session and is not stored.')
    model = st.selectbox('Model', list(config.MODELS))
    threads = st.slider('Parallel calls', 1, 8, config.THREADS)
    st.markdown('Cost of one sheet is shown after the run (about a few cents with Gemini 2.5 Flash).')

up = st.file_uploader('Scanned sheet (PNG, JPG, TIFF or PDF; first page)', type=['png', 'jpg', 'jpeg', 'tif', 'tiff', 'pdf'])
S = st.session_state

def backend():
    cfg = dict(config.MODELS[model]); cfg['api_key'] = key
    return make_backend(cfg)

if up is not None and st.button('1. Find the boxes (Visual agent)', type='primary', disabled=not key):
    try:
        gray = load_image(up)
        with st.spinner('Visual agent is looking at the sheet...'):
            log = []; t = time.perf_counter(); be = backend()
            vis = agents.visual_agent(be, gray, log)
        S.gray = gray
        S.regions = [dict(cls=g['cls'], x0=int(g['box'][0]), y0=int(g['box'][1]), x1=int(g['box'][2]), y1=int(g['box'][3])) for g in vis['regions']]
        S.vlog = log; S.vsec = time.perf_counter() - t; S.sheet_type = vis.get('sheet_type', ''); S.result = None
    except Exception as e:
        st.error(f'Failed: {str(e)[:400]}')
if not key: st.info('Type your Gemini API key in the sidebar to start.')

if 'regions' in S and S.get('gray') is not None:
    gray = S.gray; H, W = gray.shape
    left, right = st.columns([1, 2])
    with left:
        st.subheader('Boxes')
        st.caption(f'Sheet type: {S.get("sheet_type") or "-"}. Edit, add or delete rows (pixels at {config.RDPI} dpi; the sheet is {W} x {H}).')
        edited = st.data_editor(S.regions, num_rows='dynamic', use_container_width=True, key='regs',
                                column_config={'cls': st.column_config.SelectboxColumn('class', options=CLASSES, required=True),
                                               **{k: st.column_config.NumberColumn(k, min_value=0, step=1) for k in ('x0', 'y0', 'x1', 'y1')}})
        regs = []
        for r in edited:
            try:
                x0, y0, x1, y1 = [int(r[k]) for k in ('x0', 'y0', 'x1', 'y1')]
                if r['cls'] in CLASSES and abs(x1 - x0) >= 20 and abs(y1 - y0) >= 20:
                    regs.append(dict(cls=r['cls'], box=[min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]))
            except Exception: pass
        go = st.button('2. Read text and build the CAD file', type='primary', disabled=not (key and regs))
    with right:
        st.image(draw_overlay(gray, regs), caption='red: title block, blue: table, orange: notes. Everything else is read as text in the drawing.', use_container_width=True)
    if go:
        try:
            be = backend(); log = []; T = {}
            with st.spinner('Text agent is reading...'):
                t = time.perf_counter(); items, fields, nc = agents.text_agent(be, gray, regs, log, threads); T['text'] = time.perf_counter() - t
            with st.spinner('CAD agent is rebuilding the sheet...'):
                t = time.perf_counter(); segs = cad.vectorize(gray, items)
                path = os.path.join(tempfile.mkdtemp(), 'sheet.dxf'); cad.write_dxf(path, segs, items, H); T['cad'] = time.perf_counter() - t
                png = render_dxf(path, W / config.RDPI * 25.4, H / config.RDPI * 25.4)
                dxf = open(path, 'rb').read()
            tin = sum(x['tokens_in'] for x in log) + sum(x['tokens_in'] for x in S.vlog); tout = sum(x['tokens_out'] for x in log) + sum(x['tokens_out'] for x in S.vlog)
            S.result = dict(png=png, dxf=dxf, overlay=draw_overlay(gray, regs, items), n_lines=len(segs), n_texts=len(items), seconds=S.vsec + T['text'] + T['cad'],
                            calls=len(log) + len(S.vlog), cost=tin * be.price_in / 1e6 + tout * be.price_out / 1e6)
        except Exception as e:
            st.error(f'Failed: {str(e)[:400]}')

if S.get('result'):
    r = S.result
    st.divider(); st.subheader('Result')
    c = st.columns(4)
    c[0].metric('Lines', r['n_lines']); c[1].metric('Texts', r['n_texts']); c[2].metric('Time (s)', f"{r['seconds']:.0f}"); c[3].metric('Cost (USD)', f"{r['cost']:.3f}")
    st.download_button('Download DXF', r['dxf'], file_name='sheet.dxf', mime='application/dxf')
    a, b = st.columns(2)
    a.image(r['overlay'], caption='Boxes and the texts that were read', use_container_width=True)
    b.image(r['png'], caption='Rebuilt DXF', use_container_width=True)
