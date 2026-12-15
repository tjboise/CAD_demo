"""Scanned drawing to DXF - demo (Streamlit).

Select a drawing (CivilCADBench page, NJDOT sample sheet, or an upload) -> the Visual agent draws boxes ->
the boxes can be adjusted with the mouse -> the Text agent reads the text and the CAD agent rebuilds the sheet as a DXF.
CivilCADBench pages are scored against the designers' CAD file. The Gemini key is read from the secrets of the deployment
(GEMINI_API_KEY); if there is none, it is asked for on the page and kept in the session only.
"""
import base64, os, sys, time, tempfile, uuid
import numpy as np, cv2, pymupdf
import streamlit as st
import streamlit.components.v1 as components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'pipe'))
import config, agents, cad
from llm import make_backend
import ccb_tools

DATA = os.path.join(HERE, 'data')
NJDOT = [33, 35, 43, 49, 57, 59, 60, 62, 65, 69]
CCB = ccb_tools.ccb_tasks()
editor = components.declare_component('box_editor', path=os.path.join(HERE, 'box_editor'))

st.set_page_config(page_title='Drawing to DXF', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>
header[data-testid="stHeader"], footer, #MainMenu {display:none}
.stApp {background:#f4f6f9; color:#1d2733}
.block-container {max-width:1500px; padding:0 18px 30px}
.hdr {background:#14365d; color:#fff; padding:14px 24px; font-size:20px; font-weight:600; margin:0 -18px 18px; width:calc(100% + 36px)}
div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border:1px solid #dde3ea; border-radius:8px}
.h2 {font-size:15px; margin:0 0 6px; color:#14365d; text-transform:uppercase; letter-spacing:.04em; font-weight:600}
.muted {color:#6b7a8a; font-size:13px}
.legend span {display:inline-block; margin-right:14px; font-size:12px}
.legend i {display:inline-block; width:12px; height:12px; margin-right:4px; vertical-align:-2px}
table.stats {border-collapse:collapse; width:100%; font-size:13px}
table.stats td {border-bottom:1px solid #e3e8ee; padding:6px 8px} table.stats td:first-child {color:#4a5a6a; width:55%}
.stButton > button[kind="primary"], .stDownloadButton > button {background:#14365d; color:#fff; border:0; border-radius:5px}
.stButton > button[kind="primary"]:disabled {background:#98a6b5}
label p {font-size:13px; color:#4a5a6a}
</style><div class="hdr">Scanned drawing to DXF &ndash; demo</div>''', unsafe_allow_html=True)

def secret(name):
    try: v = st.secrets.get(name)
    except Exception: v = None
    return v or os.environ.get(name) or ''

LABELS = {'gemini-2.5-flash': 'Gemini 2.5 Flash (API)', 'gemini-2.5-pro': 'Gemini 2.5 Pro (API)', 'llama4': 'Llama 4 Scout (own server)'}
def available_models():
    """Gemini needs a key; Llama 4 needs the address of the research team's server. Models without their secret are not offered."""
    out = [m for m in config.MODELS if m.startswith('gemini')] if secret('GEMINI_API_KEY') else []
    if secret('LLAMA_URL'): out.insert(0, 'llama4')
    return out

S = st.session_state
S.setdefault('job', None)

def to_png_b64(gray, width=1500):
    s = width / gray.shape[1]
    ok, buf = cv2.imencode('.png', cv2.resize(gray, (width, int(gray.shape[0] * s)), interpolation=cv2.INTER_AREA))
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode()

def pdf_to_gray(path_or_bytes):
    doc = pymupdf.open(path_or_bytes) if isinstance(path_or_bytes, str) else pymupdf.open(stream=path_or_bytes, filetype='pdf')
    pix = doc[0].get_pixmap(dpi=config.RDPI, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()

def backend(model, key):
    cfg = dict(config.MODELS[model])
    if model == 'llama4': cfg.update(base_url=secret('LLAMA_URL'), model=secret('LLAMA_MODEL') or cfg['model'], api_key=secret('LLAMA_API_KEY'), timeout=900)
    else: cfg['api_key'] = key
    return make_backend(cfg)

def finish(job, regs, threads, key):
    """Step 2: Text agent and CAD agent on the (adjusted) boxes; DXF picture; for CivilCADBench pages, the score."""
    be = backend(job['model'], key); log = []; T = {}; gray = job['gray']; H, W = gray.shape
    regs = [dict(cls=g['cls'], box=g['box']) for g in regs]
    with st.status('Reading text in the boxes (Text agent)...', expanded=False) as s:
        t = time.perf_counter(); items, fields, nc = agents.text_agent(be, gray, regs, log, threads); T['text_s'] = time.perf_counter() - t
        s.update(label='Rebuilding the CAD file (CAD agent)...')
        t = time.perf_counter(); segs = cad.vectorize(gray, items)
        d = tempfile.mkdtemp(); path = os.path.join(d, 'sheet.dxf'); cad.write_dxf(path, segs, items, H); T['cad_s'] = time.perf_counter() - t
        res = dict(png=None, gt=None, cmp=None, ccb=None)
        if job['task']:
            s.update(label="Scoring against the designers' CAD file...")
            res['ccb'] = ccb_tools.score_task(job['task'], path, d)
            res['png'], res['gt'], res['cmp'] = [open(os.path.join(d, n), 'rb').read() for n in ('pred.png', 'gt.png', 'cmp.png')]
        else:
            s.update(label='Drawing the DXF for the preview...')
            ccb_tools.render_dxf(path, os.path.join(d, 'pred.png'), W / config.RDPI * 25.4, H / config.RDPI * 25.4)
            res['png'] = open(os.path.join(d, 'pred.png'), 'rb').read()
        s.update(label='Done', state='complete')
    first = not job['first_done']
    tin = sum(x['tokens_in'] for x in log) + (job['v_in'] if first else 0); tout = sum(x['tokens_out'] for x in log) + (job['v_out'] if first else 0)
    vs = job['visual_s'] if first else 0.0
    res.update(dxf=open(path, 'rb').read(), regions=[g['cls'] for g in regs], total_s=round(vs + sum(T.values()), 1),
               seconds=dict(visual_s=round(vs, 1), **{k: round(v, 1) for k, v in T.items()}), calls=len(log) + (job['v_calls'] if first else 0),
               tokens_in=tin, tokens_out=tout, cost_usd=round(tin * be.price_in / 1e6 + tout * be.price_out / 1e6, 4), n_lines=len(segs), n_texts=len(items))
    job.update(first_done=True, items=items, result=res, regions=regs, rev=job['rev'] + 1)

# ---------------------------------------------------------------- layout: left column (1. page, 2. model), right column (progress, result)
left, right = st.columns([1, 3.6], gap='medium')
with left:
    with st.container(border=True):
        st.markdown('<div class="h2">1. Select a drawing page</div>', unsafe_allow_html=True)
        src = st.selectbox('Source', ['CivilCADBench pages (the designers\' CAD file is the ground truth)', 'NJDOT sample sheets (no ground truth, so no comparison)'])
        is_sample = src.startswith('NJDOT')
        task = page = thumb = None
        if is_sample:
            page = st.selectbox('Sheet', NJDOT, format_func=lambda p: f'Sample sheet {NJDOT.index(p) + 1} (PDF page {p})', label_visibility='collapsed')
            thumb = os.path.join(DATA, 'njdot', f'thumb_{page}.png')
        else:
            c1, c2 = st.columns([1, 1.4])
            level = c1.selectbox('Level', ['All levels', 'Easy', 'Medium', 'Hard'], label_visibility='collapsed')
            tl = [t for t in CCB if level == 'All levels' or f'-{level.lower()}-' in t]
            task = c2.selectbox('Page', tl, label_visibility='collapsed')
            st.markdown(f'<div class="muted">{len(tl)} pages</div>', unsafe_allow_html=True)
            if task: thumb = os.path.join(DATA, 'ccb', task, 'thumb.png')
        up = st.file_uploader('or upload your own scan (PNG / JPG; no ground truth, so no comparison)', type=['png', 'jpg', 'jpeg'])
        if up is not None: st.image(up)
        elif thumb and os.path.exists(thumb): st.image(thumb)
    with st.container(border=True):
        st.markdown('<div class="h2">2. Select the model</div>', unsafe_allow_html=True)
        models = available_models(); key = secret('GEMINI_API_KEY')
        if models:
            model = st.selectbox('Model', models, label_visibility='collapsed', format_func=lambda m: LABELS.get(m, m))
        else:
            model = st.selectbox('Model', [m for m in config.MODELS if m.startswith('gemini')], label_visibility='collapsed', format_func=lambda m: LABELS.get(m, m))
            key = st.text_input('Gemini API key (kept in this session only)', type='password')
        ready = bool(key) if model.startswith('gemini') else True
        threads = st.number_input('Parallel requests', 1, 8, 4)
        st.markdown('<div class="muted">Llama 4 runs on the research team\'s own device and takes several minutes per sheet. Gemini uses a paid API and takes under a minute.</div>', unsafe_allow_html=True)
        review = st.checkbox('Let me adjust the boxes before the text is read', value=True)
        run = st.button('Run the agents', type='primary', use_container_width=True, disabled=not ready)

if run:
    try:
        if up is not None: gray = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE); tk = None; label = up.name
        elif is_sample: gray = cv2.imread(os.path.join(DATA, 'njdot', f'sheet_{page}.png'), 0); tk = None; label = f'Sample sheet, PDF page {page}'
        else: gray = pdf_to_gray(os.path.join(DATA, 'ccb', task, 'input.pdf')); tk = task; label = f'CivilCADBench {task}'
        if gray is None: raise ValueError('The picture could not be read.')
        with right:
            with st.status('Finding regions (Visual agent)...', expanded=False) as s:
                log = []; t = time.perf_counter(); vis = agents.visual_agent(backend(model, key), gray, log); vs = time.perf_counter() - t
                s.update(label='Boxes found', state='complete')
        regs = [dict(cls=g['cls'], box=[int(v) for v in g['box']]) for g in vis['regions']]
        S.job = dict(id=uuid.uuid4().hex[:10], gray=gray, task=tk, model=model, label=label, regions=regs, items=[], result=None, rev=0, first_done=False,
                     visual_s=vs, v_in=sum(x['tokens_in'] for x in log), v_out=sum(x['tokens_out'] for x in log), v_calls=len(log), sheet_type=vis.get('sheet_type', ''))
        if not review:
            finish(S.job, regs, int(threads), key)
        st.rerun()
    except Exception as e:
        with right: st.error(f'Failed: {str(e)[:500]}')

with right:
    job = S.job
    if job:
        with st.container(border=True):
            st.markdown('<div class="h2">Result</div>', unsafe_allow_html=True)
            st.markdown('<div class="legend"><span><i style="background:#dc2828"></i>Title block</span><span><i style="background:#285adc"></i>Table</span><span><i style="background:#f08c14"></i>Notes</span><span><i style="background:#1ea03c"></i>Text outside the boxes (read automatically)</span></div>', unsafe_allow_html=True)
            st.markdown('<div class="muted" style="margin:6px 0">Adjust the boxes: drag a box to move it, drag its corner squares to resize it, drag on an empty place to draw a new box of the type chosen below. When the boxes are right, press the button below: only then are the Text agent and the CAD agent run on these boxes.</div>', unsafe_allow_html=True)
            H, W = job['gray'].shape
            val = editor(run=job['id'], rev=job['rev'], image=to_png_b64(job['gray']), size=[W, H], regions=job['regions'], items=job['items'] if job['result'] else [], key='editor', default=None)
            cur = val['regions'] if val and val.get('run') == job['id'] else job['regions']
            again = st.button('Run Text and CAD agents again with these boxes' if job['result'] else 'Run Text and CAD agents with these boxes', type='primary', disabled=not (ready and cur))
            if again:
                try:
                    finish(job, [dict(cls=g['cls'], box=[int(v) for v in g['box']]) for g in cur if g['box'][2] - g['box'][0] >= 20 and g['box'][3] - g['box'][1] >= 20], int(threads), key)
                    st.rerun()
                except Exception as e:
                    st.error(f'Failed: {str(e)[:500]}')
            r = job['result']
            if r:
                a, b = st.columns(2)
                rows = [['Total time', f"{r['total_s']} s"], ['&nbsp;&nbsp;find regions / read text / CAD', f"{r['seconds']['visual_s']} / {r['seconds']['text_s']} / {r['seconds']['cad_s']} s"], ['Model calls', r['calls']],
                        ['Tokens in / out', f"{r['tokens_in']:,} / {r['tokens_out']:,}"], ['Cost (API)', f"${r['cost_usd']}"], ['Regions found', ', '.join(r['regions'])], ['CAD lines / text items', f"{r['n_lines']} / {r['n_texts']}"]]
                a.markdown('<div class="h2">Run statistics</div><table class="stats">' + ''.join(f'<tr><td>{x}</td><td>{y}</td></tr>' for x, y in rows) + '</table>', unsafe_allow_html=True)
                b.markdown('<div class="h2">Output</div>', unsafe_allow_html=True)
                b.download_button('Download DXF', r['dxf'], file_name=f"sheet_{job['id']}.dxf", mime='application/dxf', type='primary')
                b.markdown('<div class="muted" style="margin-top:8px">The DXF has the lines on one layer and the text on layers by region type (title block, table, notes; text outside these boxes is on the TEXT layer).</div>', unsafe_allow_html=True)
                if not r['ccb']:
                    st.markdown('<div class="h2" style="margin-top:14px">DXF preview</div><div class="muted">The DXF drawn as a CAD viewer shows it (lines and text).</div>', unsafe_allow_html=True)
                    st.image(r['png'], use_container_width=True)
                else:
                    c = r['ccb']
                    st.markdown('<div class="h2" style="margin-top:14px">Comparison with the designers\' CAD file (benchmark scorer)</div>', unsafe_allow_html=True)
                    g1, g2 = st.columns(2)
                    g1.markdown('<div class="muted">Designers\' CAD file (ground truth)</div>', unsafe_allow_html=True); g1.image(r['gt'], use_container_width=True)
                    g2.markdown('<div class="muted">Our DXF, drawn the same way</div>', unsafe_allow_html=True); g2.image(r['png'], use_container_width=True)
                    st.markdown('<div class="muted" style="margin-top:10px">Comparison: grey matched, red missed, blue extra</div>', unsafe_allow_html=True); st.image(r['cmp'], use_container_width=True)
                    rows = [['Page', c['task']], ['Geometry precision / recall', f"{c['geo_p']} / {c['geo_r']}"], ['Geometry F1 (within 1 mm)', c['geo_f1']], ['Text F1', c['text_f1']], ['Total page score (0 to 100)', c['overall']]]
                    st.markdown('<table class="stats" style="max-width:460px">' + ''.join(f'<tr><td>{x}</td><td>{y}</td></tr>' for x, y in rows) + '</table>', unsafe_allow_html=True)
                    st.markdown('<div class="muted">The total score also gives 40% to the benchmark\'s nine layers and 15% to dimension objects. Our file has neither, so the total is low even when the lines are right; read the geometry and text rows.</div>', unsafe_allow_html=True)
    else:
        st.info('Select a drawing on the left and press "Run the agents".' + ('' if ready else ' Type your Gemini API key first.'))
