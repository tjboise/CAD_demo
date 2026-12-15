"""CivilCADBench helpers: draw a DXF the way a CAD viewer does, draw the designers' CAD file, and score our DXF with the benchmark's own scorer."""
import os, re, sys, json, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'ccb'))
os.environ.setdefault('PYTHONUTF8', '1')
import ezdxf
import render as R
import score as SC

DATA = os.path.join(HERE, 'data')
FONT_CODE = re.compile(r'\\[fF][^;]*;')       # fonts switched inside a text that this machine may not have are dropped

def ccb_tasks():
    d = os.path.join(DATA, 'ccb')
    return sorted(os.listdir(d)) if os.path.isdir(d) else []

def render_dxf(src, out, w_mm, h_mm):
    R._setup_fonts(); d = ezdxf.readfile(src); R._substitute_fonts(d)
    R.render(d, out, dpi=110, extents=(0, 0, w_mm, h_mm), margin_mm=0)

def render_gt(task, out):
    R._setup_fonts(); d = ezdxf.readfile(os.path.join(DATA, 'ccb', task, 'gt', 'gt.dxf')); R._substitute_fonts(d)
    for sp in [d.modelspace()] + list(d.blocks):
        for e in sp:
            if e.dxftype() == 'MTEXT':
                try: e.text = FONT_CODE.sub('', e.text)
                except Exception: pass
    R.render(d, out, dpi=110, extents=(0, 0, 420, 297), margin_mm=0)

def score_task(task, dxf, workdir):
    """Score our DXF against the designers' file; write pred.png, gt.png and cmp.png into workdir and return the numbers."""
    sc = os.path.join(workdir, 'score'); os.makedirs(sc, exist_ok=True)
    SC.score(os.path.join(DATA, 'ccb', task, 'gt'), dxf, sc)
    for src, dst in (('pred_render.png', 'pred.png'), ('overlay.png', 'cmp.png')): shutil.copy(os.path.join(sc, src), os.path.join(workdir, dst))
    render_gt(task, os.path.join(workdir, 'gt.png'))
    j = json.load(open(os.path.join(sc, 'score.json'), encoding='utf-8')); g = j['geometry']['agnostic']['1.0']; tx = j['text']
    return dict(task=task, overall=round(j['overall'], 1), geo_p=round(g['precision'], 3), geo_r=round(g['recall'], 3), geo_f1=round(g['f1'], 3), text_f1=round(tx.get('f1', 0), 3))
