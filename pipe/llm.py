"""LLM backends with timing and token logging. All backends return (text, usage dict)."""
import base64, io, json, os, re, time, threading
import numpy as np, cv2

LOG_LOCK = threading.Lock()

def to_png(arr, quality=None):
    ok, buf = cv2.imencode('.png', arr)
    return buf.tobytes()

class Backend:
    name = 'base'
    price_in = 0.0      # USD per 1M input tokens
    price_out = 0.0
    def __init__(self, cfg):
        self.cfg = cfg
        self.price_in = cfg.get('price_in', 0.0)
        self.price_out = cfg.get('price_out', 0.0)
        self.name = cfg['name']
    def chat(self, image, prompt, max_tokens, schema=None):
        raise NotImplementedError

class OpenAICompat(Backend):
    """vLLM / any OpenAI-compatible server (the DGX Spark running Llama 4)."""
    def __init__(self, cfg):
        super().__init__(cfg)
        from openai import OpenAI
        self.client = OpenAI(base_url=cfg['base_url'], api_key=cfg.get('api_key') or os.environ.get(cfg.get('api_key_env', 'LLM_API_KEY'), 'EMPTY'),
                             timeout=cfg.get('timeout', 900))
        self.model = cfg['model']
    def chat(self, image, prompt, max_tokens, schema=None):      # schema: only Gemini uses it
        b64 = base64.b64encode(to_png(image)).decode()
        for attempt in range(8):          # server errors (503 etc.): wait and try again; the failed time is not counted
            t0 = time.perf_counter()
            try:
                r = self.client.chat.completions.create(
                    model=self.model, max_tokens=max_tokens, temperature=0,
                    messages=[{'role': 'user', 'content': [
                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                        {'type': 'text', 'text': prompt}]}])
                break
            except Exception as e:
                print('  model error, retry', attempt + 1, type(e).__name__, str(e)[:80], flush=True)
                if attempt == 7: raise
                time.sleep(60)
        dt = time.perf_counter() - t0
        u = r.usage
        return r.choices[0].message.content or '', dict(seconds=dt, tokens_in=u.prompt_tokens, tokens_out=u.completion_tokens,
                                                         finish=r.choices[0].finish_reason, server_retries=attempt)

class Gemini(Backend):
    def __init__(self, cfg):
        super().__init__(cfg)
        from google import genai
        self.client = genai.Client(api_key=cfg.get('api_key') or os.environ[cfg.get('api_key_env', 'GEMINI_API_KEY')])
        self.model = cfg['model']
        self.thinking_budget = cfg.get('thinking_budget', 0)
    def chat(self, image, prompt, max_tokens, schema=None):
        from google.genai import types
        kw = dict(response_mime_type='application/json', response_json_schema=schema) if schema else {}
        conf = types.GenerateContentConfig(max_output_tokens=max_tokens, temperature=0, **kw,
                                           thinking_config=types.ThinkingConfig(thinking_budget=self.thinking_budget))
        t0 = time.perf_counter()
        r = self.client.models.generate_content(
            model=self.model, config=conf,
            contents=[types.Part.from_bytes(data=to_png(image), mime_type='image/png'), prompt])
        dt = time.perf_counter() - t0
        um = r.usage_metadata
        tout = (um.candidates_token_count or 0) + (getattr(um, 'thoughts_token_count', 0) or 0)
        fin = str(r.candidates[0].finish_reason) if r.candidates else 'none'
        return r.text or '', dict(seconds=dt, tokens_in=um.prompt_token_count, tokens_out=tout, finish=fin)

class Mock(Backend):
    """Stand-in for tests: answers from the PDF text layer. Used only to test the code, never for results."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.oracle = cfg['oracle']      # callable(image_id, prompt)->str
    def chat(self, image, prompt, max_tokens, schema=None):
        t0 = time.perf_counter()
        txt = self.oracle(image, prompt)
        return txt, dict(seconds=time.perf_counter() - t0, tokens_in=len(prompt) // 4 + 1500, tokens_out=len(txt) // 4, finish='stop')

def make_backend(cfg):
    return {'openai': OpenAICompat, 'gemini': Gemini, 'mock': Mock}[cfg['type']](cfg)

def parse_json(txt):
    """Return dict. Tries strict JSON, then salvages complete items from a cut-off answer."""
    m = re.search(r'\{.*\}', txt, re.S)
    if m:
        try: return json.loads(m.group(0)), False
        except Exception: pass
    items = []
    for mm in re.finditer(r'\{[^{}]*"text"[^{}]*\}', txt, re.S):
        try: items.append(json.loads(mm.group(0)))
        except Exception: pass
    return {'items': items}, True
