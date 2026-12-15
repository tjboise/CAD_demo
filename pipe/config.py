"""Settings of the pipeline. No keys are stored here: the Gemini key is typed into the page."""
RDPI = 200          # scan resolution used for the CAD agent
LLM_DPI = 150       # resolution of the crops sent to the model
TILE = 1500         # max side of a crop sent to the model (px, at LLM_DPI)
OVERLAP = 100
MAX_TOKENS_TEXT = 6000
MAX_TOKENS_VISUAL = 1500
THREADS = 4

MODELS = {
    # Prices: Google list price (USD per 1M tokens); check before reporting.
    'gemini-2.5-flash': dict(type='gemini', name='gemini-2.5-flash', model='gemini-2.5-flash', thinking_budget=0, price_in=0.30, price_out=2.50),
    'gemini-2.5-pro': dict(type='gemini', name='gemini-2.5-pro', model='gemini-2.5-pro', thinking_budget=128, price_in=1.25, price_out=10.00),
}
