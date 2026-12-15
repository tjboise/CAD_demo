# Scanned drawing to DXF - demo

A web page (Streamlit) that rebuilds a scanned plan sheet as a DXF CAD file.

1. Select a drawing: a CivilCADBench page (scored against the designers' CAD file), an NJDOT sample sheet, or an upload.
2. The Visual agent draws boxes around notes, tables and the title block. The boxes can be adjusted with the mouse.
3. The Text agent reads the text, the CAD agent rebuilds lines and text as a DXF. CivilCADBench pages are scored with the benchmark's scorer (`ccb/`, MIT license).

## Key
Set `GEMINI_API_KEY` in the secrets of the deployment (Streamlit Community Cloud: App settings > Secrets, line `GEMINI_API_KEY = "..."`).
If there is no secret the page asks for a key and keeps it in the session only. Never commit a key.

## Run locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Data
`data/njdot/`: 10 NJDOT sample sheets (200 dpi). `data/ccb/`: 30 CivilCADBench level-1 pages (10 easy, 10 medium, 10 hard) with their ground truth.
