# Plan sheet to CAD

A web page that rebuilds a scanned plan sheet as a DXF CAD file.

1. Upload a scanned sheet (image or PDF) and type your own Gemini API key in the sidebar.
2. The Visual agent draws boxes around the notes, tables and title block. The boxes can be edited.
3. The Text agent reads the text; the CAD agent rebuilds the lines and text as a DXF file for download.

The key is typed into the page and kept only in the session; it is not stored. Sample sheets and data are not part of this repository.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy
Streamlit Community Cloud: connect this repository, main file `streamlit_app.py`.
