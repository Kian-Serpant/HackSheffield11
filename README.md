# Hack Sheffield 11
Project
Team
hi its matt

## File Drop

A FastAPI web app for uploading multiple files. Uploaded files are stored in the
local `uploads/` directory using generated names, rather than user-provided
filenames.

### Run locally

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> in a browser. You can upload up to 10 files per
request, with a maximum size of 25 MB per file.