import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_FILES_PER_REQUEST = 50
CHUNK_SIZE = 1024 * 1024

app = FastAPI(title="File Drop")


@app.get("/", response_class=FileResponse)
async def home() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)) -> dict:
    if len(files) > MAX_FILES_PER_REQUEST:
        for upload in files:
            await upload.close()
        raise HTTPException(
            status_code=400,
            detail=f"You can upload up to {MAX_FILES_PER_REQUEST} files at a time.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    staged_files: list[tuple[Path, str, str, int]] = []
    saved_files: list[Path] = []
    completed = False

    try:
        for upload in files:
            if not upload.filename:
                raise HTTPException(status_code=400, detail="A file is missing its name.")

            endExpr = (upload.filename).rfind(".")
            fileExtension = (upload.filename)[endExpr:]
            fileNameInExplorer = upload.filename[:endExpr]
            temporary_path = UPLOAD_DIR / f".{fileNameInExplorer}{fileExtension}"
            staged_files.append(
                (temporary_path, f"{fileNameInExplorer}{fileExtension}", upload.filename, 0)
            )
            size = 0

            with temporary_path.open("xb") as destination:
                while True:
                    chunk = await upload.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{upload.filename} exceeds the 25 MB per-file limit.",
                        )
                    destination.write(chunk)

            staged_files[-1] = (
                temporary_path,
                staged_files[-1][1],
                upload.filename,
                size,
            )

        for temporary_path, stored_name, _, _ in staged_files:
            stored_path = UPLOAD_DIR / stored_name
            os.replace(temporary_path, stored_path)
            saved_files.append(stored_path)

        completed = True
        return {
            "files": [
                {"filename": filename, "size_bytes": size}
                for _, _, filename, size in staged_files
            ]
        }
    finally:
        for temporary_path, _, _, _ in staged_files:
            temporary_path.unlink(missing_ok=True)
        for upload in files:
            await upload.close()
        if not completed:
            for stored_path in saved_files:
                stored_path.unlink(missing_ok=True)
