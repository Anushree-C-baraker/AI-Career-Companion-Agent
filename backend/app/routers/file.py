import os
import re
import uuid

from fastapi import (
    APIRouter,
    Depends,
    UploadFile,
    File,
    HTTPException
)
from fastapi.responses import FileResponse, Response

from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.file import FileRecord
from app.models.user import User

from app.schemas.file import FileResponse as FileRecordSchema

from app.utils.auth import get_current_user


router = APIRouter(
    prefix="/files",
    tags=["File Management"]
)


UPLOAD_DIR = settings.get_upload_dir("files")


# ==========================================
# UPLOAD FILE
# ==========================================

@router.post(
    "/upload",
    response_model=FileRecordSchema
)
def upload_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="File name is missing"
        )

    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    max_bytes = max(1, settings.MAX_UPLOAD_MB) * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB."
        )

    raw_filename = os.path.basename(file.filename)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_filename)
    filename = f"{current_user.id}_{uuid.uuid4().hex[:8]}_{safe_name}"
    upload_dir = settings.get_upload_dir("files")

    file_path = os.path.join(
        upload_dir,
        filename
    )

    try:

        with open(file_path, "wb") as buffer:
            buffer.write(file_bytes)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Could not save file: {str(e)}"
        )

    file_record = FileRecord(
        filename=raw_filename,
        file_path=file_path,
        file_content=file_bytes,
        user_id=current_user.id,
        file_type=file.content_type
    )

    db.add(file_record)
    db.commit()
    db.refresh(file_record)

    return file_record


# ==========================================
# GET MY FILES
# ==========================================

@router.get(
    "/",
    response_model=list[FileRecordSchema]
)
def get_files(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    return db.query(FileRecord).filter(
        FileRecord.user_id == current_user.id
    ).all()


# ==========================================
# GET SINGLE FILE
# ==========================================

@router.get(
    "/{file_id}",
    response_model=FileRecordSchema
)
def get_file(
    file_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    file_record = db.query(FileRecord).filter(
        FileRecord.id == file_id,
        FileRecord.user_id == current_user.id
    ).first()

    if not file_record:
        raise HTTPException(
            status_code=404,
            detail="File not found"
        )

    return file_record


@router.get("/{file_id}/download")
def download_file(
    file_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    file_record = db.query(FileRecord).filter(
        FileRecord.id == file_id,
        FileRecord.user_id == current_user.id
    ).first()

    if not file_record:
        raise HTTPException(status_code=404, detail="File not found")

    if file_record.file_path and os.path.exists(file_record.file_path):
        return FileResponse(
            path=file_record.file_path,
            filename=file_record.filename,
            media_type=file_record.file_type or "application/octet-stream"
        )

    if file_record.file_content:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(file_record.filename or "file"))
        return Response(
            content=file_record.file_content,
            media_type=file_record.file_type or "application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'}
        )

    raise HTTPException(status_code=404, detail="Stored file content not found")