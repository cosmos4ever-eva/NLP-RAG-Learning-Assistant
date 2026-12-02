"""Personal learning-material upload and lifecycle routes."""
from pathlib import Path
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from parsing.parser import parse_single_file
from .store import get_personal_library


router = APIRouter()
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_SUFFIXES = {".pdf", ".pptx"}


@router.get("/status")
async def library_status():
    from parsing.parser import list_course_files
    from vector_search.retriever import ensure_fixed_course_index

    course_files = list_course_files()
    index_status = ensure_fixed_course_index() if course_files else {"built": False, "chunk_count": 0}
    return {
        "course": {
            "document_count": len(course_files),
            "documents": [{"filename": path.name} for path in course_files],
            "index": index_status,
        },
        "personal": get_personal_library().status(),
    }


@router.post("/personal/upload")
async def upload_personal_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 PDF 或 PPTX 文件")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="单个文件不能超过 10 MB")
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")

    # NamedTemporaryFile is avoided on Windows because pypdf needs to reopen it.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        temp_path = Path(handle.name)
        handle.write(content)
    try:
        parsed = parse_single_file(temp_path)
        if not parsed["chunks"]:
            raise HTTPException(status_code=400, detail="文件中没有提取到可检索文本")
        document = get_personal_library().add_document(filename, parsed["chunks"])
        return {"status": "ok", **document}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"个人资料解析失败: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)


@router.delete("/personal/{document_id}")
async def delete_personal_document(document_id: str):
    deleted = get_personal_library().delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="个人资料不存在或不属于当前会话")
    return {"status": "ok", "document_id": document_id}
