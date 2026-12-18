from fastapi import UploadFile
from fastapi.concurrency import run_in_threadpool
from pypdf import PdfReader


def clean_text(text: str) -> str:
    return text.replace("\x00", "")


def load_text_file(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as file:
        return clean_text(file.read())


def _pdf_text(reader: PdfReader) -> str:
    return clean_text("\n".join(page.extract_text() or "" for page in reader.pages))


def load_pdf_file(file_path: str) -> str:
    return _pdf_text(PdfReader(file_path))


async def load_uploaded_text_file(file: UploadFile) -> str:
    content = await file.read()
    return clean_text(content.decode("utf-8"))


async def load_uploaded_pdf_file(file: UploadFile) -> str:
    # Each upload already owns a separate seekable file.
    return await run_in_threadpool(lambda: _pdf_text(PdfReader(file.file)))
