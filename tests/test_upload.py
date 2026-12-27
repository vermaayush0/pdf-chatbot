"""Upload pipeline: validation, scanned/empty/corrupt/partial PDFs, secure saving."""
import io
import os

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from tests.conftest import MANUAL, SESSION_A


def _image_page(c):
    c.drawImage(ImageReader(Image.new("RGB", (400, 300), "white")), 50, 400, 400, 300)
    c.showPage()


def _pdf(pages) -> bytes:
    """pages: list of 'text:<str>' or 'image'."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for p in pages:
        if p == "image":
            _image_page(c)
        else:
            c.drawString(50, 800, p.removeprefix("text:"))
            c.showPage()
    c.save()
    return buf.getvalue()


def _zero_pages() -> bytes:
    buf = io.BytesIO()
    PdfWriter().write(buf)
    return buf.getvalue()


def _encrypted() -> bytes:
    w = PdfWriter()
    for page in PdfReader(io.BytesIO(MANUAL)).pages:
        w.add_page(page)
    w.encrypt("secret")
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def upload(client, name="doc.pdf", data=MANUAL, ctype="application/pdf"):
    return client.post("/upload", files={"file": (name, data, ctype)})


def err_code(resp):
    return resp.json()["error"]["code"]


def test_success_reports_filename_pages_and_text_status(client):
    r = upload(client, "manual.pdf")
    assert r.status_code == 201
    body = r.json()
    assert body["filename"] == "manual.pdf" and body["pages"] == 3
    assert body["text_status"] == "complete" and body["pages_with_text"] == 3
    assert body["pages_without_text"] == [] and body["warning"] is None
    assert body["text_characters"] > 50


def test_partially_scanned_pdf_is_accepted_with_warning(client):
    r = upload(client, "mixed.pdf", _pdf(["text:Warranty is 24 months", "image", "text:Support info", "image"]))
    assert r.status_code == 201
    body = r.json()
    assert body["pages"] == 4 and body["pages_with_text"] == 2
    assert body["text_status"] == "partial" and body["pages_without_text"] == [2, 4]
    assert "pages 2, 4" in body["warning"]


def test_fully_scanned_pdf_gets_specific_error(client):
    r = upload(client, "scan.pdf", _pdf(["image", "image"]))
    assert r.status_code == 422 and err_code(r) == "scanned_pdf"
    assert "OCR" in r.json()["error"]["message"]


def test_blank_and_zero_page_pdfs_are_distinct_from_scanned(client):
    blank = upload(client, "blank.pdf", _pdf(["text:", "text:"]))
    assert blank.status_code == 422 and err_code(blank) == "no_extractable_text"
    assert "blank" in blank.json()["error"]["message"]
    zero = upload(client, "zero.pdf", _zero_pages())
    assert zero.status_code == 422 and "no pages" in zero.json()["error"]["message"]


def test_corrupted_and_encrypted_pdfs(client):
    assert err_code(upload(client, "cut.pdf", MANUAL[: len(MANUAL) // 2])) == "invalid_file"
    assert err_code(upload(client, "junk.pdf", b"%PDF-1.7\n" + b"\x00\xff" * 300)) == "invalid_file"
    enc = upload(client, "locked.pdf", _encrypted())
    assert enc.status_code == 400 and err_code(enc) == "password_protected"


def test_type_validation(client):
    assert err_code(upload(client, "a.pdf", MANUAL, "image/png")) == "unsupported_media_type"
    assert upload(client, "a.pdf", MANUAL, "image/png").status_code == 415
    assert upload(client, "b.pdf", MANUAL, "application/octet-stream").status_code == 201  # lenient types
    assert upload(client, "c.exe", MANUAL).status_code == 400  # wrong extension
    assert upload(client, "d.pdf", b"MZ\x90\x00 not a pdf").status_code == 400  # wrong magic bytes


def test_size_limit_both_paths(client):
    """1 MB limit: slightly over is caught while streaming, far over is rejected from Content-Length."""
    slightly_over = b"%PDF-1.4\n" + b"0" * int(1.5 * 1024 * 1024)
    far_over = b"%PDF-1.4\n" + b"0" * (3 * 1024 * 1024)
    for data in (slightly_over, far_over):
        r = upload(client, "big.pdf", data)
        assert r.status_code == 413 and err_code(r) == "file_too_large"


def test_files_are_saved_securely(client, settings):
    r = upload(client, "../../etc/passwd.pdf")
    assert r.status_code == 201
    info = r.json()
    assert info["filename"] == "passwd.pdf"  # path components stripped
    saved = list((settings.upload_dir / SESSION_A).iterdir())
    assert [f.name for f in saved] == [f"{info['id']}.pdf"]  # server-generated name, inside upload dir
    if os.name == "posix":
        assert saved[0].stat().st_mode & 0o777 == 0o600  # owner-only
    assert not (settings.upload_dir.parent / "etc").exists()


def test_failed_uploads_leave_no_files_behind(client, settings):
    for name, data in [("scan.pdf", _pdf(["image"])), ("cut.pdf", MANUAL[:500]), ("x.pdf", b"nope")]:
        assert upload(client, name, data).status_code >= 400
    assert list((settings.upload_dir / SESSION_A).glob("*")) == []  # neither .part temp files nor orphaned PDFs
    assert client.get("/documents").json()["documents"] == []


def test_failed_upload_does_not_pollute_index_and_later_uploads_work(client):
    upload(client, "scan.pdf", _pdf(["image"]))
    assert upload(client, "ok.pdf").status_code == 201
    assert len(client.get("/documents").json()["documents"]) == 1
