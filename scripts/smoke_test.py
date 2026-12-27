#!/usr/bin/env python3
"""Check a running deployment:  python scripts/smoke_test.py https://your-app.onrender.com

Standard library only. Uses a throwaway session and deletes it afterwards. Asks the model one
question, so it spends a little Gemini quota.
"""
import json
import sys
import urllib.error
import urllib.request
import uuid

FACT = "The smoke test code word is PINEAPPLE."


def sample_pdf() -> bytes:
    """A minimal one-page PDF containing FACT."""
    stream = f"BT /F1 12 Tf 50 750 Td ({FACT}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)


def main(base: str) -> int:
    session, stranger = str(uuid.uuid4()), str(uuid.uuid4())
    failures = []

    def call(path, sid=session, method="GET", body=None, content_type=None):
        request = urllib.request.Request(base + path, data=body, method=method)
        request.add_header("X-Session-ID", sid)
        if content_type:
            request.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, response.read().decode(errors="replace")
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode(errors="replace")

    def check(name, passed, detail=""):
        print("PASS" if passed else "FAIL", name, "" if passed else detail[:300])
        if not passed:
            failures.append(name)

    status, text = call("/health/ready")
    check("ready (storage, Gemini key, embedding model)", status == 200, text)
    status, text = call("/")
    check("frontend is served", status == 200 and "PDF Chat" in text, str(status))
    for path in ("/.env", "/app/config.py", "/docs", "/openapi.json"):
        status, _ = call(path)
        check(f"{path} is not exposed", status == 404, str(status))

    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="smoke.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + sample_pdf() + f"\r\n--{boundary}--\r\n".encode()
    try:
        status, text = call("/upload", method="POST", body=body,
                            content_type=f"multipart/form-data; boundary={boundary}")
        check("upload and indexing", status == 201, text)
        status, text = call("/chat", method="POST", content_type="application/json",
                            body=json.dumps({"question": "What is the smoke test code word?"}).encode())
        answer = json.loads(text) if status == 200 else {}
        check("Gemini answers from the document", "PINEAPPLE" in answer.get("answer", "").upper(), text)
        check("answer cites file and page", answer.get("sources") == [{"filename": "smoke.pdf", "pages": [1]}], text)
        status, text = call("/documents", sid=stranger)
        check("another session can't see it", status == 200 and json.loads(text) == {"documents": []}, text)
    finally:
        status, text = call("/session", method="DELETE")
        check("test data deleted", status == 200, text)

    print(f"\n{len(failures)} failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1].rstrip("/")))
