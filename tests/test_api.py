from io import BytesIO
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from document_assistant.api import create_app
from document_assistant.store import Store
from document_assistant.core import ABSTAIN


def test_api_empty_and_validation(tmp_path):
    c = TestClient(create_app(Store(tmp_path), generator=lambda *args: dict(ABSTAIN)))
    assert c.get("/health").json()["documents"] == 0
    assert (
        c.post("/ask", json={"question": "hello"}).json()["status"]
        == "insufficient_evidence"
    )
    assert c.post("/ask", json={"question": " " * 3}).status_code == 422
    assert (
        c.post("/ask", json={"question": "hello", "mode": "unknown"}).status_code == 422
    )
    assert c.get("/documents/not-an-id").status_code == 404
    assert c.post("/documents", files={"file": ("bad.pdf", b"bad")}).status_code == 400


def test_no_text_pdf_rejected(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    b = BytesIO()
    writer.write(b)
    c = TestClient(create_app(Store(tmp_path)))
    assert (
        c.post("/documents", files={"file": ("blank.pdf", b.getvalue())}).status_code
        == 400
    )

def test_multiple_documents_and_deduplication(tmp_path):
    from reportlab.pdfgen import canvas
    from document_assistant.core import validate_answer
    def pdf(text):
        stream=BytesIO();c=canvas.Canvas(stream);c.drawString(30,700,text);c.save();return stream.getvalue()
    def grounded(question,hits,url):
        hit=hits[0]
        return validate_answer({'answer':hit.text,'id':hit.id,'quote':hit.text},hits)
    c=TestClient(create_app(Store(tmp_path),generator=grounded))
    a=pdf('Replace the filter every thirty days.');b=pdf('The second manual says clean the tray weekly.')
    first=c.post('/documents',files={'file':('first.pdf',a)}).json()
    c.post('/documents',files={'file':('second.pdf',b)})
    c.post('/documents',files={'file':('first.pdf',a)})
    assert len(c.get('/documents').json())==2
    result=c.post('/ask',json={'question':'filter'}).json()
    assert result['status']=='answered'
    assert result['sources'][0]['document']==first['id']
    assert c.get('/documents/'+first['id']).content==a
