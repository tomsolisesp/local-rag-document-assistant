"""Local PDF collection, content-addressed IDs and atomic persistence."""

from dataclasses import asdict
from pathlib import Path
from threading import RLock
from io import BytesIO
import hashlib, json, os, tempfile
from pypdf import PdfReader
from .core import Passage, chunks


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()

    def documents(self):
        with self.lock:
            return [json.loads(p.read_text()) for p in sorted(self.root.glob("*.json"))]

    def passages(self):
        return [Passage(**p) for d in self.documents() for p in d["passages"]]

    def add(self, data, name):
        if len(data) > 10 * 1024 * 1024 or not data.startswith(b"%PDF-"):
            raise ValueError("Upload a PDF no larger than 10 MB")
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 300:
            raise ValueError("Use an unencrypted PDF with at most 300 pages")
        digest = hashlib.sha256(data).hexdigest()
        passages = []
        for page, obj in enumerate(reader.pages, 1):
            text = obj.extract_text() or ""
            if len(text) > 200000:
                raise ValueError("Page text exceeds extraction limit")
            for i, chunk in enumerate(chunks(text)):
                passages.append(Passage(f"{digest}:{page}:{i}", digest, page, chunk))
        if not passages:
            raise ValueError("No readable text. Scanned PDFs require OCR first.")
        record = {
            "id": digest,
            "name": Path(name).name,
            "pages": len(reader.pages),
            "passages": [asdict(p) for p in passages],
        }
        with self.lock:
            for suffix, value in [
                (".pdf", data),
                (".json", json.dumps(record).encode()),
            ]:
                with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
                    f.write(value)
                    tmp = f.name
                os.replace(tmp, self.root / (digest + suffix))
        return record
