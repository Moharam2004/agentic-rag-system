from io import BytesIO
from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter




def parse_and_chunk(file_bytes: bytes, filename: str)->list[Document]:
    """Extract text from PDF , DOCX , or TXT bytes and split into overlapping chunks."""
    ext = filename.lower().rsplit(",", 1)[-1]
    raw_docs: list[Document]  = []

    if ext == "pdf":
        reader = PdfReader(BytesIO(file_bytes))
        for page_num  ,page in enumerate(reader.pages  , start=1):
            text = page.extract_text()or ""
            if text.strip():
                raw_docs.append(
                    Document(
                        page_content=text,
                        metedata={"source": filename, "page" : page_num},
                    )
                )

    elif ext == "docx":
        doc = DocxDocument(BytesIO(file_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if full_text:
            raw_docs.append(
                Document(page_content=full_text , metadata={"source": filename , "page"  : 1})
            )
        elif ext in {"txt","md"}:
            text = file_bytes.decode("utf-8" , errors="ignore")
            if text.strip():
                raw_docs.append(
                    Document(page_content=text,metadata={"source":filename , "page" : 1})
                )
            else:
                raise ValueError(f"Unsupported file format: .{ext}")
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150,
                separators=["\n\n" , "\n" , " . "," ",""],
            )    
            return splitter.split_documents(raw_docs)