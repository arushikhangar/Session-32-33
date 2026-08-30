from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader

pdf_loader = PyPDFLoader("./data/sample.pdf")
pdf_documents = pdf_loader.load()

print("Number of PDF pages loaded:", len(pdf_documents))

url = "https://en.wikipedia.org/wiki/Artificial_intelligence"

web_loader = WebBaseLoader(url)
web_documents = web_loader.load()

print("Number of website documents loaded:", len(web_documents))
