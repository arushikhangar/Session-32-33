from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = TextLoader("./data/company_info.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=10
)

chunks = splitter.split_documents(documents)

print("Total number of chunks created:", len(chunks))

print("Chunk 1")
print(chunks[0].page_content)

print("Chunk 2")
print(chunks[1].page_content)

print("Chunk 3")
print(chunks[2].page_content)
