from mineru_rag.vector_store import VectorStore

def main():
    store = VectorStore()
    store.delete_by_source("scripts/attention.pdf")


if __name__ == "__main__":
    main()
