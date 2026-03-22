from pinecone import Pinecone
import os
from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("PINECONE_INDEX_NAME")

pc = Pinecone(api_key=api_key)

if index_name in [idx["name"] for idx in pc.list_indexes()]:
    print(f"Deleting index: {index_name}")
    pc.delete_index(index_name)
    print("Done.")
else:
    print(f"Index {index_name} does not exist.")
