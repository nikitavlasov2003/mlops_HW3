import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4

import httpx

from app.knowledge import index_documents, load_documents, search_knowledge
from app.settings import load_config


def main():
    config = load_config()
    config["knowledge_collection"] = "knowledge_update_" + uuid4().hex
    identity = {"user_id": "update-check", "tenant_id": "aurora", "role": "user"}
    document = {
        "document_id": "document_update_test", "version": 1,
        "title": "Test export limit", "text": "The test export limit is 256 MiB",
        "scope": "public", "tenant_id": None, "status": "current", "source_kind": "manual",
    }
    results = []
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.jsonl"
            documents = load_documents() + [document]
            for version, limit in ((1, 256), (2, 512)):
                document["version"] = version
                document["text"] = "The test export limit is " + str(limit) + " MiB"
                path.write_text("\n".join(json.dumps(row) for row in documents) + "\n", encoding="utf-8")
                test_documents = [row for row in load_documents(path) if row["document_id"] == document["document_id"]]
                index = index_documents(test_documents, config)
                result = search_knowledge(identity, "What is the test export limit?", test_documents, config)
                assert len(result["chunks"]) == 1, "Expected one test source"
                source = result["chunks"][0]
                assert source["version"] == version and str(limit) in source["text"], "Document version mismatch"
                results.append({"version": version, "text": source["text"],
                                "index_version": index["index_version"], "trace_id": result["trace_id"]})
            repeated = index_documents(test_documents, config)
            assert repeated["embedded"] == 0 and repeated["reused"] == 1, "Index not reused"
    finally:
        response = httpx.delete(os.environ["QDRANT_URL"] + "/collections/" + config["knowledge_collection"], timeout=5)
        if response.status_code not in (200, 404):
            response.raise_for_status()
    print(json.dumps({"status": "ok", "versions": results, "test_collection_removed": True}))


if __name__ == "__main__":
    main()
