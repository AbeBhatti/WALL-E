import hashlib
import os
import time
import requests

# -----------------------------

KEY = os.environ.get("SENSO_KEY")
if not KEY:
    raise ValueError("Set the environment variable SENSO_KEY first!")

BASE = "https://apiv2.senso.ai/api/v1"
HEADERS = {"X-API-Key": KEY, "Content-Type": "application/json"}

# Your local file
FILE_PATH = "refunding_policy.txt"

# -----------------------------
# STEP 1: Request upload URL
# -----------------------------
with open(FILE_PATH, "rb") as f:
    file_bytes = f.read()

resp = requests.post(
    f"{BASE}/org/ingestion/upload",
    headers=HEADERS,
    json={
        "files": [{
            "filename": FILE_PATH,
            "file_size_bytes": len(file_bytes),
            "content_type": "text/plain",
            "content_hash_md5": hashlib.md5(file_bytes).hexdigest()
        }]
    }
)
resp.raise_for_status()
result = resp.json()["results"][0]
content_id = result["content_id"]
upload_url = result["upload_url"]

print(f"Content ID: {content_id}")
print("Uploading file to S3...")

# -----------------------------
# STEP 2: Upload file to S3
# -----------------------------
upload_resp = requests.put(upload_url, data=file_bytes)
upload_resp.raise_for_status()
print("Uploaded ✅")

# -----------------------------
# STEP 3: Poll until processed
# -----------------------------
print("Waiting for file to process...")
while True:
    item = requests.get(f"{BASE}/org/content/{content_id}", headers=HEADERS).json()
    status = item.get("processing_status")
    print(f"Status: {status}")
    if status == "complete":
        break
    time.sleep(1)
print("File processed and ready for search ✅")

# -----------------------------
# STEP 4: Search your content
# -----------------------------
query = "What is refinancing?"
search = requests.post(
    f"{BASE}/org/search",
    headers=HEADERS,
    json={"query": query, "max_results": 3}
).json()

print(f"\nQuery: {query}")
print("Answer:", search.get("answer"))
for r in search.get("results", []):
    print(f"  [{r['score']:.2f}] {r['title']}: {r['chunk_text'][:80]}...")