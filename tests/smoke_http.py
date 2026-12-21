"""Run against app.py on 127.0.0.1:8501 in a separate terminal."""
import base64
import json
from urllib.request import urlopen, Request
BASE="http://127.0.0.1:8501"
def post(path,data):
    req=Request(BASE+path, data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=10) as r: return json.load(r)
with urlopen(BASE) as response:
    assert b"Knowledge Assistant" in response.read()
assert post("/api/index",{"sample":True,"method":"lexical"})["chunks"]==5
answer=post("/api/ask",{"question":"How often is privileged access reviewed?","mode":"evidence"})
assert "90 days" in answer["answer"] and answer["sources"][0]["filename"]=="01_access_policy.txt"
assert post("/api/ask",{"question":"What is the capital of Japan?"})["mode"]=="abstained"
content=base64.b64encode(b"Annual leave requests require approval from the reporting manager.").decode()
assert post("/api/index",{"files":[{"name":"leave.txt","data":content}]})["chunks"]==1
assert "reporting manager" in post("/api/ask",{"question":"Who approves annual leave?"})["answer"]
assert post("/api/reset",{})["status"]=="cleared"
print("PASS: HTML served, sample indexing, retrieval and excerpts, abstention, upload, reset.")
