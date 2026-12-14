"""Check the local OpenAI-compatible API on the deployment host."""
import json
import os
from urllib.request import Request, urlopen

base = f"http://127.0.0.1:{int(os.environ['PORT'])}/v1"
model = "qwen35-27b-int4"
with urlopen(base + "/models", timeout=10) as response:
    if model not in {item["id"] for item in json.load(response)["data"]}:
        raise SystemExit("Expected INT4 endpoint is missing")
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "请只回复数字，2 加 3 等于几？"}],
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0,
    "max_tokens": 64,
}
request = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    result = json.load(response)
answer = result["choices"][0]["message"]["content"]
if not answer or "5" not in answer:
    raise SystemExit("Expected 5 in model response")
print(answer, result.get("usage"))
