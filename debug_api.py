"""Quick debug script - round 2."""
import requests, base64, json, sys
sys.stdout.reconfigure(encoding='utf-8')

API_KEY = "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"
URL = "https://integrate.api.nvidia.com/v1/chat/completions"

def read_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

image_b64 = read_b64("test.png")

headers = {"Authorization": f"Bearer {API_KEY}", "Accept": "application/json"}

payload = {
    "model": "google/gemma-4-31b-it",
    "messages": [
        {"role": "system", "content": "Classify this document. Return JSON: {\"document_type\": \"<type>\"}"},
        {"role": "user", "content": [
            {"type": "text", "text": "Classify the document."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
        ]}
    ],
    "max_tokens": 256, "temperature": 0.0, "top_p": 0.95,
    "chat_template_kwargs": {"enable_thinking": True}
}

resp = requests.post(URL, headers=headers, json=payload)
msg = resp.json()['choices'][0]['message']

print("=== content ===")
print(repr(msg.get('content')))
print("\n=== reasoning_content ===")
rc = msg.get('reasoning_content')
print(repr(rc[:500]) if rc else "None")
print("\n=== reasoning ===")
r = msg.get('reasoning')
print(repr(r[:500]) if r else "None")
