import os, sys
from openai import OpenAI, APIError

print("ENV CHECK:",
      os.getenv("OPENAI_PROJECT"),
      os.getenv("OPENAI_ORG_ID"),
      ("***" + os.getenv("OPENAI_API_KEY")[-6:] if os.getenv("OPENAI_API_KEY") else None))

cl = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    organization=os.getenv("OPENAI_ORG_ID"),
    project=os.getenv("OPENAI_PROJECT"),
)

try:
    r = cl.embeddings.create(model="text-embedding-3-small", input=["hello"])
    print("OK: embedding len =", len(r.data[0].embedding))
except APIError as e:
    print("APIError:", getattr(e, "message", str(e)))
    sys.exit(2)
except Exception as e:
    print("Other error:", repr(e))
    sys.exit(3)
