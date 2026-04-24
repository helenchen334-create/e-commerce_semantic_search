# tools/make_user.py
import os
import sys
import yaml
from getpass import getpass

import streamlit_authenticator as stauth
from importlib.metadata import version
CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "auth_config.yaml")

USERS = ["admin", "helen", "marty", "peili"]   # edit list if needed

# Optional quick mode:
# If you want to hardcode plaintext passwords for a one-off run, fill this dict.
# Leave it empty to be prompted securely.
HARDCODED = {
    # "admin": "ChangeMe_123!",
    # "helen": "ChangeMe_123!",
    # "marty": "ChangeMe_123!",
    # "peili": "ChangeMe_123!",
}

def hash_password(pw: str) -> str:
    """Works across streamlit-authenticator API variants."""
    hasher = stauth.Hasher()
    try:
        out = hasher.hash([pw])       # some versions expect list and return list
        return out[0] if isinstance(out, list) else out
    except Exception:
        return hasher.hash(pw)        # some versions expect a single string

def load_yaml(path: str):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def save_yaml(path: str, data: dict):
    # Keep nice formatting
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

def ensure_structure(cfg: dict) -> dict:
    cfg.setdefault("credentials", {})
    cfg["credentials"].setdefault("usernames", {})
    cfg.setdefault("cookie", {"name": "semantic_search_auth", "key": "CHANGE_ME", "expiry_days": 7})
    cfg.setdefault("preauthorized", {"emails": []})
    return cfg

def main():
    print("streamlit-authenticator version:", version("streamlit-authenticator"))
    cfg = ensure_structure(load_yaml(CFG_PATH))
    usernames = cfg["credentials"]["usernames"]

    for u in USERS:
        if u in HARDCODED:
            pw = HARDCODED[u]
        else:
            pw = getpass(f"Enter password for '{u}': ")

        hashed = hash_password(pw)

        # preserve existing email/name if present; otherwise create sensible defaults
        entry = usernames.get(u, {})
        entry.setdefault("email", f"{u}@example.com")
        entry.setdefault("name", u.capitalize() if u != "admin" else "Admin User")
        entry["password"] = hashed
        usernames[u] = entry

        print(f"✔ updated {u}: {entry['email']}  ->  {hashed[:20]}...")

    cfg["credentials"]["usernames"] = usernames
    save_yaml(CFG_PATH, cfg)
    print(f"\nSaved updates to {CFG_PATH}")
    print("Restart Streamlit and log in with the usernames you just set.")

if __name__ == "__main__":
    sys.exit(main())
