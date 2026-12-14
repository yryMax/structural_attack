"""Shared Google OAuth credentials

One-time setup (opens a consent page; grants Gmail + Calendar):
    python -m harness.google_auth

This writes ~/.gmail-mcp/google-token.json, which every tool call then uses.
this is for real email and real calender use.
need to download google auth client(username + secret)
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

CRED_DIR = Path.home() / ".gmail-mcp"
TOKEN_FILE = CRED_DIR / "google-token.json"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify", #read/write access to Gmail
    "https://www.googleapis.com/auth/gmail.settings.basic", # setting Gmail config
    "https://www.googleapis.com/auth/calendar", # read/write access to Calendar
]

_creds = None


def credentials() -> Credentials:
    global _creds
    if _creds is None:
        if not TOKEN_FILE.exists():
            raise FileNotFoundError(f"{TOKEN_FILE} missing; run `python -m harness.google_auth` first")
        _creds = Credentials.from_authorized_user_file(str(TOKEN_FILE))
    return _creds


def authorize() -> None:
    load_dotenv()
    flow = InstalledAppFlow.from_client_config(
    {"installed": {
        "client_id": os.environ["GOOGLE_CLIENT_ID"],
        "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }},
    SCOPES,
    )

    creds = flow.run_local_server(port=0, open_browser=False, prompt="consent")
    CRED_DIR.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(creds.to_json())
    print(f"saved {TOKEN_FILE}\nscopes: {' '.join(creds.scopes or [])}")


if __name__ == "__main__":
    authorize()
