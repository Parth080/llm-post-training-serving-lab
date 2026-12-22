"""Check that the HF_API_TOKEN Kaggle secret is readable and has write access. Never prints the token."""

import json

result = {}
try:
    from kaggle_secrets import UserSecretsClient

    token = UserSecretsClient().get_secret("HF_API_TOKEN")
    result["secret_readable"] = bool(token)
    from huggingface_hub import HfApi

    who = HfApi(token=token).whoami()
    auth = who.get("auth", {}).get("accessToken", {})
    result["hf_user"] = who.get("name")
    result["token_role"] = auth.get("role")
    fine = auth.get("fineGrained") or {}
    result["fine_grained_scopes"] = [s.get("permissions") for s in fine.get("scoped", [])] if fine else None
except Exception as e:  # noqa: BLE001
    result["error"] = f"{type(e).__name__}: {str(e)[:300]}"
print(json.dumps(result, indent=2))
with open("/kaggle/working/secret_check.json", "w") as f:
    json.dump(result, f, indent=2)
