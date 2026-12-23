"""Diagnostic: check that the HF_API_TOKEN Kaggle Secret is readable, and report its role and scopes.

Run it by hand after attaching the secret to a notebook: replace <kaggle-user> in kernel-metadata.json,
then `kaggle kernels push -p scripts/kaggle/secret_check`. Never prints the token itself; the output
names the HF user and the token's scopes, so confirm it can write to LLM_LAB_HF_REPO.
"""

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
