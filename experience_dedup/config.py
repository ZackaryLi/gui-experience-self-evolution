import json


with open("config.json", "r", encoding="utf-8") as config_file:
    config = json.load(config_file)

EMBEDDING_TOKEN = str(config.get("embedding_api_key") or "").strip()
if not EMBEDDING_TOKEN:
    raise ValueError("config.json 中缺少 embedding_api_key")

EMBEDDING_BASE_URL = "http://mlops.huawei.com/mlops-service/api/v2/agentService/v1"
