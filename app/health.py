"""Optional provider check for make health. Never start a generation."""
import json

import httpx

from app.provider import ModelAPI


def probe_catalog(api: ModelAPI | None, **kwargs) -> str:
    if api is None:
        return "not_configured"
    try:
        with api.client(timeout=3, **kwargs) as client:
            response = client.get("models")
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        return {
            401: "unauthorized", 403: "forbidden", 404: "catalog_unsupported",
            405: "catalog_unsupported", 429: "rate_limited",
        }.get(code, f"http_{code}")
    except httpx.TimeoutException:
        return "timeout"
    except httpx.RequestError:
        return "network_error"
    except (httpx.InvalidURL, ValueError):
        return "invalid_url_or_response"

    models = body.get("data") if isinstance(body, dict) else None
    if not isinstance(models, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in models
    ):
        return "invalid_catalog"
    return "model_listed" if any(item["id"] == api.model for item in models) else "model_not_listed"


if __name__ == "__main__":
    api = ModelAPI.from_env("CHAT")
    print(json.dumps({"llm_catalog": probe_catalog(api), "generation": "not_probed"}))
