import httpx
import pytest

from app.health import probe_catalog
from app.provider import ModelAPI


def test_no_credentials_no_request():
    assert probe_catalog(None) == "not_configured"


@pytest.mark.parametrize("code, body, expected", [
    (200, {"data": [{"id": "chat"}]}, "model_listed"),
    (200, {"data": [{"id": "other"}]}, "model_not_listed"),
    (200, {"data": [{}]}, "invalid_catalog"),
    (401, {}, "unauthorized"),
    (403, {}, "forbidden"),
    (404, {}, "catalog_unsupported"),
    (429, {}, "rate_limited"),
    (503, {}, "http_503"),
    (None, httpx.ReadTimeout("read"), "timeout"),
    (None, httpx.ConnectError("connect"), "network_error"),
])
def test_catalog_only(code, body, expected):
    def respond(request):
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        assert request.headers["Authorization"] == "Bearer test"
        if code is None:
            raise body
        return httpx.Response(code, json=body)

    api = ModelAPI("https://test.invalid/v1", "test", "chat")
    assert probe_catalog(api, transport=httpx.MockTransport(respond)) == expected
