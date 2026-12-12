"""Domain app used only by the isolated replay scenario."""
from fastapi import Request, Response

from domain.main import api


@api.middleware("http")
async def discard_first_confirmation_result(request: Request, call_next):
    response = await call_next(request)
    if (request.method == "POST" and request.url.path.endswith("/confirm")
            and response.status_code == 200
            and not getattr(api.state, "confirmation_response_discarded", False)):
        api.state.confirmation_response_discarded = True
        # The domain handler has already exited its transaction and committed.
        # Return an upstream error without delivering the original ticket result.
        return Response(status_code=503)
    return response
