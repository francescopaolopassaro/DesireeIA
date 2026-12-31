# DesireeIA
# Copyright (c) 2026 Passaro Francesco Paolo
# Licensed under the MIT License - see LICENSE.

"""GET /metrics: Prometheus text-format exposition. Deliberately left off
the ApiKeyMiddleware-protected prefix list, same as /health - a scraper
typically has no way to attach a bearer token and this data is not
sensitive enough to be worth the operational friction of gating it.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from ..metrics import metrics

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
def get_metrics(request: Request) -> PlainTextResponse:
    body = metrics.render(request.app.state.slots)
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4")
