"""Per-app rate limiting + daily quotas.

Fixed-window counters keyed by API key (or client host when auth is off). Both
limits default to 0 (disabled). Exceeding either returns a 429 error envelope.
In-memory and per-process — adequate for a single-node gateway; a shared store
(Redis) would be needed if the service is ever horizontally scaled.
"""

import time

from app.errors import error_response
from app.security import _extract_key

_EXEMPT_PREFIXES = ("/healthz", "/readyz", "/v1/models", "/admin")


class RateLimiter:
    def __init__(self, per_minute: int = 0, daily_quota: int = 0, clock=time.time):
        self.per_minute = per_minute
        self.daily_quota = daily_quota
        self._clock = clock
        self._minute: dict[str, list[int]] = {}  # key -> [window, count]
        self._day: dict[str, list[int]] = {}      # key -> [day, count]

    @property
    def enabled(self) -> bool:
        return self.per_minute > 0 or self.daily_quota > 0

    def check(self, key: str):
        """Return None if allowed, else (status_code, message). Counters only
        advance on an allowed request, so a denial doesn't consume budget."""
        now = self._clock()
        minute_slot = day_slot = None

        if self.per_minute > 0:
            window = int(now // 60)
            minute_slot = self._minute.get(key)
            if minute_slot is None or minute_slot[0] != window:
                minute_slot = [window, 0]
                self._minute[key] = minute_slot
            if minute_slot[1] >= self.per_minute:
                return (429, f"rate limit exceeded ({self.per_minute}/min)")

        if self.daily_quota > 0:
            day = int(now // 86400)
            day_slot = self._day.get(key)
            if day_slot is None or day_slot[0] != day:
                day_slot = [day, 0]
                self._day[key] = day_slot
            if day_slot[1] >= self.daily_quota:
                return (429, f"daily quota exceeded ({self.daily_quota}/day)")

        if minute_slot is not None:
            minute_slot[1] += 1
        if day_slot is not None:
            day_slot[1] += 1
        return None


def _client_key(request) -> str:
    return _extract_key(request) or (request.client.host if request.client else "anonymous")


def install_rate_limiting(app) -> None:
    settings = app.state.settings
    app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute, settings.daily_quota)

    @app.middleware("http")
    async def _rate_limit(request, call_next):
        limiter = request.app.state.rate_limiter
        path = request.url.path
        if limiter.enabled and not path.startswith(_EXEMPT_PREFIXES):
            denied = limiter.check(_client_key(request))
            if denied:
                status_code, message = denied
                return error_response(status_code, message, request)
        return await call_next(request)
