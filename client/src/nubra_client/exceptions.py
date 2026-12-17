from __future__ import annotations


class PlannerError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type


class InvalidRequestError(PlannerError):
    pass


class BudgetExceededError(PlannerError):
    pass


class RateLimitedError(PlannerError):
    pass


class UpstreamTimeoutError(PlannerError):
    pass


class UpstreamError(PlannerError):
    pass


class ServiceUnavailableError(PlannerError):
    pass


class ServerError(PlannerError):
    pass


class ClientError(PlannerError):
    pass


class TransportError(PlannerError):
    pass


class InvalidResponseError(PlannerError):
    pass
