"""Domain errors mapped to HTTP/WebSocket status codes and user-friendly messages."""


class AppError(Exception):
    """Base application error carrying an HTTP status code and safe client message."""

    def __init__(self, message: str, status_code: int = 500, code: str = "INTERNAL_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class ValidationError(AppError):
    """Raised when client input fails validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400, code="VALIDATION_ERROR")


class UnauthorizedError(AppError):
    """Raised when authentication credentials are missing or invalid."""

    def __init__(self, message: str = "Authentication required") -> None:
        super().__init__(message, status_code=401, code="UNAUTHORIZED")


class ForbiddenError(AppError):
    """Raised when a caller lacks permission for an owner-only resource."""

    def __init__(self, message: str = "Forbidden") -> None:
        super().__init__(message, status_code=403, code="FORBIDDEN")


class NotFoundError(AppError):
    """Raised when a requested item does not exist or belongs to another user."""

    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(message, status_code=404, code="NOT_FOUND")


class RateLimitError(AppError):
    """Raised when a user exceeds their daily question cap."""

    def __init__(self, message: str = "Daily question cap reached") -> None:
        super().__init__(message, status_code=429, code="RATE_LIMITED")


class ExternalServiceError(AppError):
    """Raised when an upstream API (LLM, Serper, AWS) fails after retries."""

    def __init__(self, message: str = "Upstream service unavailable") -> None:
        super().__init__(message, status_code=502, code="EXTERNAL_SERVICE_ERROR")
