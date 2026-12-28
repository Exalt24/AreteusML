"""Rate limiting middleware using slowapi."""

from slowapi import Limiter
from slowapi.util import get_remote_address

# Limits are set on each route that needs one.
limiter = Limiter(key_func=get_remote_address)
