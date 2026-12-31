"""Deprecated: the DesireeIA server is moving from Python to Rust."""

import warnings

__version__ = "0.5.2"

warnings.warn(
    "desireeia-server (Python) is deprecated and no longer developed: the DesireeIA server is moving to Rust. "
    "The 'desireeia' engine package stays supported. See https://github.com/francescopaolopassaro/DesireeIA",
    FutureWarning,
    stacklevel=2,
)
