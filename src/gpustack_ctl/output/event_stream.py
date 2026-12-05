"""Re-export event stream primitives implemented in envelope."""

from .envelope import EventStream, scrub_event_identity

__all__ = ["EventStream", "scrub_event_identity"]
