"""Bound and validate the completeness of one management collection read."""

from __future__ import annotations

from typing import Any

from ..core.errors import APIError
from ..core.value_utils import get_field

MAX_PAGES = 1000
MAX_ITEMS = 100_000


class CollectionPages:
    """Do not expose a partial collection as a complete inventory."""

    def __init__(self, resource: str):
        self.resource = resource
        self.total_pages: int | None = None
        self.total_items: int | None = None
        self.page_size: int | None = None
        self.count = 0
        self.ids: set[int | str] = set()

    def more(self, payload: Any, items: list[Any], page: int) -> bool:
        pagination = get_field(payload, "pagination")
        pages = get_field(pagination, "totalPage")
        if type(pages) is not int or pages < 0:
            self.fail("pagination_incomplete", page)
        if pages > MAX_PAGES:
            self.fail("pagination_limit_exceeded", page)
        reported_page = get_field(pagination, "page", page)
        if type(reported_page) is not int or reported_page != page:
            self.fail("pagination_page_mismatch", page)
        if self.total_pages is not None and pages != self.total_pages:
            self.fail("pagination_changed", page)
        self.total_pages = pages
        total = get_field(pagination, "total")
        per_page = get_field(pagination, "perPage")
        if total is not None:
            if type(total) is not int or not 0 <= total <= MAX_ITEMS:
                self.fail("pagination_total_invalid", page)
            if self.total_items is not None and total != self.total_items:
                self.fail("pagination_changed", page)
            self.total_items = total
        elif self.total_items is not None:
            self.fail("pagination_incomplete", page)
        if per_page is not None:
            if type(per_page) is not int or per_page <= 0 or len(items) > per_page:
                self.fail("pagination_page_size_invalid", page)
            if self.page_size is not None and per_page != self.page_size:
                self.fail("pagination_changed", page)
            self.page_size = per_page
            # Both zero and one page are common encodings of an empty result.
            if (
                total is not None
                and pages != (total + per_page - 1) // per_page
                and not (total == 0 and pages in (0, 1))
            ):
                self.fail("pagination_total_mismatch", page)
        elif self.page_size is not None:
            self.fail("pagination_incomplete", page)
        if (pages == 0 and (page != 1 or items)) or (
            (page < pages or page > 1) and not items
        ):
            self.fail("pagination_incomplete", page)
        for item in items:
            identifier = get_field(item, "id")
            if type(identifier) not in (int, str):
                continue
            if identifier in self.ids:
                self.fail("pagination_duplicate_identity", page)
            self.ids.add(identifier)
        self.count += len(items)
        if self.count > MAX_ITEMS:
            self.fail("pagination_limit_exceeded", page)
        if (
            page >= pages
            and self.total_items is not None
            and self.count != self.total_items
        ):
            self.fail("pagination_total_mismatch", page)
        return page < pages

    def fail(self, reason: str, page: int) -> None:
        raise APIError(
            "GPUStack inventory is incomplete; it cannot authorize a write.",
            code="inventory_incomplete",
            details={
                "reason": reason,
                "resource": self.resource,
                "page": page,
                "observed_items": self.count,
            },
        )
