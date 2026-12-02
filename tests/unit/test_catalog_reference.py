from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import APIError
from gpustack_ctl.resources.catalog_reference import (
    find_catalog_model_set,
    list_catalog_specs,
)


class CatalogReferenceTests(unittest.TestCase):
    def test_find_model_set_matches_exact_id_without_name_search(self) -> None:
        adapter = FakeCatalogAdapter(
            model_set_pages={1: _page([{"id": 2, "name": "Qwen3-8B"}], total_pages=1)}
        )

        snapshot = find_catalog_model_set(adapter, 2)

        self.assertEqual(snapshot, {"id": 2, "name": "Qwen3-8B"})
        self.assertEqual(
            adapter.calls,
            [("/model-sets", {"page": 1, "perPage": 200})],
        )

    def test_find_model_set_follows_standard_pagination(self) -> None:
        first_page = [
            {"id": 1_000 + index, "name": f"Model-{index}"} for index in range(200)
        ]
        adapter = FakeCatalogAdapter(
            model_set_pages={
                1: _page(first_page, total_pages=2),
                2: _page([{"id": 2, "name": "Qwen3-8B"}], total_pages=2),
            }
        )

        snapshot = find_catalog_model_set(adapter, 2)

        self.assertEqual(snapshot, {"id": 2, "name": "Qwen3-8B"})
        self.assertEqual(
            [params["page"] for _, params in adapter.calls],
            [1, 2],
        )

    def test_find_model_set_fails_when_pagination_exceeds_safety_bound(self) -> None:
        pages = {
            page: _page(
                [
                    {
                        "id": page * 1_000 + index,
                        "name": f"Model-{page}-{index}",
                    }
                    for index in range(200)
                ],
                total_pages=51,
            )
            for page in range(1, 51)
        }
        adapter = FakeCatalogAdapter(model_set_pages=pages)

        with self.assertRaises(APIError) as raised:
            find_catalog_model_set(adapter, 2)

        self.assertEqual(len(adapter.calls), 50)
        self.assertEqual(raised.exception.details["max_pages"], 50)
        self.assertEqual(raised.exception.details["model_set_id"], 2)

    def test_list_specs_fetches_single_unsliced_page_when_total_page_gt_one(
        self,
    ) -> None:
        all_specs = [
            {
                "source": "huggingface",
                "huggingface_repo_id": f"Qwen/Model-{index}",
                "mode": "standard",
            }
            for index in range(205)
        ]
        # Reproduce upstream v2.3.1 returning all items unsliced on every page
        # while reporting pagination.totalPage = 2.
        adapter = FakeCatalogAdapter(
            spec_pages={
                (8, 1, 1): _page(all_specs, total_pages=2),
                (8, 1, 2): _page(all_specs, total_pages=2),
            }
        )

        specs = list_catalog_specs(adapter, 8, cluster_id=1)

        self.assertEqual(len(specs), 205)
        self.assertEqual(specs, all_specs)
        self.assertEqual(
            [
                (path, params)
                for path, params in adapter.calls
                if path.endswith("/specs")
            ],
            [("/model-sets/8/specs", {"cluster_id": 1})],
        )

        unscoped = FakeCatalogAdapter(
            spec_pages={
                (8, None, 1): _page(all_specs, total_pages=2),
                (8, None, 2): _page(all_specs, total_pages=2),
            }
        )
        self.assertEqual(len(list_catalog_specs(unscoped, 8)), 205)
        self.assertEqual(unscoped.calls, [("/model-sets/8/specs", {})])

        missing = FakeCatalogAdapter(missing_spec_ids={9})
        self.assertEqual(list_catalog_specs(missing, 9), [])


class FakeCatalogAdapter:
    def __init__(
        self,
        *,
        model_set_pages: dict[int, dict[str, Any]] | None = None,
        spec_pages: dict[tuple[int, int | None, int], dict[str, Any]] | None = None,
        missing_spec_ids: set[int] | None = None,
    ) -> None:
        self.model_set_pages = deepcopy(model_set_pages or {})
        self.spec_pages = deepcopy(spec_pages or {})
        self.missing_spec_ids = set(missing_spec_ids or set())
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get_json(
        self, path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        request_params = dict(params or {})
        self.calls.append((path, request_params))
        page = int(request_params.get("page", 1))
        if path == "/model-sets":
            return deepcopy(self.model_set_pages.get(page, _page([], total_pages=1)))

        model_set_id = int(path.split("/")[2])
        if model_set_id in self.missing_spec_ids:
            raise APIError("not found", code="remote_not_found")
        cluster_id = request_params.get("cluster_id")
        return deepcopy(
            self.spec_pages.get(
                (model_set_id, cluster_id, page),
                _page([], total_pages=1),
            )
        )

    @staticmethod
    def extract_items(payload: dict[str, Any], resource_name: str) -> list[Any]:
        items = payload.get("items")
        if not isinstance(items, list):
            raise AssertionError(resource_name)
        return items


def _page(items: list[dict[str, Any]], *, total_pages: int) -> dict[str, Any]:
    return {
        "items": items,
        "pagination": {
            "page": 1,
            "perPage": 200,
            "total": len(items),
            "totalPage": total_pages,
        },
    }
