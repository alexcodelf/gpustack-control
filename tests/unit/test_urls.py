from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.urls import (
    derive_inference_api_base,
    derive_management_api_base,
    derive_public_server_base,
)


class UrlTests(unittest.TestCase):
    def test_api_suffixes_are_normalized_from_management_url(self) -> None:
        self.assertEqual(
            derive_public_server_base("https://gpustack.example.com/api/v2/"),
            "https://gpustack.example.com/api",
        )
        self.assertEqual(
            derive_management_api_base("https://gpustack.example.com/api/v2/"),
            "https://gpustack.example.com/api/v2",
        )
        self.assertEqual(
            derive_inference_api_base("https://gpustack.example.com/api/v2/"),
            "https://gpustack.example.com/api/v1",
        )

    def test_query_and_fragment_are_stripped_before_deriving_api_roots(self) -> None:
        self.assertEqual(
            derive_public_server_base("https://gpustack.example.com/v2?debug=1#admin"),
            "https://gpustack.example.com",
        )
        self.assertEqual(
            derive_management_api_base("https://gpustack.example.com/v2?debug=1#admin"),
            "https://gpustack.example.com/v2",
        )
        self.assertEqual(
            derive_inference_api_base("https://gpustack.example.com/v2?debug=1#admin"),
            "https://gpustack.example.com/v1",
        )

    def test_credentials_are_not_returned_in_public_server_identity(self) -> None:
        self.assertEqual(
            derive_public_server_base("https://user:password@gpustack.example.com/v2"),
            "https://gpustack.example.com",
        )


if __name__ == "__main__":
    unittest.main()
