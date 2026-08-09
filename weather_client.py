"""
Client for the National Weather Service API.

The API key is stored in a Databricks secret scope (see setup_secrets.py) and
resolved at runtime via the Databricks SDK - it is never stored in code, env
files, or app.yaml.
"""

import base64
import os
from typing import Any

import requests




_BASE_URL = os.environ.get("WEATHER_API_BASE_URL", "https://api.weather.gov")



class WeatherClient:
    """Thin wrapper around the Weather API with auth + retry-friendly session."""

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or _BASE_URL).rstrip("/")
        self._session = requests.Session()
        

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self._session.get(f"{self.base_url}{path}", params=params)
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, json: dict[str, Any] | None = None) -> Any:
        resp = self._session.post(f"{self.base_url}{path}", json=json)
        resp.raise_for_status()
        return resp.json()

    def paginated_get(self, path: str, params: dict[str, Any] | None = None, page_size: int = 200):
        """
        Generator that yields items across all pages of (large)
        paginated dataset. Assumes a cursor-based API shape:
        {"items": [...], "next_cursor": "..." | null}
        Adjust to match the real National Weather Service API pagination contract.
        """
        cursor = None
        params = dict(params or {})
        params["page_size"] = page_size

        while True:
            if cursor:
                params["cursor"] = cursor
            data = self.get(path, params=params)
            items = data.get("items", [])
            for item in items:
                yield item

            cursor = data.get("next_cursor")
            if not cursor:
                break

    def get_points(self, latitude: str, longitude: str) -> dict:
        
        data = self.get(f"/points/{latitude},{longitude}")
        return data

    def get_alerts(
            self,
            latitude: float,
            longitude: float
        ) -> list[dict]:
            params = {"point": f"{latitude},{longitude}"}
            data = self.get("/alerts/active", params=params)
            return data.get("features", [])

    def get_forecast(
        self,
        gridId: str,
        gridX: int,
        gridY: int 
    ) -> list[dict]:
        data = self.get(f"/gridpoints/{gridId}/{gridX},{gridY}/forecast")
        return data.get("properties", {}).get("periods", [])



    