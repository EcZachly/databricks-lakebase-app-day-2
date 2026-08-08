"""Client for harvesting unstructured weather text from the US NWS API."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from typing import Any
import requests


NWS_BASE_URL = os.environ.get("NWS_API_BASE_URL", "https://api.weather.gov")
CENSUS_GEOCODER_URL = os.environ.get(
    "CENSUS_GEOCODER_URL",
    "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
)
DEFAULT_USER_AGENT = os.environ.get(
    "NWS_USER_AGENT",
    "weather-intelligence-lakebase/1.0 (contact: marcelo@naza.dev)",
)


class WeatherClient:
    """Resolve US locations and normalize NWS alerts and forecasts as documents."""

    def __init__(self, timeout: int = 30, user_agent: str = DEFAULT_USER_AGENT):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/geo+json",
                "User-Agent": user_agent,
            }
        )

    def _get(self, url: str, params: dict[str, Any] | None = None) -> dict:
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def resolve_location(self, location: str) -> dict[str, Any]:
        """Resolve ``City, ST`` or ``lat,lon`` and obtain its NWS grid metadata."""
        if not isinstance(location, str) or not location.strip():
            raise ValueError("location must be a non-empty string")

        label = location.strip()
        coordinates = self._parse_coordinates(label)
        if coordinates is None:
            coordinates = self._geocode_us_location(label)

        latitude, longitude = coordinates
        point = self._get(f"{NWS_BASE_URL}/points/{latitude:.4f},{longitude:.4f}")
        properties = point.get("properties") or {}
        relative = properties.get("relativeLocation", {}).get("properties", {})
        resolved_label = ", ".join(
            value for value in (relative.get("city"), relative.get("state")) if value
        ) or label

        return {
            "requested_location": label,
            "location": resolved_label,
            "latitude": latitude,
            "longitude": longitude,
            "forecast_url": properties.get("forecast"),
            "forecast_hourly_url": properties.get("forecastHourly"),
            "grid_id": properties.get("gridId"),
            "grid_x": properties.get("gridX"),
            "grid_y": properties.get("gridY"),
        }

    def fetch_documents(self, location: str, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch and normalize active alerts plus multi-day forecasts for a location."""
        resolved = self.resolve_location(location)
        documents: list[dict[str, Any]] = []

        alerts = self._get(
            f"{NWS_BASE_URL}/alerts/active",
            params={"point": f"{resolved['latitude']:.4f},{resolved['longitude']:.4f}"},
        )
        for feature in alerts.get("features", []):
            document = self._normalize_alert(feature, resolved)
            if document:
                documents.append(document)

        if resolved.get("forecast_url"):
            forecast = self._get(resolved["forecast_url"])
            for period in (forecast.get("properties") or {}).get("periods", []):
                document = self._normalize_forecast(period, resolved)
                if document:
                    documents.append(document)

        return documents[: max(1, min(int(limit), 100))]

    @staticmethod
    def _parse_coordinates(location: str) -> tuple[float, float] | None:
        try:
            latitude_text, longitude_text = [part.strip() for part in location.split(",")]
            latitude, longitude = float(latitude_text), float(longitude_text)
        except (TypeError, ValueError):
            return None
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError("latitude or longitude is outside the valid range")
        return latitude, longitude

    def _geocode_us_location(self, location: str) -> tuple[float, float]:
        data = self._get(
            CENSUS_GEOCODER_URL,
            params={"address": location, "benchmark": "Public_AR_Current", "format": "json"},
        )
        matches = data.get("result", {}).get("addressMatches", [])
        if not matches:
            raise ValueError(f"Could not resolve US location: {location}")
        coordinates = matches[0]["coordinates"]
        return float(coordinates["y"]), float(coordinates["x"])

    @staticmethod
    def _normalize_alert(feature: dict, location: dict) -> dict[str, Any] | None:
        properties = feature.get("properties") or {}
        narrative = "\n\n".join(
            text.strip()
            for text in (properties.get("description"), properties.get("instruction"))
            if isinstance(text, str) and text.strip()
        )
        if not narrative:
            return None
        document_id = str(feature.get("id") or properties.get("id") or "")
        if not document_id:
            document_id = WeatherClient._stable_id(
                "alert", location["location"], properties.get("sent"), narrative
            )
        return WeatherClient._document(
            document_id=document_id,
            location=location["location"],
            source_type="alert",
            headline=properties.get("headline") or properties.get("event") or "Weather alert",
            narrative=narrative,
            issued_at=properties.get("sent") or properties.get("effective"),
            effective_at=properties.get("effective"),
            payload=feature,
        )

    @staticmethod
    def _normalize_forecast(period: dict, location: dict) -> dict[str, Any] | None:
        narrative = (period.get("detailedForecast") or "").strip()
        if not narrative:
            return None
        document_id = WeatherClient._stable_id(
            "forecast", location["location"], period.get("startTime"), period.get("name")
        )
        return WeatherClient._document(
            document_id=document_id,
            location=location["location"],
            source_type="forecast",
            headline=period.get("name") or period.get("shortForecast") or "Weather forecast",
            narrative=narrative,
            issued_at=period.get("startTime"),
            effective_at=period.get("startTime"),
            payload=period,
        )

    @staticmethod
    def _document(
        *, document_id: str, location: str, source_type: str, headline: str,
        narrative: str, issued_at: str | None, effective_at: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "id": document_id,
            "location": location,
            "source_type": source_type,
            "headline": headline,
            "narrative_text": narrative,
            "issued_at": issued_at,
            "effective_at": effective_at,
            "payload": payload,
            "synced_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _stable_id(*parts: Any) -> str:
        value = "|".join("" if part is None else str(part) for part in parts)
        return "weather_" + hashlib.sha256(value.encode("utf-8")).hexdigest()
