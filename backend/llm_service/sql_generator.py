from __future__ import annotations

import re


class NLToSQLGenerator:
    """Safe read-only NL -> SQL template mapper.

    This intentionally avoids arbitrary SQL generation and only emits
    allowlisted SELECT templates.
    """

    async def generate(self, natural_language_query: str) -> str:
        q = natural_language_query.strip().lower()

        if 'expired warranty' in q:
            return (
                "SELECT a.id, a.asset_tag, a.model_number, w.end_date "
                "FROM assets a JOIN warranties w ON w.asset_id = a.id "
                "WHERE w.end_date < CURRENT_DATE "
                "ORDER BY w.end_date ASC LIMIT 200;"
            )

        if 'missing monitor' in q or ('missing' in q and 'monitor' in q):
            return (
                "SELECT a.id, a.asset_tag, a.last_seen_at, a.room_id "
                "FROM assets a "
                "WHERE a.status = 'LOST' OR a.last_seen_at < NOW() - INTERVAL '24 hours' "
                "AND a.category_id IN (SELECT id FROM asset_categories WHERE code='MONITOR') "
                "LIMIT 200;"
            )

        if 'where is' in q or 'location' in q:
            tag = self._extract_asset_tag(natural_language_query)
            if tag:
                return (
                    "SELECT a.id, a.asset_tag, a.building_id, a.floor_id, a.room_id, a.last_seen_at "
                    f"FROM assets a WHERE a.asset_tag = '{tag}' LIMIT 1;"
                )

        if 'who owns' in q or 'assigned' in q:
            tag = self._extract_asset_tag(natural_language_query)
            if tag:
                return (
                    "SELECT a.asset_tag, e.first_name, e.last_name, e.email "
                    "FROM assets a LEFT JOIN employees e ON e.id = a.assigned_to_employee_id "
                    f"WHERE a.asset_tag = '{tag}' LIMIT 1;"
                )

        return "SELECT id, asset_tag, status, last_seen_at FROM assets ORDER BY updated_at DESC LIMIT 100;"

    def _extract_asset_tag(self, text: str) -> str | None:
        m = re.search(r"\b([A-Z]{2,6}-\d{2,12})\b", text)
        if m:
            return m.group(1)
        return None
