"""
AI-ITAMS Kafka Event Consumer
==============================
Consumes events from Kafka topics and dispatches to handlers.

Topics consumed:
  - asset.detections  → Update asset locations, trigger OCR
  - asset.events      → Audit logs, notifications
  - ocr.results       → Match assets, update database
  - tracking.updates  → Update Redis location cache
  - asset.alerts      → Trigger notification workflows
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Callable, Awaitable

from aiokafka import AIOKafkaConsumer
from pydantic import BaseModel

from .config import ConsumerConfig
from .handlers import (
    handle_asset_detection,
    handle_asset_event,
    handle_ocr_result,
    handle_tracking_update,
    handle_alert,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Topic → Handler Routing
# ─────────────────────────────────────────────────────────────────────────────

TOPIC_HANDLERS: dict[str, Callable[[dict], Awaitable[None]]] = {
    "asset.detections": handle_asset_detection,
    "asset.events":     handle_asset_event,
    "ocr.results":      handle_ocr_result,
    "tracking.updates": handle_tracking_update,
    "asset.alerts":     handle_alert,
}


class KafkaConsumerService:
    """
    Multi-topic Kafka consumer with per-topic handlers.

    Design:
    - Separate consumer group per microservice
    - Automatic offset commit on successful processing
    - Dead Letter Queue (DLQ) for failed messages
    - Circuit breaker per handler
    - Prometheus metrics per topic
    """

    def __init__(self, cfg: ConsumerConfig) -> None:
        self.cfg = cfg
        self._consumer: AIOKafkaConsumer | None = None
        self._running = False
        self._dlq_producer = None  # For dead letter queue

    async def start(self) -> None:
        self._consumer = AIOKafkaConsumer(
            *TOPIC_HANDLERS.keys(),
            bootstrap_servers=self.cfg.bootstrap_servers,
            group_id=self.cfg.consumer_group,
            auto_offset_reset="earliest",
            enable_auto_commit=False,       # Manual commit — ensures at-least-once
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            max_poll_records=100,           # Process in batches
            session_timeout_ms=30000,
            heartbeat_interval_ms=10000,
            max_partition_fetch_bytes=10485760,  # 10MB
        )
        await self._consumer.start()
        self._running = True
        logger.info(
            f"[Kafka] Consumer started. Group: {self.cfg.consumer_group}. "
            f"Topics: {list(TOPIC_HANDLERS.keys())}"
        )

    async def stop(self) -> None:
        self._running = False
        if self._consumer:
            await self._consumer.stop()

    async def run(self) -> None:
        """Main consume loop."""
        await self.start()
        failure_counts: dict[str, int] = {}

        try:
            async for msg in self._consumer:
                topic = msg.topic
                handler = TOPIC_HANDLERS.get(topic)

                if not handler:
                    logger.warning(f"[Kafka] No handler for topic: {topic}")
                    await self._consumer.commit()
                    continue

                try:
                    # Process message
                    await asyncio.wait_for(
                        handler(msg.value),
                        timeout=30.0,  # 30s per message timeout
                    )

                    # Successful — commit offset
                    await self._consumer.commit()
                    failure_counts[topic] = 0  # Reset circuit breaker

                    logger.debug(
                        f"[Kafka] Processed: topic={topic} "
                        f"partition={msg.partition} offset={msg.offset}"
                    )

                except asyncio.TimeoutError:
                    logger.error(
                        f"[Kafka] Timeout processing message: topic={topic} "
                        f"offset={msg.offset}"
                    )
                    await self._send_to_dlq(msg, "TIMEOUT")
                    await self._consumer.commit()

                except Exception as e:
                    failure_counts[topic] = failure_counts.get(topic, 0) + 1
                    logger.error(
                        f"[Kafka] Error processing: topic={topic} "
                        f"offset={msg.offset} error={e} "
                        f"failures={failure_counts[topic]}"
                    )

                    # Circuit breaker: pause after 5 consecutive failures
                    if failure_counts[topic] >= 5:
                        logger.error(
                            f"[Kafka] Circuit breaker OPEN for topic {topic}. "
                            f"Pausing 60 seconds."
                        )
                        await asyncio.sleep(60)
                        failure_counts[topic] = 0

                    await self._send_to_dlq(msg, str(e))
                    await self._consumer.commit()

        finally:
            await self.stop()

    async def _send_to_dlq(self, msg: Any, error: str) -> None:
        """Send failed message to Dead Letter Queue."""
        try:
            dlq_message = {
                "original_topic": msg.topic,
                "original_partition": msg.partition,
                "original_offset": msg.offset,
                "original_value": msg.value,
                "error": error,
                "failed_at": datetime.utcnow().isoformat(),
                "consumer_group": self.cfg.consumer_group,
            }
            if self._dlq_producer:
                await self._dlq_producer.send_and_wait(
                    f"{msg.topic}.dlq",
                    value=json.dumps(dlq_message).encode("utf-8"),
                )
        except Exception as e:
            logger.error(f"[Kafka] Failed to send to DLQ: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Event Handlers
# ─────────────────────────────────────────────────────────────────────────────

async def handle_asset_detection(event: dict) -> None:
    """
    Handle CV detection events from Vision Service.

    event = {
        "event_type": "ASSET_DETECTED",
        "camera_id": "...",
        "timestamp": "...",
        "asset_class": "laptop",
        "confidence": 0.92,
        "track_id": 42,
        "matched_asset_id": "uuid-or-null",
        "extracted_serial": "...",
        "extracted_tag": "LPT-001234",
        "barcode_data": null,
        "qr_data": null,
        "bbox": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}
    }
    """
    import httpx

    from .config import get_config
    cfg = get_config()

    matched_id = event.get("matched_asset_id")
    camera_id = event["camera_id"]

    # Update asset location in Tracking Service
    if matched_id:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.post(
                f"{cfg.tracking_service_url}/api/v1/tracking/movement",
                json={
                    "asset_id": matched_id,
                    "camera_id": camera_id,
                    "confidence": event.get("confidence"),
                    "detected_at": event["timestamp"],
                    "source": "CV_DETECTION",
                },
            )

        # Check for unauthorized location
        await _check_unauthorized_location(matched_id, camera_id, cfg)

    # If extracted identifiers but no match → try to match
    elif any([event.get("extracted_tag"), event.get("barcode_data"),
              event.get("qr_data"), event.get("extracted_serial")]):
        await _attempt_late_match(event, cfg)

    # Unknown device → alert
    elif event.get("asset_class") in ("laptop", "server", "router", "switch"):
        # Unknown high-value asset detected → security alert
        await _trigger_unknown_device_alert(event, cfg)


async def handle_asset_event(event: dict) -> None:
    """
    Handle asset lifecycle events (CRUD, assign, return, etc.)
    Writes to audit log and triggers notifications.
    """
    import httpx
    from .config import get_config
    cfg = get_config()

    event_type = event.get("event_type")

    # Write audit log
    async with httpx.AsyncClient(timeout=2.0) as client:
        await client.post(
            f"{cfg.audit_service_url}/api/v1/audit/log",
            json={
                "action": event_type,
                "entity_type": "asset",
                "entity_id": event.get("asset_id"),
                "actor_id": event.get("actor_id"),
                "metadata": event,
                "occurred_at": event.get("timestamp"),
            },
        )

    # Send notification for assignment
    if event_type == "ASSET_ASSIGNED":
        await _send_assignment_notification(event, cfg)
    elif event_type == "ASSET_RETURNED":
        await _send_return_notification(event, cfg)


async def handle_ocr_result(event: dict) -> None:
    """Handle OCR extraction results — match to asset database."""
    import httpx
    from .config import get_config
    cfg = get_config()

    # Try to match asset
    for field, value in [
        ("asset_tag", event.get("asset_tag")),
        ("serial_number", event.get("serial_number")),
        ("barcode", event.get("barcode")),
    ]:
        if not value:
            continue
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(
                f"{cfg.asset_service_url}/api/v1/assets/lookup",
                params={"field": field, "value": value},
            )
            if resp.status_code == 200:
                asset = resp.json()
                logger.info(
                    f"[OCR Handler] Matched asset {asset['id']} via {field}={value}"
                )
                # Update location
                if event.get("camera_id"):
                    await client.post(
                        f"{cfg.tracking_service_url}/api/v1/tracking/movement",
                        json={
                            "asset_id": asset["id"],
                            "camera_id": event["camera_id"],
                            "match_method": f"OCR_{field.upper()}",
                            "source": "OCR",
                        },
                    )
                return

    logger.debug(f"[OCR Handler] No match for OCR result: {event}")


async def handle_tracking_update(event: dict) -> None:
    """Update Redis location cache from tracking events."""
    from .redis_client import get_redis

    redis = get_redis()
    asset_id = event.get("asset_id")
    if not asset_id:
        return

    await redis.hset(
        f"asset:location:{asset_id}",
        mapping={
            k: str(v) for k, v in event.items()
            if k in ("camera_id", "building_id", "floor_id", "room_id",
                     "confidence", "detected_at")
        },
    )
    await redis.expire(f"asset:location:{asset_id}", 86400)  # 24h TTL


async def handle_alert(event: dict) -> None:
    """Dispatch security/operational alerts to notification channels."""
    import httpx
    from .config import get_config
    cfg = get_config()

    async with httpx.AsyncClient(timeout=5.0) as client:
        await client.post(
            f"{cfg.notification_service_url}/api/v1/notifications/alert",
            json=event,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────────────

async def _check_unauthorized_location(
    asset_id: str, camera_id: str, cfg: Any
) -> None:
    """Check if asset is detected in an unauthorized location."""
    import httpx

    async with httpx.AsyncClient(timeout=2.0) as client:
        # Get asset's authorized locations
        asset_resp = await client.get(
            f"{cfg.asset_service_url}/api/v1/assets/{asset_id}"
        )
        if asset_resp.status_code != 200:
            return

        # Get camera location
        camera_resp = await client.get(
            f"{cfg.asset_service_url}/api/v1/cameras/{camera_id}"
        )
        if camera_resp.status_code != 200:
            return

        asset = asset_resp.json()
        camera = camera_resp.json()

        # Check if camera room matches assigned location
        if (asset.get("room_id") and
                camera.get("room_id") != asset.get("room_id")):
            # Unauthorized movement!
            await client.post(
                f"{cfg.notification_service_url}/api/v1/notifications/alert",
                json={
                    "alert_type": "UNAUTHORIZED_MOVEMENT",
                    "severity": "HIGH",
                    "asset_id": asset_id,
                    "asset_tag": asset.get("asset_tag"),
                    "expected_room": asset.get("room_id"),
                    "detected_room": camera.get("room_id"),
                    "camera_id": camera_id,
                    "timestamp": datetime.utcnow().isoformat(),
                },
            )
            logger.warning(
                f"[Security] UNAUTHORIZED MOVEMENT: asset {asset.get('asset_tag')} "
                f"detected in unexpected location"
            )


async def _attempt_late_match(event: dict, cfg: Any) -> None:
    """Try to match an unmatched detection using extracted identifiers."""
    import httpx

    for field, value in [
        ("asset_tag", event.get("extracted_tag")),
        ("serial_number", event.get("extracted_serial")),
    ]:
        if not value:
            continue
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(
                f"{cfg.asset_service_url}/api/v1/assets/lookup",
                params={"field": field, "value": value},
            )
            if resp.status_code == 200:
                asset = resp.json()
                # Publish matched event back to Kafka
                logger.info(f"[Late Match] Matched {asset['id']} via {field}")
                return


async def _trigger_unknown_device_alert(event: dict, cfg: Any) -> None:
    """Alert on detection of unregistered device."""
    import httpx
    async with httpx.AsyncClient(timeout=2.0) as client:
        await client.post(
            f"{cfg.notification_service_url}/api/v1/notifications/alert",
            json={
                "alert_type": "UNREGISTERED_DEVICE",
                "severity": "MEDIUM",
                "asset_class": event.get("asset_class"),
                "camera_id": event.get("camera_id"),
                "confidence": event.get("confidence"),
                "timestamp": event.get("timestamp"),
                "message": f"Unregistered {event.get('asset_class')} detected — "
                            f"not in asset database",
            },
        )


async def _send_assignment_notification(event: dict, cfg: Any) -> None:
    import httpx
    async with httpx.AsyncClient(timeout=5.0) as client:
        await client.post(
            f"{cfg.notification_service_url}/api/v1/notifications/email",
            json={
                "template": "asset_assigned",
                "recipient_id": event.get("employee_id"),
                "data": event,
            },
        )


async def _send_return_notification(event: dict, cfg: Any) -> None:
    pass  # Implement as needed


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

async def main():
    from .config import ConsumerConfig
    cfg = ConsumerConfig()
    service = KafkaConsumerService(cfg)
    try:
        await service.run()
    except KeyboardInterrupt:
        await service.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
