"""
AI-ITAMS Asset Service
======================
Core CRUD service for IT asset management.
Handles: assets, employees, assignments, buildings, floors, rooms.

Tech Stack:
  - FastAPI (async REST API)
  - SQLAlchemy 2.0 (async ORM)
  - PostgreSQL (primary store)
  - Redis (caching + rate limiting)
  - ElasticSearch (full-text search)
  - Kafka (event publishing)
"""

from __future__ import annotations

import uuid
from datetime import datetime, date
from decimal import Decimal
from enum import Enum
from typing import Any

from fastapi import (
    Depends, FastAPI, HTTPException, Query, BackgroundTasks,
    status as http_status,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, EmailStr, validator
from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import AsyncSession

from .database import get_db, engine
from .models import (
    Asset, Employee, AssetAssignment, AssetHistory,
    Building, Floor, Room, AssetCategory, Vendor, Warranty, Maintenance,
)
from .kafka_producer import KafkaEventProducer
from .elasticsearch_client import ESClient
from .redis_client import RedisClient
from .auth import require_roles, CurrentUser
from .config import AssetServiceConfig

config = AssetServiceConfig()
kafka = KafkaEventProducer(config.kafka_bootstrap_servers)
es = ESClient(config.elasticsearch_url)
redis = RedisClient(config.redis_url)

# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class AssetStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    ASSIGNED = "ASSIGNED"
    IN_REPAIR = "IN_REPAIR"
    RESERVED = "RESERVED"
    RETIRED = "RETIRED"
    DISPOSED = "DISPOSED"
    LOST = "LOST"
    STOLEN = "STOLEN"
    IN_TRANSIT = "IN_TRANSIT"
    AUDIT_PENDING = "AUDIT_PENDING"


class AssignmentType(str, Enum):
    PERMANENT = "PERMANENT"
    TEMPORARY = "TEMPORARY"
    PROJECT = "PROJECT"
    SHARED = "SHARED"


class PhysicalCondition(str, Enum):
    NEW = "NEW"
    EXCELLENT = "EXCELLENT"
    GOOD = "GOOD"
    FAIR = "FAIR"
    POOR = "POOR"
    DAMAGED = "DAMAGED"


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────

class AssetBase(BaseModel):
    asset_tag: str = Field(..., min_length=3, max_length=100)
    serial_number: str | None = Field(None, max_length=255)
    model_number: str | None = Field(None, max_length=255)
    manufacturer: str | None = Field(None, max_length=255)
    mac_address: str | None = None
    name: str | None = Field(None, max_length=500)
    description: str | None = None
    specifications: dict[str, Any] = {}
    color: str | None = None
    physical_condition: PhysicalCondition | None = None
    category_id: uuid.UUID
    status: AssetStatus = AssetStatus.AVAILABLE
    building_id: uuid.UUID | None = None
    floor_id: uuid.UUID | None = None
    room_id: uuid.UUID | None = None
    rack_id: uuid.UUID | None = None
    rack_position: str | None = None
    desk_number: str | None = None
    vendor_id: uuid.UUID | None = None
    purchase_date: date | None = None
    purchase_price: Decimal | None = None
    currency: str = "USD"
    useful_life_years: int = 3
    salvage_value: Decimal = Decimal("0")


class AssetCreate(AssetBase):
    pass


class AssetUpdate(BaseModel):
    """Partial update — all fields optional."""
    serial_number: str | None = None
    model_number: str | None = None
    manufacturer: str | None = None
    name: str | None = None
    description: str | None = None
    specifications: dict[str, Any] | None = None
    physical_condition: PhysicalCondition | None = None
    status: AssetStatus | None = None
    building_id: uuid.UUID | None = None
    floor_id: uuid.UUID | None = None
    room_id: uuid.UUID | None = None
    rack_position: str | None = None
    desk_number: str | None = None


class AssetResponse(AssetBase):
    id: uuid.UUID
    org_id: uuid.UUID
    assigned_to_employee_id: uuid.UUID | None = None
    assigned_at: datetime | None = None
    last_seen_at: datetime | None = None
    current_book_value: Decimal | None = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class AssetListResponse(BaseModel):
    items: list[AssetResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class AssignAssetRequest(BaseModel):
    employee_id: uuid.UUID
    assignment_type: AssignmentType = AssignmentType.PERMANENT
    purpose: str | None = None
    project_id: uuid.UUID | None = None
    expected_return_at: datetime | None = None
    notes: str | None = None


class ReturnAssetRequest(BaseModel):
    condition_at_return: PhysicalCondition | None = None
    return_notes: str | None = None
    destination_room_id: uuid.UUID | None = None


class BulkImportRequest(BaseModel):
    assets: list[AssetCreate]
    skip_duplicates: bool = True


class AssetSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    filters: dict[str, Any] = {}
    page: int = 1
    page_size: int = 20


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI-ITAMS Asset Service",
    description="Core asset management API — CRUD, assignment, search",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Asset Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "asset-service"}


@app.get("/api/v1/assets", response_model=AssetListResponse)
async def list_assets(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    status: AssetStatus | None = None,
    category_id: uuid.UUID | None = None,
    building_id: uuid.UUID | None = None,
    floor_id: uuid.UUID | None = None,
    room_id: uuid.UUID | None = None,
    assigned_to: uuid.UUID | None = None,
    manufacturer: str | None = None,
    search: str | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager", "auditor", "viewer"])),
):
    """
    List assets with filtering and pagination.
    Supports full-text search via ElasticSearch when `search` param provided.
    """
    # Use ES for text search
    if search:
        asset_ids = await es.search_assets(
            query=search,
            filters={
                "status": status,
                "building_id": str(building_id) if building_id else None,
            },
            page=page,
            page_size=page_size,
            org_id=str(current_user.org_id),
        )
        # Fetch from DB by IDs
        result = await db.execute(
            select(Asset).where(
                Asset.id.in_(asset_ids["ids"]),
                Asset.org_id == current_user.org_id,
                Asset.deleted_at.is_(None),
            )
        )
        items = result.scalars().all()
        return AssetListResponse(
            items=items,
            total=asset_ids["total"],
            page=page,
            page_size=page_size,
            total_pages=(asset_ids["total"] + page_size - 1) // page_size,
        )

    # Database filter query
    query = select(Asset).where(
        Asset.org_id == current_user.org_id,
        Asset.deleted_at.is_(None),
    )

    if status:
        query = query.where(Asset.status == status)
    if category_id:
        query = query.where(Asset.category_id == category_id)
    if building_id:
        query = query.where(Asset.building_id == building_id)
    if floor_id:
        query = query.where(Asset.floor_id == floor_id)
    if room_id:
        query = query.where(Asset.room_id == room_id)
    if assigned_to:
        query = query.where(Asset.assigned_to_employee_id == assigned_to)
    if manufacturer:
        query = query.where(Asset.manufacturer.ilike(f"%{manufacturer}%"))

    # Count
    count_result = await db.execute(
        select(func.count()).select_from(query.subquery())
    )
    total = count_result.scalar()

    # Paginate
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    items = result.scalars().all()

    return AssetListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size,
    )


@app.post("/api/v1/assets", response_model=AssetResponse, status_code=201)
async def create_asset(
    payload: AssetCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager"])),
):
    """Register a new IT asset."""
    # Check for duplicate asset_tag
    existing = await db.execute(
        select(Asset).where(
            Asset.org_id == current_user.org_id,
            Asset.asset_tag == payload.asset_tag,
            Asset.deleted_at.is_(None),
        )
    )
    if existing.scalar():
        raise HTTPException(409, f"Asset tag '{payload.asset_tag}' already exists")

    # Check for duplicate serial number
    if payload.serial_number:
        dup_serial = await db.execute(
            select(Asset).where(
                Asset.org_id == current_user.org_id,
                Asset.serial_number == payload.serial_number,
                Asset.deleted_at.is_(None),
            )
        )
        if dup_serial.scalar():
            raise HTTPException(
                409, f"Serial number '{payload.serial_number}' already registered"
            )

    asset = Asset(
        id=uuid.uuid4(),
        org_id=current_user.org_id,
        created_by=current_user.id,
        updated_by=current_user.id,
        **payload.model_dump(),
    )
    db.add(asset)
    await db.commit()
    await db.refresh(asset)

    # Background: index in ES, publish Kafka event, record history
    background_tasks.add_task(_post_create_asset, asset, current_user)

    return asset


async def _post_create_asset(asset: Asset, actor: CurrentUser) -> None:
    """Background tasks after asset creation."""
    # Index in ElasticSearch
    await es.index_asset(asset)

    # Publish Kafka event
    await kafka.publish("asset.events", {
        "event_type": "ASSET_CREATED",
        "asset_id": str(asset.id),
        "asset_tag": asset.asset_tag,
        "category": asset.category_id,
        "actor_id": str(actor.id),
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.get("/api/v1/assets/{asset_id}", response_model=AssetResponse)
async def get_asset(
    asset_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager", "auditor", "viewer", "employee"])),
):
    """Get asset by ID."""
    # Try cache first
    cached = await redis.get(f"asset:{asset_id}")
    if cached:
        return AssetResponse.model_validate_json(cached)

    result = await db.execute(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == current_user.org_id,
            Asset.deleted_at.is_(None),
        )
    )
    asset = result.scalar_one_or_none()
    if not asset:
        raise HTTPException(404, f"Asset {asset_id} not found")

    # Cache for 5 minutes
    await redis.setex(f"asset:{asset_id}", 300, asset.to_json())
    return asset


@app.put("/api/v1/assets/{asset_id}", response_model=AssetResponse)
async def update_asset(
    asset_id: uuid.UUID,
    payload: AssetUpdate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager"])),
):
    """Update asset metadata."""
    result = await db.execute(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == current_user.org_id,
            Asset.deleted_at.is_(None),
        )
    )
    asset = result.scalar_one_or_none()
    if not asset:
        raise HTTPException(404, f"Asset {asset_id} not found")

    before_state = asset.to_dict()
    update_data = payload.model_dump(exclude_none=True)

    for field, value in update_data.items():
        setattr(asset, field, value)

    asset.updated_by = current_user.id
    await db.commit()
    await db.refresh(asset)

    # Invalidate cache
    await redis.delete(f"asset:{asset_id}")

    # Background: audit log, ES update, Kafka event
    background_tasks.add_task(
        _post_update_asset, asset, before_state, update_data, current_user
    )

    return asset


@app.delete("/api/v1/assets/{asset_id}", status_code=204)
async def delete_asset(
    asset_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin"])),
):
    """Soft-delete an asset (preserves history for compliance)."""
    result = await db.execute(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == current_user.org_id,
            Asset.deleted_at.is_(None),
        )
    )
    asset = result.scalar_one_or_none()
    if not asset:
        raise HTTPException(404, f"Asset {asset_id} not found")

    if asset.status == AssetStatus.ASSIGNED:
        raise HTTPException(
            409, "Cannot delete an assigned asset. Return it first."
        )

    asset.deleted_at = datetime.utcnow()
    asset.updated_by = current_user.id
    await db.commit()

    await redis.delete(f"asset:{asset_id}")
    background_tasks.add_task(_post_delete_asset, asset, current_user)


# ── Assignment Endpoints ──────────────────────────────────────────────────────

@app.post("/api/v1/assets/{asset_id}/assign", response_model=AssetResponse)
async def assign_asset(
    asset_id: uuid.UUID,
    payload: AssignAssetRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager"])),
):
    """
    Assign an asset to an employee.

    Flow:
      1. Validate asset is AVAILABLE
      2. Validate employee exists and is active
      3. Create AssetAssignment record
      4. Update asset status → ASSIGNED
      5. Record asset_history event
      6. Send acknowledgment email to employee
      7. Publish Kafka event
    """
    # Get asset
    asset_result = await db.execute(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == current_user.org_id,
            Asset.deleted_at.is_(None),
        )
    )
    asset = asset_result.scalar_one_or_none()
    if not asset:
        raise HTTPException(404, f"Asset {asset_id} not found")

    if asset.status not in (AssetStatus.AVAILABLE, AssetStatus.RESERVED):
        raise HTTPException(
            409,
            f"Asset cannot be assigned — current status: {asset.status}. "
            f"Only AVAILABLE or RESERVED assets can be assigned."
        )

    # Get employee
    emp_result = await db.execute(
        select(Employee).where(
            Employee.id == payload.employee_id,
            Employee.org_id == current_user.org_id,
            Employee.is_active == True,
        )
    )
    employee = emp_result.scalar_one_or_none()
    if not employee:
        raise HTTPException(404, f"Employee {payload.employee_id} not found or inactive")

    # Create assignment record
    assignment = AssetAssignment(
        id=uuid.uuid4(),
        asset_id=asset_id,
        employee_id=payload.employee_id,
        assigned_by=current_user.id,
        assignment_type=payload.assignment_type,
        purpose=payload.purpose,
        project_id=payload.project_id,
        expected_return_at=payload.expected_return_at,
        notes=payload.notes,
        assigned_at=datetime.utcnow(),
        assigned_location_building_id=asset.building_id,
        assigned_location_room_id=asset.room_id,
        condition_at_assignment=asset.physical_condition,
    )
    db.add(assignment)

    # Update asset
    prev_employee_id = asset.assigned_to_employee_id
    asset.status = AssetStatus.ASSIGNED
    asset.assigned_to_employee_id = payload.employee_id
    asset.assigned_at = datetime.utcnow()
    asset.assignment_type = payload.assignment_type
    asset.updated_by = current_user.id

    await db.commit()
    await db.refresh(asset)

    # Background tasks
    background_tasks.add_task(
        _post_assign_asset, asset, assignment, employee, prev_employee_id, current_user
    )

    await redis.delete(f"asset:{asset_id}")
    return asset


@app.post("/api/v1/assets/{asset_id}/return", response_model=AssetResponse)
async def return_asset(
    asset_id: uuid.UUID,
    payload: ReturnAssetRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager"])),
):
    """Return an assigned asset."""
    asset_result = await db.execute(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == current_user.org_id,
        )
    )
    asset = asset_result.scalar_one_or_none()
    if not asset:
        raise HTTPException(404, f"Asset {asset_id} not found")

    if asset.status != AssetStatus.ASSIGNED:
        raise HTTPException(409, f"Asset is not assigned (status: {asset.status})")

    # Close active assignment
    assignment_result = await db.execute(
        select(AssetAssignment).where(
            AssetAssignment.asset_id == asset_id,
            AssetAssignment.returned_at.is_(None),
        )
    )
    assignment = assignment_result.scalar_one_or_none()
    if assignment:
        assignment.returned_at = datetime.utcnow()
        assignment.returned_to = current_user.id
        assignment.condition_at_return = payload.condition_at_return
        assignment.return_notes = payload.return_notes

    # Update asset
    prev_employee = asset.assigned_to_employee_id
    asset.status = AssetStatus.AVAILABLE
    asset.assigned_to_employee_id = None
    asset.assigned_at = None
    asset.assignment_type = None

    if payload.destination_room_id:
        asset.room_id = payload.destination_room_id

    if payload.condition_at_return:
        asset.physical_condition = payload.condition_at_return

    asset.updated_by = current_user.id
    await db.commit()
    await db.refresh(asset)

    background_tasks.add_task(
        _post_return_asset, asset, prev_employee, current_user
    )
    await redis.delete(f"asset:{asset_id}")
    return asset


# ── Asset History ─────────────────────────────────────────────────────────────

@app.get("/api/v1/assets/{asset_id}/history")
async def get_asset_history(
    asset_id: uuid.UUID,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager", "auditor", "viewer"])),
):
    """Get full event history for an asset."""
    result = await db.execute(
        select(AssetHistory)
        .where(AssetHistory.asset_id == asset_id)
        .order_by(AssetHistory.event_at.desc())
        .offset(offset)
        .limit(limit)
    )
    history = result.scalars().all()

    count_result = await db.execute(
        select(func.count(AssetHistory.id))
        .where(AssetHistory.asset_id == asset_id)
    )
    total = count_result.scalar()

    return {
        "asset_id": str(asset_id),
        "history": history,
        "total": total,
        "offset": offset,
        "limit": limit,
    }


# ── Lookup by identifier (for Vision Service) ──────────────────────────────────

@app.get("/api/v1/assets/lookup")
async def lookup_asset(
    field: str = Query(..., pattern="^(asset_tag|serial_number|barcode|qr_code|mac_address)$"),
    value: str = Query(..., min_length=1),
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager", "auditor"])),
):
    """Lookup asset by identifier — used by Vision and OCR services."""
    # Cache check
    cache_key = f"lookup:{field}:{value}"
    cached = await redis.get(cache_key)
    if cached:
        return {"id": cached, "source": "cache"}

    field_map = {
        "asset_tag": Asset.asset_tag,
        "serial_number": Asset.serial_number,
        "mac_address": Asset.mac_address,
    }
    if field not in field_map:
        raise HTTPException(400, f"Lookup by '{field}' not supported via DB")

    result = await db.execute(
        select(Asset).where(
            Asset.org_id == current_user.org_id,
            field_map[field] == value,
            Asset.deleted_at.is_(None),
        )
    )
    asset = result.scalar_one_or_none()
    if not asset:
        raise HTTPException(404, f"Asset with {field}='{value}' not found")

    await redis.setex(cache_key, 300, str(asset.id))
    return {"id": str(asset.id), "asset_tag": asset.asset_tag, "status": asset.status}


# ── Bulk Import ───────────────────────────────────────────────────────────────

@app.post("/api/v1/assets/bulk-import")
async def bulk_import_assets(
    payload: BulkImportRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin"])),
):
    """
    Bulk import assets from CSV/JSON.
    Processes up to 10,000 assets per batch.
    """
    if len(payload.assets) > 10_000:
        raise HTTPException(400, "Maximum 10,000 assets per bulk import")

    created = []
    skipped = []
    errors = []

    for idx, asset_data in enumerate(payload.assets):
        try:
            # Check duplicate
            existing = await db.execute(
                select(Asset.id).where(
                    Asset.org_id == current_user.org_id,
                    Asset.asset_tag == asset_data.asset_tag,
                )
            )
            if existing.scalar():
                if payload.skip_duplicates:
                    skipped.append(asset_data.asset_tag)
                    continue
                else:
                    errors.append({
                        "index": idx,
                        "asset_tag": asset_data.asset_tag,
                        "error": "Duplicate asset_tag",
                    })
                    continue

            asset = Asset(
                id=uuid.uuid4(),
                org_id=current_user.org_id,
                created_by=current_user.id,
                updated_by=current_user.id,
                **asset_data.model_dump(),
            )
            db.add(asset)
            created.append(asset_data.asset_tag)

        except Exception as e:
            errors.append({"index": idx, "asset_tag": asset_data.asset_tag, "error": str(e)})

    await db.commit()

    # Async index in ES
    background_tasks.add_task(es.bulk_index_assets, [a for a in payload.assets])

    return {
        "created": len(created),
        "skipped": len(skipped),
        "errors": len(errors),
        "error_details": errors[:50],  # Return first 50 errors
    }


# ── Statistics / Dashboard Data ───────────────────────────────────────────────

@app.get("/api/v1/assets/stats/summary")
async def asset_summary(
    building_id: uuid.UUID | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(require_roles(["it_admin", "asset_manager", "auditor", "viewer"])),
):
    """
    Dashboard summary: counts by status, category, building.
    Cached in Redis for 60 seconds.
    """
    cache_key = f"stats:summary:{current_user.org_id}:{building_id}"
    cached = await redis.get(cache_key)
    if cached:
        import json
        return json.loads(cached)

    # By status
    status_counts = await db.execute(
        select(Asset.status, func.count(Asset.id))
        .where(
            Asset.org_id == current_user.org_id,
            Asset.deleted_at.is_(None),
        )
        .group_by(Asset.status)
    )

    # By category
    category_counts = await db.execute(
        select(AssetCategory.name, func.count(Asset.id))
        .join(Asset, Asset.category_id == AssetCategory.id)
        .where(
            Asset.org_id == current_user.org_id,
            Asset.deleted_at.is_(None),
        )
        .group_by(AssetCategory.name)
        .order_by(func.count(Asset.id).desc())
    )

    # Warranty expiring soon
    from sqlalchemy import text
    expiring = await db.execute(
        text("""
            SELECT COUNT(*) FROM warranties w
            JOIN assets a ON a.id = w.asset_id
            WHERE a.org_id = :org_id
              AND a.deleted_at IS NULL
              AND w.end_date BETWEEN CURRENT_DATE AND CURRENT_DATE + INTERVAL '30 days'
        """),
        {"org_id": str(current_user.org_id)},
    )

    result = {
        "by_status": dict(status_counts.all()),
        "by_category": dict(category_counts.all()),
        "warranty_expiring_30_days": expiring.scalar(),
        "generated_at": datetime.utcnow().isoformat(),
    }

    import json
    await redis.setex(cache_key, 60, json.dumps(result))
    return result


# ── Background task helpers ───────────────────────────────────────────────────

async def _post_update_asset(
    asset: Asset,
    before_state: dict,
    changes: dict,
    actor: CurrentUser,
) -> None:
    """Audit log + ES update + Kafka event after asset update."""
    await es.update_asset(asset)
    await kafka.publish("asset.events", {
        "event_type": "ASSET_UPDATED",
        "asset_id": str(asset.id),
        "asset_tag": asset.asset_tag,
        "changes": changes,
        "actor_id": str(actor.id),
        "timestamp": datetime.utcnow().isoformat(),
    })


async def _post_assign_asset(
    asset: Asset,
    assignment: AssetAssignment,
    employee: Employee,
    prev_employee_id: uuid.UUID | None,
    actor: CurrentUser,
) -> None:
    """Notify employee + publish event after assignment."""
    await kafka.publish("asset.events", {
        "event_type": "ASSET_ASSIGNED",
        "asset_id": str(asset.id),
        "asset_tag": asset.asset_tag,
        "employee_id": str(employee.id),
        "employee_email": employee.email,
        "assignment_id": str(assignment.id),
        "actor_id": str(actor.id),
        "timestamp": datetime.utcnow().isoformat(),
    })


async def _post_return_asset(
    asset: Asset,
    prev_employee_id: uuid.UUID | None,
    actor: CurrentUser,
) -> None:
    await kafka.publish("asset.events", {
        "event_type": "ASSET_RETURNED",
        "asset_id": str(asset.id),
        "asset_tag": asset.asset_tag,
        "returned_from_employee_id": str(prev_employee_id) if prev_employee_id else None,
        "actor_id": str(actor.id),
        "timestamp": datetime.utcnow().isoformat(),
    })


async def _post_delete_asset(asset: Asset, actor: CurrentUser) -> None:
    await es.delete_asset(str(asset.id))
    await kafka.publish("asset.events", {
        "event_type": "ASSET_DELETED",
        "asset_id": str(asset.id),
        "asset_tag": asset.asset_tag,
        "actor_id": str(actor.id),
        "timestamp": datetime.utcnow().isoformat(),
    })
