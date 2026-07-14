# Database Schema — AI-ITAMS
## Enterprise IT Asset Management System
### PostgreSQL + MongoDB + Redis Design

---

## 1. PostgreSQL — Relational Core (OLTP)

### Enable Required Extensions

```sql
-- Run as superuser
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "vector";        -- pgvector for RAG embeddings
CREATE EXTENSION IF NOT EXISTS "pg_trgm";       -- trigram index for fuzzy search
CREATE EXTENSION IF NOT EXISTS "btree_gin";     -- composite GIN indexes
CREATE EXTENSION IF NOT EXISTS "timescaledb";   -- time-series for asset_history
```

---

### Table: organizations

```sql
CREATE TABLE organizations (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            VARCHAR(255) NOT NULL,
    code            VARCHAR(50) UNIQUE NOT NULL,      -- e.g., "GOOGLE-US"
    country         VARCHAR(100),
    timezone        VARCHAR(100) DEFAULT 'UTC',
    settings        JSONB DEFAULT '{}',
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_organizations_code ON organizations(code);
```

---

### Table: departments

```sql
CREATE TABLE departments (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id          UUID NOT NULL REFERENCES organizations(id),
    name            VARCHAR(255) NOT NULL,
    code            VARCHAR(50) NOT NULL,
    parent_id       UUID REFERENCES departments(id),   -- hierarchical departments
    head_employee_id UUID,                             -- FK added after employees table
    cost_center     VARCHAR(100),
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(org_id, code)
);

CREATE INDEX idx_departments_org ON departments(org_id);
CREATE INDEX idx_departments_parent ON departments(parent_id);
```

---

### Table: employees

```sql
CREATE TABLE employees (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id              UUID NOT NULL REFERENCES organizations(id),
    emp_id              VARCHAR(100) NOT NULL,          -- HR employee ID
    first_name          VARCHAR(150) NOT NULL,
    last_name           VARCHAR(150) NOT NULL,
    email               VARCHAR(255) NOT NULL,
    phone               VARCHAR(50),
    department_id       UUID REFERENCES departments(id),
    manager_id          UUID REFERENCES employees(id),
    designation         VARCHAR(255),
    employment_type     VARCHAR(50) CHECK (employment_type IN (
                            'FULL_TIME','PART_TIME','CONTRACT','INTERN','VENDOR'
                        )),
    office_location_id  UUID,                           -- FK to rooms
    hire_date           DATE,
    exit_date           DATE,
    is_active           BOOLEAN DEFAULT TRUE,
    -- Security
    ldap_dn             VARCHAR(500),
    sso_subject         VARCHAR(500),
    -- Personal data encrypted
    phone_encrypted     BYTEA,
    -- Audit
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW(),
    deleted_at          TIMESTAMPTZ,                    -- soft delete for GDPR
    UNIQUE(org_id, emp_id),
    UNIQUE(org_id, email)
);

CREATE INDEX idx_employees_org ON employees(org_id);
CREATE INDEX idx_employees_dept ON employees(department_id);
CREATE INDEX idx_employees_manager ON employees(manager_id);
CREATE INDEX idx_employees_email ON employees(email);
CREATE INDEX idx_employees_active ON employees(is_active) WHERE is_active = TRUE;
-- Trigram index for fuzzy name search
CREATE INDEX idx_employees_name_trgm ON employees USING gin(
    (first_name || ' ' || last_name) gin_trgm_ops
);
```

---

### Table: buildings

```sql
CREATE TABLE buildings (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id          UUID NOT NULL REFERENCES organizations(id),
    name            VARCHAR(255) NOT NULL,
    code            VARCHAR(50) NOT NULL,
    address         TEXT,
    city            VARCHAR(100),
    state           VARCHAR(100),
    country         VARCHAR(100),
    postal_code     VARCHAR(20),
    latitude        DECIMAL(10,8),
    longitude       DECIMAL(11,8),
    total_floors    INTEGER DEFAULT 1,
    metadata        JSONB DEFAULT '{}',
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(org_id, code)
);

CREATE INDEX idx_buildings_org ON buildings(org_id);
CREATE INDEX idx_buildings_location ON buildings USING gist(
    point(longitude, latitude)
);
```

---

### Table: floors

```sql
CREATE TABLE floors (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    building_id     UUID NOT NULL REFERENCES buildings(id),
    floor_number    INTEGER NOT NULL,
    name            VARCHAR(100),
    floor_plan_url  VARCHAR(500),           -- S3 URL to SVG/PNG floor plan
    floor_plan_data JSONB,                  -- GeoJSON of rooms/desks
    total_area_sqft DECIMAL(10,2),
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(building_id, floor_number)
);

CREATE INDEX idx_floors_building ON floors(building_id);
```

---

### Table: rooms

```sql
CREATE TABLE rooms (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    floor_id        UUID NOT NULL REFERENCES floors(id),
    name            VARCHAR(255) NOT NULL,
    room_number     VARCHAR(50),
    room_type       VARCHAR(100) CHECK (room_type IN (
                        'OFFICE','MEETING_ROOM','SERVER_ROOM','STORAGE',
                        'RECEPTION','CAFETERIA','LOBBY','DATA_CENTER',
                        'NETWORK_CLOSET','PRINT_ROOM','LAB','OTHER'
                    )),
    capacity        INTEGER,
    area_sqft       DECIMAL(10,2),
    -- Camera coverage
    camera_ids      UUID[],                 -- cameras covering this room
    -- Access control
    access_level    INTEGER DEFAULT 1,      -- 1=open, 2=badge, 3=biometric
    metadata        JSONB DEFAULT '{}',
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_rooms_floor ON rooms(floor_id);
CREATE INDEX idx_rooms_type ON rooms(room_type);
```

---

### Table: asset_categories

```sql
CREATE TABLE asset_categories (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                VARCHAR(255) NOT NULL UNIQUE,
    code                VARCHAR(50) NOT NULL UNIQUE,    -- e.g., "LAPTOP"
    parent_id           UUID REFERENCES asset_categories(id),
    description         TEXT,
    -- CV model configuration
    yolo_class_id       INTEGER,                        -- YOLO class index
    detection_confidence DECIMAL(5,4) DEFAULT 0.70,    -- per-class threshold
    -- Lifecycle defaults
    default_depreciation_years  INTEGER DEFAULT 3,
    default_warranty_years      INTEGER DEFAULT 1,
    -- Asset tag format
    tag_prefix          VARCHAR(20),                    -- e.g., "LPT", "MON"
    tag_sequence_start  BIGINT DEFAULT 1,
    icon_url            VARCHAR(500),
    is_active           BOOLEAN DEFAULT TRUE,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_asset_categories_code ON asset_categories(code);
CREATE INDEX idx_asset_categories_parent ON asset_categories(parent_id);

-- Seed data
INSERT INTO asset_categories (name, code, yolo_class_id, tag_prefix, default_depreciation_years) VALUES
    ('Laptop',              'LAPTOP',       0,  'LPT', 3),
    ('Monitor',             'MONITOR',      1,  'MON', 5),
    ('Docking Station',     'DOCK',         2,  'DCK', 3),
    ('Keyboard',            'KEYBOARD',     3,  'KBD', 5),
    ('Mouse',               'MOUSE',        4,  'MSE', 5),
    ('Printer',             'PRINTER',      5,  'PRT', 5),
    ('Router',              'ROUTER',       6,  'RTR', 7),
    ('Switch',              'SWITCH',       7,  'SWT', 7),
    ('Server',              'SERVER',       8,  'SRV', 5),
    ('Desktop',             'DESKTOP',      9,  'DSK', 4),
    ('Mobile Phone',        'MOBILE',       10, 'MOB', 2),
    ('Tablet',              'TABLET',       11, 'TAB', 3),
    ('CCTV Camera',         'CCTV',         12, 'CAM', 7),
    ('UPS',                 'UPS',          13, 'UPS', 5),
    ('Projector',           'PROJECTOR',    14, 'PRJ', 7),
    ('Meeting Room Device', 'MEETROOM',     15, 'MRD', 5);
```

---

### Table: vendors

```sql
CREATE TABLE vendors (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id          UUID NOT NULL REFERENCES organizations(id),
    name            VARCHAR(255) NOT NULL,
    code            VARCHAR(100),
    vendor_type     VARCHAR(50) CHECK (vendor_type IN (
                        'MANUFACTURER','DISTRIBUTOR','RESELLER','SERVICE'
                    )),
    contact_name    VARCHAR(255),
    email           VARCHAR(255),
    phone           VARCHAR(50),
    website         VARCHAR(500),
    address         TEXT,
    country         VARCHAR(100),
    tax_id          VARCHAR(100),
    payment_terms   VARCHAR(100),
    rating          DECIMAL(3,2),           -- 1.00 to 5.00
    is_preferred    BOOLEAN DEFAULT FALSE,
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);
```

---

### Table: assets (Core Table)

```sql
CREATE TABLE assets (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL REFERENCES organizations(id),

    -- Identification
    asset_tag               VARCHAR(100) NOT NULL,      -- e.g., "LPT-000042"
    serial_number           VARCHAR(255),
    model_number            VARCHAR(255),
    manufacturer            VARCHAR(255),
    mac_address             MACADDR,                    -- PostgreSQL native MACADDR type
    mac_address_wifi        MACADDR,
    mac_address_2           MACADDR,                    -- secondary NIC

    -- Classification
    category_id             UUID NOT NULL REFERENCES asset_categories(id),

    -- Description
    name                    VARCHAR(500),               -- "Dell Latitude 5520 - i7"
    description             TEXT,
    specifications          JSONB DEFAULT '{}',         -- CPU, RAM, storage, etc.
    color                   VARCHAR(50),
    physical_condition      VARCHAR(50) CHECK (physical_condition IN (
                                'NEW','EXCELLENT','GOOD','FAIR','POOR','DAMAGED'
                            )),

    -- Status
    status                  VARCHAR(50) NOT NULL DEFAULT 'AVAILABLE' CHECK (status IN (
                                'AVAILABLE',       -- In stock, ready to assign
                                'ASSIGNED',        -- Currently assigned to employee
                                'IN_REPAIR',       -- At repair center
                                'RESERVED',        -- Reserved for upcoming assignment
                                'RETIRED',         -- End of life
                                'DISPOSED',        -- Disposed/recycled
                                'LOST',            -- Reported lost
                                'STOLEN',          -- Reported stolen
                                'IN_TRANSIT',      -- Being moved between locations
                                'AUDIT_PENDING'    -- Flagged for audit verification
                            )),

    -- Location
    building_id             UUID REFERENCES buildings(id),
    floor_id                UUID REFERENCES floors(id),
    room_id                 UUID REFERENCES rooms(id),
    rack_id                 UUID,                       -- FK to racks table
    rack_position           VARCHAR(20),                -- e.g., "U12"
    desk_number             VARCHAR(50),
    location_notes          TEXT,
    location_confidence     DECIMAL(5,4),               -- CV detection confidence
    last_seen_at            TIMESTAMPTZ,
    last_seen_camera_id     UUID,
    gps_lat                 DECIMAL(10,8),
    gps_lon                 DECIMAL(11,8),

    -- Procurement
    vendor_id               UUID REFERENCES vendors(id),
    purchase_order_id       UUID,
    purchase_date           DATE,
    purchase_price          DECIMAL(15,2),
    currency                VARCHAR(10) DEFAULT 'USD',
    invoice_number          VARCHAR(255),

    -- Lifecycle
    received_date           DATE,
    commissioned_date       DATE,
    decommission_date       DATE,
    disposal_date           DATE,
    disposal_method         VARCHAR(100),               -- RECYCLED, DONATED, DESTROYED

    -- Depreciation
    depreciation_method     VARCHAR(50) DEFAULT 'STRAIGHT_LINE',
    useful_life_years       INTEGER DEFAULT 3,
    salvage_value           DECIMAL(15,2) DEFAULT 0,
    current_book_value      DECIMAL(15,2),
    depreciation_start_date DATE,

    -- Assignment
    assigned_to_employee_id UUID REFERENCES employees(id),
    assigned_at             TIMESTAMPTZ,
    assignment_type         VARCHAR(50) CHECK (assignment_type IN (
                                'PERMANENT','TEMPORARY','PROJECT','SHARED'
                            )),

    -- Media
    photos                  VARCHAR(500)[],             -- S3 URLs
    documents               VARCHAR(500)[],             -- manuals, invoices

    -- Search vector
    search_vector           TSVECTOR,                   -- for full-text search

    -- RAG embedding
    description_embedding   VECTOR(1536),               -- OpenAI embedding

    -- Audit
    created_by              UUID REFERENCES employees(id),
    updated_by              UUID REFERENCES employees(id),
    created_at              TIMESTAMPTZ DEFAULT NOW(),
    updated_at              TIMESTAMPTZ DEFAULT NOW(),
    deleted_at              TIMESTAMPTZ,                -- soft delete

    UNIQUE(org_id, asset_tag),
    UNIQUE(org_id, serial_number) WHERE serial_number IS NOT NULL
);

-- Performance indexes
CREATE INDEX idx_assets_org ON assets(org_id);
CREATE INDEX idx_assets_category ON assets(category_id);
CREATE INDEX idx_assets_status ON assets(status);
CREATE INDEX idx_assets_tag ON assets(asset_tag);
CREATE INDEX idx_assets_serial ON assets(serial_number) WHERE serial_number IS NOT NULL;
CREATE INDEX idx_assets_employee ON assets(assigned_to_employee_id) WHERE assigned_to_employee_id IS NOT NULL;
CREATE INDEX idx_assets_room ON assets(room_id) WHERE room_id IS NOT NULL;
CREATE INDEX idx_assets_building ON assets(building_id);
CREATE INDEX idx_assets_manufacturer ON assets(manufacturer);
CREATE INDEX idx_assets_last_seen ON assets(last_seen_at);
CREATE INDEX idx_assets_search_vector ON assets USING gin(search_vector);
CREATE INDEX idx_assets_embedding ON assets USING ivfflat(description_embedding vector_cosine_ops)
    WITH (lists = 100);

-- Auto-update search vector
CREATE OR REPLACE FUNCTION update_asset_search_vector()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_vector := to_tsvector('english',
        coalesce(NEW.asset_tag, '') || ' ' ||
        coalesce(NEW.serial_number, '') || ' ' ||
        coalesce(NEW.model_number, '') || ' ' ||
        coalesce(NEW.manufacturer, '') || ' ' ||
        coalesce(NEW.name, '') || ' ' ||
        coalesce(NEW.description, '')
    );
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trigger_assets_search_vector
    BEFORE INSERT OR UPDATE ON assets
    FOR EACH ROW EXECUTE FUNCTION update_asset_search_vector();

-- Auto-update timestamp
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trigger_assets_updated_at
    BEFORE UPDATE ON assets
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();
```

---

### Table: asset_assignments

```sql
CREATE TABLE asset_assignments (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    asset_id            UUID NOT NULL REFERENCES assets(id),
    employee_id         UUID NOT NULL REFERENCES employees(id),
    assigned_by         UUID REFERENCES employees(id),
    assignment_type     VARCHAR(50) DEFAULT 'PERMANENT',
    purpose             TEXT,
    project_id          UUID,                           -- if assigned to project
    -- Period
    assigned_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expected_return_at  TIMESTAMPTZ,
    returned_at         TIMESTAMPTZ,
    returned_to         UUID REFERENCES employees(id),
    -- Location at time of assignment
    assigned_location_building_id   UUID REFERENCES buildings(id),
    assigned_location_room_id       UUID REFERENCES rooms(id),
    -- Condition
    condition_at_assignment VARCHAR(50),
    condition_at_return     VARCHAR(50),
    notes                   TEXT,
    return_notes            TEXT,
    -- Acknowledgment
    employee_acknowledged   BOOLEAN DEFAULT FALSE,
    acknowledged_at         TIMESTAMPTZ,
    signature_url           VARCHAR(500),               -- digital signature S3 URL
    created_at              TIMESTAMPTZ DEFAULT NOW(),
    updated_at              TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_assignments_asset ON asset_assignments(asset_id);
CREATE INDEX idx_assignments_employee ON asset_assignments(employee_id);
CREATE INDEX idx_assignments_active ON asset_assignments(asset_id, employee_id)
    WHERE returned_at IS NULL;
CREATE INDEX idx_assignments_assigned_at ON asset_assignments(assigned_at);
```

---

### Table: asset_history (TimeSeries — convert with TimescaleDB)

```sql
CREATE TABLE asset_history (
    id                  UUID DEFAULT uuid_generate_v4(),
    asset_id            UUID NOT NULL REFERENCES assets(id),
    event_type          VARCHAR(100) NOT NULL CHECK (event_type IN (
                            'DETECTED',             -- CV detected
                            'ASSIGNED',             -- Assigned to employee
                            'RETURNED',             -- Returned from employee
                            'MOVED',                -- Location change
                            'STATUS_CHANGED',       -- Status update
                            'REPAIRED',             -- Repaired
                            'AUDITED',              -- Manual/automated audit
                            'CREATED',              -- First registered
                            'UPDATED',              -- Metadata updated
                            'LOST',                 -- Reported lost
                            'FOUND',                -- Found after lost
                            'DISPOSED',             -- Disposed
                            'ALERT_TRIGGERED'       -- Security alert
                        )),
    -- Location before/after
    from_building_id    UUID,
    from_floor_id       UUID,
    from_room_id        UUID,
    to_building_id      UUID,
    to_floor_id         UUID,
    to_room_id          UUID,
    -- Employee before/after
    from_employee_id    UUID,
    to_employee_id      UUID,
    -- Source of event
    source              VARCHAR(50) CHECK (source IN (
                            'CV_DETECTION','MANUAL','API','MOBILE_APP',
                            'BARCODE_SCAN','QR_SCAN','RFID','BLE','IMPORT'
                        )),
    source_camera_id    UUID,
    source_employee_id  UUID REFERENCES employees(id),
    -- Data
    confidence          DECIMAL(5,4),               -- CV confidence if applicable
    metadata            JSONB DEFAULT '{}',
    notes               TEXT,
    -- Time (primary dimension for TimescaleDB)
    event_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (id, event_at)
);

-- Convert to hypertable for time-series optimization
SELECT create_hypertable('asset_history', 'event_at',
    chunk_time_interval => INTERVAL '1 month');

-- Indexes
CREATE INDEX idx_asset_history_asset_time
    ON asset_history (asset_id, event_at DESC);
CREATE INDEX idx_asset_history_event_type
    ON asset_history (event_type, event_at DESC);
CREATE INDEX idx_asset_history_room
    ON asset_history (to_room_id, event_at DESC);

-- Retention policy: keep 7 years
SELECT add_retention_policy('asset_history', INTERVAL '7 years');
```

---

### Table: cameras

```sql
CREATE TABLE cameras (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id              UUID NOT NULL REFERENCES organizations(id),
    name                VARCHAR(255) NOT NULL,
    camera_code         VARCHAR(100) UNIQUE,
    -- Location
    building_id         UUID REFERENCES buildings(id),
    floor_id            UUID REFERENCES floors(id),
    room_id             UUID REFERENCES rooms(id),
    position_x          DECIMAL(10,4),               -- x coordinate on floor plan
    position_y          DECIMAL(10,4),               -- y coordinate on floor plan
    orientation_degrees INTEGER DEFAULT 0,            -- camera pan direction
    field_of_view       INTEGER DEFAULT 90,           -- FOV in degrees
    -- Connection
    rtsp_url            TEXT NOT NULL,                -- encrypted
    rtsp_url_encrypted  BYTEA,
    ip_address          INET,
    manufacturer        VARCHAR(100),
    model               VARCHAR(100),
    firmware_version    VARCHAR(50),
    -- Status
    status              VARCHAR(50) DEFAULT 'ACTIVE' CHECK (status IN (
                            'ACTIVE','INACTIVE','MAINTENANCE','FAULT'
                        )),
    is_recording        BOOLEAN DEFAULT TRUE,
    resolution          VARCHAR(20) DEFAULT '1920x1080',
    fps                 INTEGER DEFAULT 25,
    -- AI configuration
    detection_enabled   BOOLEAN DEFAULT TRUE,
    detection_classes   INTEGER[],                   -- YOLO class IDs to detect
    detection_schedule  JSONB,                       -- time-based schedule
    -- Health
    last_heartbeat_at   TIMESTAMPTZ,
    last_frame_at       TIMESTAMPTZ,
    uptime_pct          DECIMAL(5,2),
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_cameras_org ON cameras(org_id);
CREATE INDEX idx_cameras_room ON cameras(room_id);
CREATE INDEX idx_cameras_status ON cameras(status);
```

---

### Table: maintenance

```sql
CREATE TABLE maintenance (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    asset_id            UUID NOT NULL REFERENCES assets(id),
    maintenance_type    VARCHAR(50) CHECK (maintenance_type IN (
                            'REPAIR','PREVENTIVE','INSPECTION',
                            'UPGRADE','REPLACEMENT','CLEANING'
                        )),
    priority            VARCHAR(20) DEFAULT 'MEDIUM' CHECK (priority IN (
                            'CRITICAL','HIGH','MEDIUM','LOW'
                        )),
    status              VARCHAR(50) DEFAULT 'OPEN' CHECK (status IN (
                            'OPEN','IN_PROGRESS','COMPLETED',
                            'CANCELLED','ON_HOLD'
                        )),
    title               VARCHAR(500) NOT NULL,
    description         TEXT,
    failure_description TEXT,
    -- Vendor
    vendor_id           UUID REFERENCES vendors(id),
    technician_name     VARCHAR(255),
    technician_contact  VARCHAR(255),
    -- Ticket
    itsm_ticket_id      VARCHAR(100),               -- ServiceNow/Jira ticket ID
    -- Timeline
    reported_at         TIMESTAMPTZ DEFAULT NOW(),
    reported_by         UUID REFERENCES employees(id),
    scheduled_at        TIMESTAMPTZ,
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    -- Cost
    estimated_cost      DECIMAL(15,2),
    actual_cost         DECIMAL(15,2),
    parts_cost          DECIMAL(15,2),
    labor_cost          DECIMAL(15,2),
    -- Result
    resolution          TEXT,
    parts_replaced      JSONB,
    -- AI prediction
    ai_predicted_failure    BOOLEAN DEFAULT FALSE,
    ai_prediction_score     DECIMAL(5,4),
    ai_prediction_date      TIMESTAMPTZ,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_maintenance_asset ON maintenance(asset_id);
CREATE INDEX idx_maintenance_status ON maintenance(status);
CREATE INDEX idx_maintenance_scheduled ON maintenance(scheduled_at);
```

---

### Table: warranties

```sql
CREATE TABLE warranties (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    asset_id            UUID NOT NULL REFERENCES assets(id),
    vendor_id           UUID REFERENCES vendors(id),
    warranty_type       VARCHAR(100),               -- "NBD On-Site","Mail-In","Parts Only"
    warranty_number     VARCHAR(255),
    -- Period
    start_date          DATE NOT NULL,
    end_date            DATE NOT NULL,
    -- Status (computed)
    is_expired          BOOLEAN GENERATED ALWAYS AS (end_date < CURRENT_DATE) STORED,
    days_remaining      INTEGER GENERATED ALWAYS AS (
                            GREATEST(0, (end_date - CURRENT_DATE)::INTEGER)
                        ) STORED,
    -- Coverage
    covers_parts        BOOLEAN DEFAULT TRUE,
    covers_labor        BOOLEAN DEFAULT TRUE,
    covers_accidental   BOOLEAN DEFAULT FALSE,
    max_claim_value     DECIMAL(15,2),
    -- Claims
    claims_count        INTEGER DEFAULT 0,
    last_claim_date     DATE,
    -- Notifications sent
    alert_90_days_sent  BOOLEAN DEFAULT FALSE,
    alert_30_days_sent  BOOLEAN DEFAULT FALSE,
    alert_7_days_sent   BOOLEAN DEFAULT FALSE,
    alert_expired_sent  BOOLEAN DEFAULT FALSE,
    -- Documents
    document_url        VARCHAR(500),
    notes               TEXT,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_warranties_asset ON warranties(asset_id);
CREATE INDEX idx_warranties_end_date ON warranties(end_date);
CREATE INDEX idx_warranties_expiring ON warranties(end_date)
    WHERE is_expired = FALSE;
```

---

### Table: purchase_orders

```sql
CREATE TABLE purchase_orders (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id              UUID NOT NULL REFERENCES organizations(id),
    po_number           VARCHAR(100) NOT NULL UNIQUE,
    vendor_id           UUID NOT NULL REFERENCES vendors(id),
    status              VARCHAR(50) DEFAULT 'DRAFT' CHECK (status IN (
                            'DRAFT','SUBMITTED','APPROVED','ORDERED',
                            'PARTIALLY_RECEIVED','RECEIVED','CANCELLED','CLOSED'
                        )),
    -- Dates
    order_date          DATE,
    expected_delivery   DATE,
    actual_delivery     DATE,
    -- Financials
    subtotal            DECIMAL(15,2),
    tax_amount          DECIMAL(15,2),
    shipping_cost       DECIMAL(15,2),
    total_amount        DECIMAL(15,2),
    currency            VARCHAR(10) DEFAULT 'USD',
    -- Approval
    requested_by        UUID REFERENCES employees(id),
    approved_by         UUID REFERENCES employees(id),
    approved_at         TIMESTAMPTZ,
    -- Delivery
    delivery_address    TEXT,
    delivery_room_id    UUID REFERENCES rooms(id),
    -- Documents
    po_document_url     VARCHAR(500),
    notes               TEXT,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE purchase_order_items (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    po_id               UUID NOT NULL REFERENCES purchase_orders(id),
    category_id         UUID REFERENCES asset_categories(id),
    description         VARCHAR(1000),
    model_number        VARCHAR(255),
    manufacturer        VARCHAR(255),
    quantity_ordered    INTEGER NOT NULL,
    quantity_received   INTEGER DEFAULT 0,
    unit_price          DECIMAL(15,2),
    total_price         DECIMAL(15,2) GENERATED ALWAYS AS (
                            quantity_ordered * unit_price
                        ) STORED,
    -- Links to created assets
    asset_ids           UUID[],
    created_at          TIMESTAMPTZ DEFAULT NOW()
);
```

---

### Table: audit_logs (Compliance — Immutable)

```sql
CREATE TABLE audit_logs (
    id                  UUID DEFAULT uuid_generate_v4(),
    org_id              UUID NOT NULL,
    -- What happened
    action              VARCHAR(100) NOT NULL,       -- CREATE, UPDATE, DELETE, LOGIN, etc.
    entity_type         VARCHAR(100) NOT NULL,       -- assets, employees, etc.
    entity_id           UUID,
    -- Before/after state
    before_state        JSONB,
    after_state         JSONB,
    changed_fields      TEXT[],
    -- Who did it
    actor_type          VARCHAR(50),                 -- USER, SYSTEM, API_KEY
    actor_id            UUID,
    actor_email         VARCHAR(255),
    actor_ip            INET,
    actor_user_agent    TEXT,
    -- Context
    service_name        VARCHAR(100),
    request_id          UUID,
    session_id          VARCHAR(500),
    -- Compliance tags
    compliance_tags     TEXT[],                     -- GDPR, SOC2, ISO27001
    -- Time (immutable — no updates allowed)
    occurred_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (id, occurred_at)
);

-- TimescaleDB hypertable
SELECT create_hypertable('audit_logs', 'occurred_at',
    chunk_time_interval => INTERVAL '1 month');

-- Revoke UPDATE and DELETE on audit_logs (append-only)
REVOKE UPDATE, DELETE ON audit_logs FROM PUBLIC;
REVOKE UPDATE, DELETE ON audit_logs FROM application_user;

CREATE INDEX idx_audit_logs_entity ON audit_logs (entity_type, entity_id, occurred_at DESC);
CREATE INDEX idx_audit_logs_actor ON audit_logs (actor_id, occurred_at DESC);
CREATE INDEX idx_audit_logs_action ON audit_logs (action, occurred_at DESC);
```

---

### Table: inference_results

```sql
CREATE TABLE inference_results (
    id                  UUID DEFAULT uuid_generate_v4(),
    -- Source
    camera_id           UUID NOT NULL REFERENCES cameras(id),
    frame_timestamp     TIMESTAMPTZ NOT NULL,
    frame_number        BIGINT,
    -- Detection
    asset_class         VARCHAR(100),
    asset_class_id      INTEGER,
    confidence          DECIMAL(5,4),
    -- Bounding box (normalized 0-1)
    bbox_x              DECIMAL(7,6),
    bbox_y              DECIMAL(7,6),
    bbox_w              DECIMAL(7,6),
    bbox_h              DECIMAL(7,6),
    -- Tracking
    track_id            INTEGER,
    -- Matched asset
    matched_asset_id    UUID REFERENCES assets(id),
    match_method        VARCHAR(50),                -- BARCODE, QR, OCR, VISUAL
    match_confidence    DECIMAL(5,4),
    -- OCR results
    ocr_text            TEXT[],
    extracted_serial    VARCHAR(255),
    extracted_tag       VARCHAR(100),
    extracted_mac       VARCHAR(50),
    -- Frame storage
    frame_s3_key        VARCHAR(500),
    annotated_frame_s3_key VARCHAR(500),
    -- Model info
    model_name          VARCHAR(100),
    model_version       VARCHAR(50),
    inference_time_ms   DECIMAL(10,3),
    -- Time dimension
    detected_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (id, detected_at)
);

-- TimescaleDB hypertable
SELECT create_hypertable('inference_results', 'detected_at',
    chunk_time_interval => INTERVAL '1 day');

CREATE INDEX idx_inference_camera_time ON inference_results (camera_id, detected_at DESC);
CREATE INDEX idx_inference_asset ON inference_results (matched_asset_id, detected_at DESC);
CREATE INDEX idx_inference_track ON inference_results (camera_id, track_id, detected_at DESC);

-- Retention: keep 90 days of raw inference, 1 year of matched
SELECT add_retention_policy('inference_results', INTERVAL '90 days');
```

---

### Table: projects

```sql
CREATE TABLE projects (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id          UUID NOT NULL REFERENCES organizations(id),
    name            VARCHAR(500) NOT NULL,
    code            VARCHAR(100),
    description     TEXT,
    department_id   UUID REFERENCES departments(id),
    manager_id      UUID REFERENCES employees(id),
    status          VARCHAR(50) DEFAULT 'ACTIVE',
    start_date      DATE,
    end_date        DATE,
    budget          DECIMAL(15,2),
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);
```

---

### Table: invoices

```sql
CREATE TABLE invoices (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id          UUID NOT NULL REFERENCES organizations(id),
    vendor_id       UUID REFERENCES vendors(id),
    po_id           UUID REFERENCES purchase_orders(id),
    invoice_number  VARCHAR(255) NOT NULL,
    invoice_date    DATE NOT NULL,
    due_date        DATE,
    status          VARCHAR(50) DEFAULT 'UNPAID' CHECK (status IN (
                        'DRAFT','SUBMITTED','APPROVED','PAID','OVERDUE','CANCELLED'
                    )),
    amount          DECIMAL(15,2),
    tax             DECIMAL(15,2),
    total           DECIMAL(15,2),
    currency        VARCHAR(10) DEFAULT 'USD',
    payment_date    DATE,
    payment_method  VARCHAR(100),
    document_url    VARCHAR(500),
    notes           TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);
```

---

## 2. MongoDB Collections (Unstructured / Semi-Structured Data)

### Collection: ocr_extractions

```javascript
// Schema (Mongoose-style)
{
  _id: ObjectId,
  org_id: String,             // UUID reference
  asset_id: String,           // UUID reference (if matched)
  camera_id: String,
  frame_s3_key: String,
  region_s3_key: String,      // cropped ROI image

  // OCR Results
  engine: String,             // "paddleocr" | "trocr" | "easyocr"
  raw_text: [String],
  structured: {
    asset_tag: String,
    serial_number: String,
    model_number: String,
    manufacturer: String,
    mac_address: String,
    barcode: String,
    qr_data: String,
    custom_fields: Object
  },
  regex_patterns_matched: [String],
  confidence_scores: Object,

  // Status
  processing_status: String,  // "pending" | "processed" | "failed"
  match_status: String,       // "matched" | "unmatched" | "multiple_candidates"
  match_candidates: [String], // asset UUIDs

  // Performance
  inference_time_ms: Number,
  postprocess_time_ms: Number,

  created_at: Date,
  updated_at: Date
}
```

### Collection: camera_frames (Ring buffer — capped)

```javascript
{
  _id: ObjectId,
  camera_id: String,
  frame_number: Long,
  timestamp: Date,
  s3_key: String,
  resolution: String,         // "1920x1080"
  file_size_bytes: Number,
  detections_count: Number,   // number of assets detected
  processing_status: String,
  ttl: Date                   // auto-expire after 7 days
}
// TTL Index
db.camera_frames.createIndex({ "ttl": 1 }, { expireAfterSeconds: 0 });
```

### Collection: asset_embeddings (RAG knowledge base)

```javascript
{
  _id: ObjectId,
  asset_id: String,           // PostgreSQL UUID
  embedding_model: String,    // "text-embedding-3-large"
  embedding_version: String,
  vector: [Float],            // 1536-dim vector
  source_text: String,        // text that was embedded
  last_updated: Date
}
// Atlas Search Vector Index
```

---

## 3. Redis Data Structures

```
# Active asset locations (Real-time)
KEY: asset:location:{asset_id}
TYPE: Hash
TTL: 24 hours
FIELDS:
  building_id, floor_id, room_id, camera_id,
  confidence, detected_at, track_id

# Room asset inventory (Live counts)
KEY: room:assets:{room_id}
TYPE: Set of asset_ids
TTL: No expiry (updated on each detection)

# Camera stream state
KEY: camera:stream:{camera_id}
TYPE: Hash
FIELDS: status, fps, last_frame_at, detection_count_today

# Rate limiting
KEY: ratelimit:{client_id}:{endpoint}
TYPE: String (counter)
TTL: 60 seconds

# Session cache
KEY: session:{session_id}
TYPE: Hash
TTL: 8 hours
FIELDS: user_id, org_id, roles, permissions

# Asset search cache
KEY: search:{query_hash}
TYPE: String (JSON)
TTL: 5 minutes

# LLM conversation history
KEY: llm:session:{session_id}
TYPE: List (LRANGE for last N messages)
TTL: 2 hours
```

---

## 4. ElasticSearch Indexes

### Index: assets (Full-text search)

```json
{
  "mappings": {
    "properties": {
      "asset_tag":      { "type": "keyword" },
      "serial_number":  { "type": "keyword" },
      "model_number":   { "type": "text", "analyzer": "standard" },
      "manufacturer":   { "type": "text", "fields": { "keyword": { "type": "keyword" } } },
      "name":           { "type": "text", "analyzer": "standard" },
      "description":    { "type": "text" },
      "status":         { "type": "keyword" },
      "category_code":  { "type": "keyword" },
      "assigned_to":    { "type": "keyword" },
      "building_name":  { "type": "keyword" },
      "floor_number":   { "type": "integer" },
      "room_name":      { "type": "keyword" },
      "last_seen_at":   { "type": "date" },
      "purchase_date":  { "type": "date" },
      "warranty_end":   { "type": "date" },
      "search_all":     { "type": "text", "analyzer": "standard" }
    }
  },
  "settings": {
    "number_of_shards": 5,
    "number_of_replicas": 1,
    "refresh_interval": "5s"
  }
}
```

---

## 5. Database Design Patterns Used

| Pattern | Applied To | Benefit |
|---|---|---|
| Soft Delete | assets, employees | GDPR compliance, history preservation |
| Audit Trail | audit_logs (append-only) | SOC2, ISO27001 compliance |
| TimeSeries (TimescaleDB) | asset_history, inference_results | Efficient time-range queries |
| Row-Level Security | assets, employees | Multi-tenant isolation |
| JSONB for metadata | specifications, settings | Flexible schema evolution |
| Generated Columns | is_expired, days_remaining | Always-consistent computed values |
| GIN indexes | tsvector, arrays, JSONB | Fast full-text & array lookups |
| IVFFlat index | embeddings | Approximate nearest neighbor search |
| Trigram index | employee names | Fuzzy text search |
| Partitioning | audit_logs, inference_results | Query performance at scale |

---

## 6. Row-Level Security (RLS)

```sql
-- Enable RLS on assets table
ALTER TABLE assets ENABLE ROW LEVEL SECURITY;

-- Policy: employees can only see their org's assets
CREATE POLICY assets_org_isolation ON assets
    USING (org_id = current_setting('app.current_org_id')::UUID);

-- Policy: non-admin users can only see non-deleted assets
CREATE POLICY assets_no_deleted ON assets
    USING (deleted_at IS NULL OR
           current_setting('app.user_role') = 'super_admin');

-- Policy: employees can only see assets in their department
CREATE POLICY assets_dept_scope ON assets
    USING (
        current_setting('app.user_role') IN ('super_admin','it_admin','auditor')
        OR
        building_id IN (
            SELECT b.id FROM buildings b
            WHERE b.org_id = current_setting('app.current_org_id')::UUID
        )
    );
```
