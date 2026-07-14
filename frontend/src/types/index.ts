// ─────────────────────────────────────────────────────────────────────────────
// AI-ITAMS TypeScript Types
// ─────────────────────────────────────────────────────────────────────────────

// ── Asset Types ────────────────────────────────────────────────────────────

export type AssetStatus =
  | 'AVAILABLE'
  | 'ASSIGNED'
  | 'IN_REPAIR'
  | 'RESERVED'
  | 'RETIRED'
  | 'DISPOSED'
  | 'LOST'
  | 'STOLEN'
  | 'IN_TRANSIT'
  | 'AUDIT_PENDING'

export type AssetCategory =
  | 'LAPTOP'
  | 'MONITOR'
  | 'DOCK'
  | 'KEYBOARD'
  | 'MOUSE'
  | 'PRINTER'
  | 'ROUTER'
  | 'SWITCH'
  | 'SERVER'
  | 'DESKTOP'
  | 'MOBILE'
  | 'TABLET'
  | 'CCTV'
  | 'UPS'
  | 'PROJECTOR'
  | 'MEETROOM'

export type PhysicalCondition = 'NEW' | 'EXCELLENT' | 'GOOD' | 'FAIR' | 'POOR' | 'DAMAGED'

export interface Asset {
  id: string
  org_id: string
  asset_tag: string
  serial_number: string | null
  model_number: string | null
  manufacturer: string | null
  mac_address: string | null
  name: string | null
  description: string | null
  specifications: Record<string, unknown>
  color: string | null
  physical_condition: PhysicalCondition | null
  status: AssetStatus
  category_id: string
  category: AssetCategoryRecord | null
  // Location
  building_id: string | null
  floor_id: string | null
  room_id: string | null
  rack_id: string | null
  rack_position: string | null
  desk_number: string | null
  building: Building | null
  floor: Floor | null
  room: Room | null
  // Assignment
  assigned_to_employee_id: string | null
  assigned_to: Employee | null
  assigned_at: string | null
  assignment_type: 'PERMANENT' | 'TEMPORARY' | 'PROJECT' | 'SHARED' | null
  // Procurement
  vendor_id: string | null
  purchase_date: string | null
  purchase_price: number | null
  currency: string
  // Lifecycle
  useful_life_years: number
  current_book_value: number | null
  // Detection
  last_seen_at: string | null
  last_seen_camera_id: string | null
  location_confidence: number | null
  // Media
  photos: string[]
  // Timestamps
  created_at: string
  updated_at: string
}

export interface AssetCategoryRecord {
  id: string
  name: string
  code: AssetCategory
  tag_prefix: string
  yolo_class_id: number | null
  default_depreciation_years: number
  icon_url: string | null
}

export interface AssetHistoryEvent {
  id: string
  asset_id: string
  event_type: string
  from_building_id: string | null
  from_room_id: string | null
  to_building_id: string | null
  to_room_id: string | null
  from_employee_id: string | null
  to_employee_id: string | null
  source: string
  confidence: number | null
  metadata: Record<string, unknown>
  notes: string | null
  event_at: string
}

// ── Employee Types ────────────────────────────────────────────────────────

export interface Employee {
  id: string
  emp_id: string
  first_name: string
  last_name: string
  full_name: string
  email: string
  phone: string | null
  department_id: string | null
  department: Department | null
  designation: string | null
  employment_type: 'FULL_TIME' | 'PART_TIME' | 'CONTRACT' | 'INTERN' | 'VENDOR'
  is_active: boolean
  hire_date: string | null
  avatar_url: string | null
  assigned_assets_count: number
}

export interface Department {
  id: string
  name: string
  code: string
  parent_id: string | null
  head_employee_id: string | null
}

// ── Location Types ────────────────────────────────────────────────────────

export interface Building {
  id: string
  name: string
  code: string
  address: string | null
  city: string | null
  country: string | null
  total_floors: number
  latitude: number | null
  longitude: number | null
}

export interface Floor {
  id: string
  building_id: string
  floor_number: number
  name: string | null
  floor_plan_url: string | null
  floor_plan_data: FloorPlanData | null
}

export interface FloorPlanData {
  rooms: FloorRoom[]
  desks: FloorDesk[]
  width: number
  height: number
}

export interface FloorRoom {
  id: string
  name: string
  x: number
  y: number
  width: number
  height: number
  type: string
}

export interface FloorDesk {
  id: string
  desk_number: string
  x: number
  y: number
  employee_id: string | null
}

export interface Room {
  id: string
  floor_id: string
  name: string
  room_number: string | null
  room_type: string
  capacity: number | null
  camera_ids: string[]
}

// ── Camera Types ──────────────────────────────────────────────────────────

export interface Camera {
  id: string
  name: string
  camera_code: string
  building_id: string | null
  floor_id: string | null
  room_id: string | null
  room: Room | null
  position_x: number | null
  position_y: number | null
  orientation_degrees: number
  field_of_view: number
  rtsp_url: string
  ip_address: string | null
  manufacturer: string | null
  model: string | null
  status: 'ACTIVE' | 'INACTIVE' | 'MAINTENANCE' | 'FAULT'
  is_recording: boolean
  resolution: string
  fps: number
  detection_enabled: boolean
  last_heartbeat_at: string | null
  last_frame_at: string | null
  uptime_pct: number | null
}

export interface DetectionResult {
  detection_id: string
  class_id: number
  class_name: string
  confidence: number
  bbox: { x: number; y: number; w: number; h: number }
  track_id: number | null
  extracted_text: string[]
  extracted_serial: string | null
  extracted_tag: string | null
  barcode_data: string | null
  qr_data: string | null
  matched_asset_id: string | null
  match_method: string | null
}

export interface FrameDetectionResult {
  frame_id: string
  camera_id: string
  timestamp: string
  detections: DetectionResult[]
  total_assets: number
  inference_time_ms: number
  model_name: string
}

// ── Warranty Types ────────────────────────────────────────────────────────

export interface Warranty {
  id: string
  asset_id: string
  asset: Asset | null
  vendor_id: string | null
  warranty_type: string | null
  warranty_number: string | null
  start_date: string
  end_date: string
  is_expired: boolean
  days_remaining: number
  covers_parts: boolean
  covers_labor: boolean
  covers_accidental: boolean
}

// ── Maintenance Types ─────────────────────────────────────────────────────

export interface Maintenance {
  id: string
  asset_id: string
  asset: Asset | null
  maintenance_type: string
  priority: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
  status: 'OPEN' | 'IN_PROGRESS' | 'COMPLETED' | 'CANCELLED' | 'ON_HOLD'
  title: string
  description: string | null
  vendor_id: string | null
  itsm_ticket_id: string | null
  reported_at: string
  reported_by: string | null
  scheduled_at: string | null
  completed_at: string | null
  actual_cost: number | null
  ai_predicted_failure: boolean
  ai_prediction_score: number | null
}

// ── Analytics Types ───────────────────────────────────────────────────────

export interface AssetSummary {
  by_status: Record<AssetStatus, number>
  by_category: Record<string, number>
  warranty_expiring_30_days: number
  total_assets: number
  total_assigned: number
  total_available: number
  total_lost: number
  generated_at: string
}

export interface UtilizationMetric {
  date: string
  laptops_assigned: number
  monitors_assigned: number
  desk_occupancy_pct: number
  meeting_room_utilization_pct: number
}

export interface DepreciationData {
  asset_tag: string
  category: string
  purchase_price: number
  current_value: number
  depreciation_pct: number
}

// ── LLM / Chat Types ──────────────────────────────────────────────────────

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  sources?: Array<{ asset_tag: string; id: string }>
  tool_calls_made?: string[]
  timestamp: string
  isLoading?: boolean
}

export interface ChatSession {
  session_id: string
  messages: ChatMessage[]
  created_at: string
}

// ── Alert Types ───────────────────────────────────────────────────────────

export type AlertSeverity = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'INFO'

export interface Alert {
  id: string
  alert_type: string
  severity: AlertSeverity
  title: string
  message: string
  asset_id: string | null
  asset_tag: string | null
  camera_id: string | null
  is_acknowledged: boolean
  acknowledged_by: string | null
  acknowledged_at: string | null
  created_at: string
}

// ── API Response Types ────────────────────────────────────────────────────

export interface PaginatedResponse<T> {
  items: T[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

export interface ApiError {
  status: number
  message: string
  detail?: string
}

// ── Dashboard Metrics ─────────────────────────────────────────────────────

export interface DashboardMetrics {
  total_assets: number
  assets_assigned: number
  assets_available: number
  assets_in_repair: number
  assets_lost: number
  cameras_active: number
  alerts_unread: number
  warranty_expiring_soon: number
  missing_assets: number
  unauthorized_movements_today: number
}

// ── Inventory Types ───────────────────────────────────────────────────────

export interface AuditJob {
  id: string
  status: 'PENDING' | 'IN_PROGRESS' | 'COMPLETED' | 'FAILED'
  audit_type: 'FULL' | 'ROOM' | 'FLOOR' | 'BUILDING' | 'CATEGORY'
  scope_id: string | null
  total_expected: number
  total_detected: number
  total_matched: number
  total_missing: number
  total_unregistered: number
  progress_pct: number
  started_at: string | null
  completed_at: string | null
  created_at: string
}

export interface DiscrepancyItem {
  asset_tag: string
  asset_id: string
  category: string
  expected_room: string
  actual_room: string | null
  last_seen_at: string | null
  status: 'MISSING' | 'WRONG_LOCATION' | 'UNREGISTERED'
}

// ── Tracking Types ────────────────────────────────────────────────────────

export interface AssetLocation {
  asset_id: string
  asset_tag: string
  building_id: string | null
  floor_id: string | null
  room_id: string | null
  camera_id: string | null
  confidence: number | null
  detected_at: string | null
  building_name: string | null
  floor_number: number | null
  room_name: string | null
}

export interface TrailPoint {
  timestamp: string
  building_name: string
  floor_number: number
  room_name: string
  camera_id: string
  confidence: number
}

// ── User / Auth Types ─────────────────────────────────────────────────────

export interface User {
  id: string
  name: string
  email: string
  role: 'super_admin' | 'it_admin' | 'asset_manager' | 'auditor' | 'employee' | 'viewer'
  org_id: string
  org_name: string
  avatar_url: string | null
  permissions: string[]
}
