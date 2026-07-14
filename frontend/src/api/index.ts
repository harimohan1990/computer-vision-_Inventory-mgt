/**
 * AI-ITAMS API Client
 * Centralised axios instance with interceptors, auth, and error handling.
 */

import axios, { AxiosInstance, AxiosError } from 'axios'
import type {
  Asset, PaginatedResponse, Employee, Camera, Warranty,
  Maintenance, AssetSummary, AuditJob, DiscrepancyItem,
  AssetLocation, TrailPoint, Alert, DashboardMetrics,
  ChatMessage, FrameDetectionResult, AssetHistoryEvent,
} from '@/types'

// ─────────────────────────────────────────────────────────────────────────────
// Axios Instance
// ─────────────────────────────────────────────────────────────────────────────

const api: AxiosInstance = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '/api',
  timeout: 30_000,
  headers: {
    'Content-Type': 'application/json',
    'X-App-Version': '1.0.0',
  },
})

// Request interceptor — attach JWT
api.interceptors.request.use((config) => {
  if (typeof window !== 'undefined') {
    const token = localStorage.getItem('itams_access_token')
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    const orgId = localStorage.getItem('itams_org_id')
    if (orgId) {
      config.headers['X-Org-ID'] = orgId
    }
  }
  return config
})

// Response interceptor — handle 401
api.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    if (error.response?.status === 401) {
      // Token expired — redirect to login
      if (typeof window !== 'undefined') {
        localStorage.removeItem('itams_access_token')
        window.location.href = '/login'
      }
    }
    return Promise.reject(error)
  }
)

// ─────────────────────────────────────────────────────────────────────────────
// Asset API
// ─────────────────────────────────────────────────────────────────────────────

export const assetApi = {
  list: (params?: Record<string, unknown>) =>
    api.get<PaginatedResponse<Asset>>('/v1/assets', { params }),

  get: (id: string) =>
    api.get<Asset>(`/v1/assets/${id}`),

  create: (data: Partial<Asset>) =>
    api.post<Asset>('/v1/assets', data),

  update: (id: string, data: Partial<Asset>) =>
    api.put<Asset>(`/v1/assets/${id}`, data),

  delete: (id: string) =>
    api.delete(`/v1/assets/${id}`),

  assign: (id: string, data: { employee_id: string; assignment_type?: string; notes?: string }) =>
    api.post<Asset>(`/v1/assets/${id}/assign`, data),

  return: (id: string, data?: { condition_at_return?: string; return_notes?: string }) =>
    api.post<Asset>(`/v1/assets/${id}/return`, data),

  history: (id: string, params?: { limit?: number; offset?: number }) =>
    api.get<{ history: AssetHistoryEvent[]; total: number }>(`/v1/assets/${id}/history`, { params }),

  lookup: (field: string, value: string) =>
    api.get(`/v1/assets/lookup`, { params: { field, value } }),

  summary: (buildingId?: string) =>
    api.get<AssetSummary>('/v1/assets/stats/summary', { params: { building_id: buildingId } }),

  bulkImport: (assets: Partial<Asset>[]) =>
    api.post('/v1/assets/bulk-import', { assets }),

  search: (query: string, filters?: Record<string, unknown>) =>
    api.get<PaginatedResponse<Asset>>('/v1/assets', { params: { search: query, ...filters } }),
}

// ─────────────────────────────────────────────────────────────────────────────
// Vision API
// ─────────────────────────────────────────────────────────────────────────────

export const visionApi = {
  detect: (file: File, cameraId: string, mode = 'fast') => {
    const form = new FormData()
    form.append('file', file)
    return api.post<FrameDetectionResult>(`/v1/vision/detect`, form, {
      params: { camera_id: cameraId, mode },
      headers: { 'Content-Type': 'multipart/form-data' },
    })
  },

  startStream: (config: { camera_id: string; rtsp_url: string; target_fps?: number }) =>
    api.post('/v1/vision/stream/start', config),

  stopStream: (cameraId: string) =>
    api.post(`/v1/vision/stream/stop/${cameraId}`),

  listActiveCameras: () =>
    api.get<{ active_cameras: string[]; count: number }>('/v1/vision/cameras'),
}

// ─────────────────────────────────────────────────────────────────────────────
// OCR API
// ─────────────────────────────────────────────────────────────────────────────

export const ocrApi = {
  extract: (imageBase64: string) =>
    api.post('/v1/ocr/extract', { image_base64: imageBase64 }),

  barcode: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return api.post('/v1/ocr/barcode', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
  },
}

// ─────────────────────────────────────────────────────────────────────────────
// Camera API
// ─────────────────────────────────────────────────────────────────────────────

export const cameraApi = {
  list: (params?: Record<string, unknown>) =>
    api.get<PaginatedResponse<Camera>>('/v1/cameras', { params }),

  get: (id: string) =>
    api.get<Camera>(`/v1/cameras/${id}`),

  create: (data: Partial<Camera>) =>
    api.post<Camera>('/v1/cameras', data),

  update: (id: string, data: Partial<Camera>) =>
    api.put<Camera>(`/v1/cameras/${id}`, data),
}

// ─────────────────────────────────────────────────────────────────────────────
// Tracking API
// ─────────────────────────────────────────────────────────────────────────────

export const trackingApi = {
  getAssetLocation: (assetId: string) =>
    api.get<AssetLocation>(`/v1/tracking/assets/${assetId}`),

  getAssetTrail: (assetId: string, hours = 24) =>
    api.get<{ trail: TrailPoint[] }>(`/v1/tracking/assets/${assetId}/trail`, {
      params: { hours },
    }),

  getRoomAssets: (roomId: string) =>
    api.get<{ assets: Asset[] }>(`/v1/tracking/room/${roomId}`),

  recordMovement: (data: { asset_id: string; room_id?: string; notes?: string }) =>
    api.post('/v1/tracking/movement', data),
}

// ─────────────────────────────────────────────────────────────────────────────
// Inventory API
// ─────────────────────────────────────────────────────────────────────────────

export const inventoryApi = {
  triggerAudit: (data: { audit_type: string; scope_id?: string }) =>
    api.post<AuditJob>('/v1/inventory/audit', data),

  getAudit: (id: string) =>
    api.get<AuditJob>(`/v1/inventory/audit/${id}`),

  listAudits: (params?: Record<string, unknown>) =>
    api.get<PaginatedResponse<AuditJob>>('/v1/inventory/audits', { params }),

  getDiscrepancies: (params?: Record<string, unknown>) =>
    api.get<{ items: DiscrepancyItem[]; total: number }>('/v1/inventory/discrepancies', { params }),

  getMissingAssets: (params?: Record<string, unknown>) =>
    api.get<{ items: Asset[]; total: number }>('/v1/inventory/missing', { params }),
}

// ─────────────────────────────────────────────────────────────────────────────
// Employee API
// ─────────────────────────────────────────────────────────────────────────────

export const employeeApi = {
  list: (params?: Record<string, unknown>) =>
    api.get<PaginatedResponse<Employee>>('/v1/employees', { params }),

  get: (id: string) =>
    api.get<Employee>(`/v1/employees/${id}`),

  getAssets: (id: string) =>
    api.get<Asset[]>(`/v1/employees/${id}/assets`),
}

// ─────────────────────────────────────────────────────────────────────────────
// Analytics API
// ─────────────────────────────────────────────────────────────────────────────

export const analyticsApi = {
  getDashboardMetrics: () =>
    api.get<DashboardMetrics>('/v1/analytics/metrics/dashboard'),

  getUtilization: (params?: { start_date?: string; end_date?: string; group_by?: string }) =>
    api.get('/v1/analytics/utilization', { params }),

  getWarrantyReport: (params?: { status?: string; category?: string }) =>
    api.get<{ items: Warranty[] }>('/v1/analytics/warranty', { params }),

  getDepreciation: (params?: Record<string, unknown>) =>
    api.get('/v1/analytics/depreciation', { params }),

  getHealthPredictions: () =>
    api.get('/v1/analytics/health'),
}

// ─────────────────────────────────────────────────────────────────────────────
// Alerts API
// ─────────────────────────────────────────────────────────────────────────────

export const alertApi = {
  list: (params?: { acknowledged?: boolean; severity?: string }) =>
    api.get<PaginatedResponse<Alert>>('/v1/alerts', { params }),

  acknowledge: (id: string) =>
    api.post(`/v1/alerts/${id}/acknowledge`),

  acknowledgeAll: () =>
    api.post('/v1/alerts/acknowledge-all'),
}

// ─────────────────────────────────────────────────────────────────────────────
// LLM API
// ─────────────────────────────────────────────────────────────────────────────

export const llmApi = {
  chat: (data: {
    session_id?: string
    message: string
    provider?: 'openai' | 'anthropic' | 'google' | 'ollama'
    model?: string
    stream?: boolean
  }) => api.post('/v1/llm/chat', data),

  search: (query: string, topK = 10) =>
    api.post('/v1/llm/search', { query, top_k: topK }),

  getSuggestions: (prefix?: string) =>
    api.get<{ suggestions: string[] }>('/v1/llm/suggestions', {
      params: { prefix },
    }),
}

// ─────────────────────────────────────────────────────────────────────────────
// WebSocket
// ─────────────────────────────────────────────────────────────────────────────

export function createCameraWebSocket(cameraId: string): WebSocket {
  const wsUrl = (import.meta.env.VITE_WS_URL || 'ws://localhost').replace(
    'http', 'ws'
  )
  return new WebSocket(`${wsUrl}/ws/vision/live/${cameraId}`)
}

export function createAlertWebSocket(): WebSocket {
  const wsUrl = (import.meta.env.VITE_WS_URL || 'ws://localhost').replace(
    'http', 'ws'
  )
  return new WebSocket(`${wsUrl}/ws/alerts`)
}

export default api
