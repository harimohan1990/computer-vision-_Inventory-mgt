import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import {
  LayoutDashboard,
  Laptop,
  Camera,
  Boxes,
  Bot,
  Search,
  RefreshCw,
  Send,
} from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { assetApi, cameraApi, inventoryApi, llmApi, visionApi } from '@/api'
import type { FrameDetectionResult } from '@/types'
import type { Asset } from '@/types'

const demoAssets: Asset[] = [
  {
    id: 'a1',
    org_id: 'org-1',
    asset_tag: 'LPT-10024',
    serial_number: 'DL10024X9',
    model_number: 'Latitude 7440',
    manufacturer: 'Dell',
    mac_address: 'AA:BB:CC:11:22:33',
    name: 'Dell Latitude 7440',
    description: 'Engineering laptop',
    specifications: { cpu: 'i7', ram: '32GB', storage: '1TB SSD' },
    color: 'Black',
    physical_condition: 'EXCELLENT',
    status: 'ASSIGNED',
    category_id: 'cat-laptop',
    category: null,
    building_id: 'b1',
    floor_id: 'f3',
    room_id: 'r307',
    rack_id: null,
    rack_position: null,
    desk_number: 'D-047',
    building: null,
    floor: null,
    room: null,
    assigned_to_employee_id: 'e1',
    assigned_to: null,
    assigned_at: new Date().toISOString(),
    assignment_type: 'PERMANENT',
    vendor_id: null,
    purchase_date: '2025-06-10',
    purchase_price: 1800,
    currency: 'USD',
    useful_life_years: 3,
    current_book_value: 1400,
    last_seen_at: new Date().toISOString(),
    last_seen_camera_id: 'cam-03',
    location_confidence: 0.94,
    photos: [],
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
  {
    id: 'a2',
    org_id: 'org-1',
    asset_tag: 'MON-22011',
    serial_number: 'MN22011P2',
    model_number: 'P2723DE',
    manufacturer: 'Dell',
    mac_address: null,
    name: 'Dell 27 Monitor',
    description: 'Monitor in meeting room',
    specifications: { size: '27"', resolution: 'QHD' },
    color: 'Black',
    physical_condition: 'GOOD',
    status: 'AVAILABLE',
    category_id: 'cat-monitor',
    category: null,
    building_id: 'b1',
    floor_id: 'f2',
    room_id: 'r201',
    rack_id: null,
    rack_position: null,
    desk_number: null,
    building: null,
    floor: null,
    room: null,
    assigned_to_employee_id: null,
    assigned_to: null,
    assigned_at: null,
    assignment_type: null,
    vendor_id: null,
    purchase_date: '2024-08-12',
    purchase_price: 420,
    currency: 'USD',
    useful_life_years: 5,
    current_book_value: 350,
    last_seen_at: new Date().toISOString(),
    last_seen_camera_id: 'cam-07',
    location_confidence: 0.89,
    photos: [],
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
]

function Shell({ children }: { children: React.ReactNode }) {
  const location = useLocation()
  const items = [
    { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { to: '/assets', label: 'Assets', icon: Laptop },
    { to: '/cameras', label: 'Cameras', icon: Camera },
    { to: '/inventory', label: 'Inventory', icon: Boxes },
    { to: '/ai-chat', label: 'AI Chat', icon: Bot },
  ]

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <header className="h-16 border-b bg-white dark:bg-slate-900 px-6 flex items-center justify-between">
        <h1 className="text-lg font-semibold">AI-ITAMS</h1>
        <span className="text-sm text-slate-500">Enterprise IT Asset Management</span>
      </header>
      <div className="flex">
        <aside className="w-64 min-h-[calc(100vh-64px)] border-r bg-white dark:bg-slate-900 p-4">
          <nav className="space-y-1">
            {items.map((item) => {
              const Icon = item.icon
              const active = location.pathname.startsWith(item.to)
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  className={`sidebar-item ${active ? 'active' : ''}`}
                >
                  <Icon size={16} />
                  <span>{item.label}</span>
                </Link>
              )
            })}
          </nav>
        </aside>
        <main className="flex-1 p-6">{children}</main>
      </div>
    </div>
  )
}

function DashboardPage() {
  const { data, isLoading } = useQuery({
    queryKey: ['assets-summary'],
    queryFn: async () => {
      try {
        const res = await assetApi.summary()
        return res.data
      } catch {
        return {
          by_status: {
            AVAILABLE: 480,
            ASSIGNED: 1120,
            IN_REPAIR: 34,
            RESERVED: 16,
            RETIRED: 41,
            DISPOSED: 12,
            LOST: 8,
            STOLEN: 0,
            IN_TRANSIT: 4,
            AUDIT_PENDING: 11,
          },
          by_category: { Laptop: 890, Monitor: 510, Server: 120, Router: 64 },
          warranty_expiring_30_days: 29,
          generated_at: new Date().toISOString(),
        }
      }
    },
  })

  const totalAssets = useMemo(() => {
    if (!data?.by_status) return 0
    return Object.values(data.by_status).reduce((acc, cur) => acc + Number(cur), 0)
  }, [data])

  const cards = [
    { label: 'Total Assets', value: isLoading ? '...' : totalAssets.toLocaleString() },
    { label: 'Assigned', value: isLoading ? '...' : String(data?.by_status?.ASSIGNED ?? 0) },
    { label: 'Missing/Lost', value: isLoading ? '...' : String((data?.by_status?.LOST ?? 0) + (data?.by_status?.STOLEN ?? 0)) },
    { label: 'Warranty Expiring', value: isLoading ? '...' : String(data?.warranty_expiring_30_days ?? 0) },
  ]

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-semibold">Dashboard</h2>
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {cards.map((card) => (
          <div key={card.label} className="metric-card">
            <p className="metric-label">{card.label}</p>
            <p className="metric-value">{card.value}</p>
          </div>
        ))}
      </div>
    </div>
  )
}

function AssetsPage() {
  const [search, setSearch] = useState('')
  const { data, isLoading, refetch } = useQuery({
    queryKey: ['assets', search],
    queryFn: async () => {
      try {
        const res = await assetApi.list({ page_size: 50, search: search || undefined })
        return res.data.items
      } catch {
        const q = search.trim().toLowerCase()
        if (!q) return demoAssets
        return demoAssets.filter(
          (a) =>
            a.asset_tag.toLowerCase().includes(q) ||
            (a.name ?? '').toLowerCase().includes(q) ||
            (a.manufacturer ?? '').toLowerCase().includes(q)
        )
      }
    },
  })

  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-semibold">Assets</h2>
      <div className="flex gap-2 items-center">
        <div className="relative w-full max-w-md">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" size={16} />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by tag/name/manufacturer"
            className="w-full border rounded-lg pl-9 pr-3 py-2 bg-white dark:bg-slate-900"
          />
        </div>
        <button
          onClick={() => refetch()}
          className="border rounded-lg px-3 py-2 inline-flex items-center gap-2"
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>
      <div className="card-base overflow-auto">
        <table className="data-table">
          <thead>
            <tr>
              <th>Asset Tag</th>
              <th>Name</th>
              <th>Manufacturer</th>
              <th>Status</th>
              <th>Last Seen</th>
            </tr>
          </thead>
          <tbody>
            {isLoading && (
              <tr>
                <td colSpan={5} className="py-6 text-center text-slate-500">Loading assets...</td>
              </tr>
            )}
            {!isLoading && (data ?? []).map((asset) => (
              <tr key={asset.id}>
                <td className="font-medium">{asset.asset_tag}</td>
                <td>{asset.name ?? '—'}</td>
                <td>{asset.manufacturer ?? '—'}</td>
                <td>
                  <span className={`status-badge status-${asset.status.toLowerCase()}`}>
                    {asset.status}
                  </span>
                </td>
                <td>{asset.last_seen_at ? new Date(asset.last_seen_at).toLocaleString() : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function CamerasPage() {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const [cameraOn, setCameraOn] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [detecting, setDetecting] = useState(false)
  const [detectionResult, setDetectionResult] = useState<FrameDetectionResult | null>(null)
  const streamRef = useRef<MediaStream | null>(null)

  const { data, isLoading, refetch } = useQuery({
    queryKey: ['cameras'],
    queryFn: async () => {
      const res = await cameraApi.list({ page_size: 20 })
      return res.data.items
    },
  })

  const { data: stackInfo } = useQuery({
    queryKey: ['vision-stack'],
    queryFn: async () => {
      const res = await fetch('/api/v1/vision/stack')
      if (!res.ok) throw new Error('Failed')
      return res.json() as Promise<Record<string, string>>
    },
  })

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setCameraOn(false)
  }

  const startCamera = async () => {
    setCameraError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      setCameraOn(true)
    } catch {
      setCameraError('Unable to access camera. Please allow camera permission in your browser.')
      setCameraOn(false)
    }
  }

  const runDetection = async () => {
    if (!cameraOn || !videoRef.current || detecting) return
    setDetecting(true)
    try {
      const video = videoRef.current
      const canvas = document.createElement('canvas')
      canvas.width = video.videoWidth || 1280
      canvas.height = video.videoHeight || 720
      const ctx = canvas.getContext('2d')
      if (!ctx) throw new Error('No canvas context')
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.85))
      if (!blob) throw new Error('Failed to capture frame')
      const file = new File([blob], 'frame.jpg', { type: 'image/jpeg' })
      const res = await visionApi.detect(file, 'local-device', 'fast')
      setDetectionResult(res.data)
    } catch {
      setCameraError('Detection failed. Ensure backend is running and camera is enabled.')
    } finally {
      setDetecting(false)
    }
  }

  useEffect(() => {
    return () => stopCamera()
  }, [])

  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-semibold">Live Cameras</h2>
      <div className="flex gap-2 flex-wrap">
        <button
          onClick={() => refetch()}
          className="border rounded-lg px-3 py-2 inline-flex items-center gap-2"
        >
          <RefreshCw size={14} /> Refresh
        </button>
        {!cameraOn ? (
          <button
            onClick={startCamera}
            className="bg-blue-600 text-white rounded-lg px-3 py-2"
          >
            Turn On Camera
          </button>
        ) : (
          <>
            <button
              onClick={runDetection}
              disabled={detecting}
              className="bg-emerald-600 text-white rounded-lg px-3 py-2 disabled:opacity-60"
            >
              {detecting ? 'Detecting...' : 'Run AI Detection'}
            </button>
            <button
              onClick={stopCamera}
              className="bg-slate-700 text-white rounded-lg px-3 py-2"
            >
              Turn Off Camera
            </button>
          </>
        )}
      </div>

      {stackInfo && (
        <div className="card-base">
          <p className="font-medium mb-2">AI Computer Vision Stack</p>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            {stackInfo.detector_fast}, {stackInfo.detector_accurate}, {stackInfo.segmenter}, {stackInfo.ocr}, {stackInfo.tracker}
          </p>
        </div>
      )}

      {cameraError && <div className="alert-banner alert-info">{cameraError}</div>}

      <div className="card-base">
        <p className="font-medium mb-3">Local Device Camera</p>
        <div className="h-56 rounded-lg bg-slate-200 dark:bg-slate-800 flex items-center justify-center overflow-hidden">
          {cameraOn ? (
            <video ref={videoRef} autoPlay muted playsInline className="w-full h-full object-cover" />
          ) : (
            <span className="text-slate-500">Click "Turn On Camera" to start live preview</span>
          )}
        </div>
      </div>

      {detectionResult && (
        <div className="card-base">
          <div className="flex items-center justify-between mb-2">
            <p className="font-medium">Detection Results</p>
            <span className="text-xs text-slate-500">
              {detectionResult.total_assets} assets • {detectionResult.inference_time_ms} ms
            </span>
          </div>
          <div className="space-y-2">
            {detectionResult.detections.map((d) => (
              <div key={d.detection_id} className="border rounded-lg px-3 py-2 text-sm flex justify-between">
                <span>{d.class_name}</span>
                <span className="text-slate-500">conf {Math.round(d.confidence * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {isLoading && <div className="card-base">Loading cameras...</div>}
        {!isLoading && (data ?? []).map((feed) => (
          <div key={feed.id} className="card-base">
            <div className="flex items-center justify-between mb-3">
              <p className="font-medium">{feed.name} ({feed.camera_code})</p>
              <span className="inline-flex items-center gap-2 text-xs text-green-600">
                <span className="live-dot" /> {feed.status === 'ACTIVE' ? 'LIVE' : feed.status}
              </span>
            </div>
            <div className="h-56 rounded-lg bg-slate-200 dark:bg-slate-800 flex items-center justify-center text-slate-500">
              Camera stream preview ({feed.fps} FPS)
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

function InventoryPage() {
  const [running, setRunning] = useState(false)
  const [message, setMessage] = useState('')
  const { data: discrepancies } = useQuery({
    queryKey: ['inventory-discrepancies'],
    queryFn: async () => {
      const res = await inventoryApi.getDiscrepancies()
      return res.data
    },
  })

  const { data: missing } = useQuery({
    queryKey: ['inventory-missing'],
    queryFn: async () => {
      const res = await inventoryApi.getMissingAssets()
      return res.data
    },
  })

  const { data: audits, refetch } = useQuery({
    queryKey: ['inventory-audits'],
    queryFn: async () => {
      const res = await inventoryApi.listAudits({ page_size: 10 })
      return res.data
    },
  })

  const runAudit = async () => {
    setRunning(true)
    setMessage('Starting inventory audit...')
    try {
      const res = await inventoryApi.triggerAudit({ audit_type: 'quick', scope_id: 'org-1' })
      setMessage(`Audit completed (${res.data.id}): expected ${res.data.total_expected}, detected ${res.data.total_detected}, missing ${res.data.total_missing}.`)
      refetch()
    } catch {
      setMessage('Audit service unavailable right now. Please try again.')
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-semibold">Inventory Audit</h2>
      <button
        onClick={runAudit}
        disabled={running}
        className="bg-blue-600 text-white rounded-lg px-4 py-2 disabled:opacity-60"
      >
        {running ? 'Running...' : 'Run Quick Audit'}
      </button>
      {message && <div className="alert-banner alert-info">{message}</div>}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="metric-card">
          <p className="metric-label">Audits Run</p>
          <p className="metric-value">{audits?.total ?? 0}</p>
        </div>
        <div className="metric-card">
          <p className="metric-label">Discrepancies</p>
          <p className="metric-value">{discrepancies?.total ?? 0}</p>
        </div>
        <div className="metric-card">
          <p className="metric-label">Missing Assets</p>
          <p className="metric-value">{missing?.total ?? 0}</p>
        </div>
      </div>
    </div>
  )
}

function AIChatPage() {
  const [sessionId] = useState(() => crypto.randomUUID())
  const [input, setInput] = useState('Where is Dell Laptop LPT-10024?')
  const [loading, setLoading] = useState(false)
  const [messages, setMessages] = useState<Array<{ role: 'user' | 'assistant'; content: string }>>([
    {
      role: 'assistant',
      content:
        'Hi, I am AMOS. Ask me about assets, locations, assignments, warranty, and inventory audits.',
    },
  ])

  const send = async () => {
    const text = input.trim()
    if (!text || loading) return
    setInput('')
    setMessages((prev) => [...prev, { role: 'user', content: text }])
    setLoading(true)

    try {
      const res = await llmApi.chat({
        session_id: sessionId,
        message: text,
        provider: 'openai',
        context: { org_id: 'org-1', org_name: 'Demo Corp', total_assets: 1642 },
      } as any)
      const reply = res.data?.message || 'No response from assistant.'
      setMessages((prev) => [...prev, { role: 'assistant', content: reply }])
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content:
            'Live LLM backend is unavailable right now, but your chat UI is working. Once backend is up, answers will be fetched automatically.',
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-semibold">AI Assistant</h2>
      <div className="card-base">
        <div className="space-y-3 max-h-[420px] overflow-auto pr-2">
          {messages.map((m, i) => (
            <div key={i} className={m.role === 'user' ? 'chat-bubble-user' : 'chat-bubble-ai'}>
              {m.content}
            </div>
          ))}
          {loading && <div className="chat-bubble-ai">Thinking...</div>}
        </div>
        <div className="mt-4 flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && send()}
            className="w-full border rounded-lg px-3 py-2 bg-white dark:bg-slate-900"
            placeholder="Ask: Show missing monitors"
          />
          <button
            onClick={send}
            disabled={loading}
            className="bg-blue-600 text-white rounded-lg px-3 py-2 disabled:opacity-60 inline-flex items-center gap-2"
          >
            <Send size={14} /> Send
          </button>
        </div>
      </div>
    </div>
  )
}

export default function App() {
  return (
    <Shell>
      <Routes>
        <Route path="/" element={<Navigate to="/dashboard" replace />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route path="/assets" element={<AssetsPage />} />
        <Route path="/cameras" element={<CamerasPage />} />
        <Route path="/inventory" element={<InventoryPage />} />
        <Route path="/ai-chat" element={<AIChatPage />} />
      </Routes>
    </Shell>
  )
}
