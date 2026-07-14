import { create } from 'zustand'

type DashboardState = {
  selectedBuilding: string | null
  selectedFloor: string | null
  search: string
  setSelectedBuilding: (value: string | null) => void
  setSelectedFloor: (value: string | null) => void
  setSearch: (value: string) => void
}

export const useDashboardStore = create<DashboardState>((set) => ({
  selectedBuilding: null,
  selectedFloor: null,
  search: '',
  setSelectedBuilding: (value) => set({ selectedBuilding: value }),
  setSelectedFloor: (value) => set({ selectedFloor: value }),
  setSearch: (value) => set({ search: value }),
}))
