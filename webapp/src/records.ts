// records.ts — the record room: every listening run leaves one ledger line on
// this device (schema physicymatics.ledger.v0, see ledger/ledger.jsonl).
// PUT-IN : settings. EMERGED : results as measured by the run. CLAIM-TIER :
// measured. FLOORS : this device only, newest 200 runs; no sound is stored.
import type { Media } from './listen/protocol'

export interface RunSettings {
  media: Media; source: 'tone' | 'file' | 'mic'; source_name?: string
  hz?: number; level_n?: number; level_ms2?: number
  seed: number; count?: number; drive_m?: [number, number]; f_top_hz?: number; depth_m?: number; film?: boolean
  /** diameter of the round dish [m] (absent: open water) and slope of the water at its wall */
  dish_d_m?: number; wall_slope?: number
  /** physics time already on the clock when this record began */
  continued_from_s?: number
}
export interface RunRecord {
  schema: 'physicymatics.ledger.v0'
  run_id: string; ts: string; actor: 'human-app'
  tier: 'TIER1' | 'TIER2'; claim_tier: 'measured'
  summary: string; app_version: string
  settings: RunSettings
  /** settings changed while running: [physics time s, name, value] */
  changes: [number, string, number | string][]
  result: Record<string, number | null>
}
export const APP_VERSION = 'web-1.0'
const KEY = 'physicymatics.records.v1'
const MAX = 200

export function loadRecords(): RunRecord[] {
  try {
    const v: unknown = JSON.parse(localStorage.getItem(KEY) ?? '[]')
    return Array.isArray(v) ? v.filter((r) => r && r.schema === 'physicymatics.ledger.v0' && r.settings) : []
  } catch { return [] }
}
function save(r: RunRecord[]): boolean {
  try { localStorage.setItem(KEY, JSON.stringify(r)); return true } catch { return false }
}
export function addRecord(r: RunRecord): boolean { return save([r, ...loadRecords()].slice(0, MAX)) }
export function deleteRecord(id: string): void { save(loadRecords().filter((r) => r.run_id !== id)) }
export function toJsonl(r: RunRecord[]): string { return r.map((v) => JSON.stringify(v)).join('\n') + '\n' }

export function download(name: string, text: string, type = 'application/x-ndjson'): void {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const a = document.createElement('a'); a.href = url; a.download = name; a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
