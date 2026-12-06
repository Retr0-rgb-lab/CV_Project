export interface ClassInfo {
  id: string;
  name: string;
  name_cn: string;
}

export interface AppConfig {
  model_path: string;
  model_size_bytes: number;
  app_conf: number;
  tau: number;
  imgsz: number;
  conf: number;
  iou: number;
  classes: ClassInfo[];
  statuses: string[];
  params_match_eval: boolean;
}

export interface Detection {
  cls: string;
  conf: number;
  bbox: number[]; // x1, y1, x2, y2 in pixels
}

export interface ChangeEvent {
  class: string;
  class_cn: string;
  status: string;
  d: number | null;
  px: number | null;
  conf_before: number | null;
  conf_after: number | null;
  bbox_before: number[] | null;
  bbox_after: number[] | null;
}

export interface AnalyzeResponse {
  events: ChangeEvent[];
  detections: { before: Detection[]; after: Detection[] };
  image_size: { before: number[]; after: number[] };
  timing: { inference_sec: number };
  config: { app_conf: number; tau: number; imgsz: number };
}

// Status vocabulary as written by the backend (data values, kept in Chinese).
export const STATUS_ORDER = ["新增", "移除", "移动", "不变"] as const;

export const STATUS_STYLE: Record<
  string,
  { badge: string; dot: string; label: string }
> = {
  新增: {
    badge: "bg-emerald-100 text-emerald-800 border-emerald-300",
    dot: "#10b981",
    label: "Added",
  },
  移除: {
    badge: "bg-rose-100 text-rose-800 border-rose-300",
    dot: "#f43f5e",
    label: "Removed",
  },
  移动: {
    badge: "bg-amber-100 text-amber-900 border-amber-300",
    dot: "#f59e0b",
    label: "Moved",
  },
  不变: {
    badge: "bg-slate-100 text-slate-600 border-slate-300",
    dot: "#94a3b8",
    label: "Unchanged",
  },
};

export function isChange(status: string): boolean {
  return status !== "不变";
}

export function formatD(d: number | null): string {
  if (d === null || d === undefined) return "—";
  return d.toFixed(4);
}
