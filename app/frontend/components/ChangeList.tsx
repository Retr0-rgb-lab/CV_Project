"use client";

import { ChangeEvent, STATUS_ORDER, STATUS_STYLE, formatD, isChange } from "@/lib/types";

interface Props {
  events: ChangeEvent[];
  highlightClass: string | null;
  onHighlight: (cls: string | null) => void;
  tau: number;
}

/**
 * The change list: one row per object event, grouped so the changes come first.
 * Clicking a row highlights that object's boxes on both photos.
 */
export default function ChangeList({ events, highlightClass, onHighlight, tau }: Props) {
  const byStatus = new Map<string, ChangeEvent[]>();
  for (const s of STATUS_ORDER) byStatus.set(s, []);
  for (const e of events) {
    if (!byStatus.has(e.status)) byStatus.set(e.status, []);
    byStatus.get(e.status)!.push(e);
  }
  const changeCount = events.filter((e) => isChange(e.status)).length;

  return (
    <section className="rounded-lg border border-slate-200 bg-white">
      <header className="flex items-baseline justify-between border-b border-slate-200 px-4 py-3">
        <h2 className="text-base font-semibold text-slate-900">变化列表</h2>
        <span className="text-sm text-slate-600">
          {changeCount} 项变化 / {events.length} 个物体
        </span>
      </header>

      {events.length === 0 ? (
        <p className="px-4 py-8 text-center text-sm text-slate-500">
          没有检测到任何物体（两张图都没有置信度 ≥ {tau === 0 ? "" : "0.25"} 的框）。
        </p>
      ) : (
        <div className="divide-y divide-slate-100">
          {STATUS_ORDER.map((status) => {
            const rows = byStatus.get(status) ?? [];
            if (rows.length === 0) return null;
            const style = STATUS_STYLE[status] ?? STATUS_STYLE["不变"];
            return (
              <div key={status}>
                <div className="flex items-center gap-2 bg-slate-50 px-4 py-2">
                  <span
                    className={`rounded border px-2 py-0.5 text-xs font-medium ${style.badge}`}
                  >
                    {style.label}
                  </span>
                  <span className="text-xs text-slate-500">{rows.length} 个</span>
                </div>
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-xs text-slate-500">
                      <th className="px-4 py-1.5 font-normal">物体</th>
                      <th className="px-2 py-1.5 font-normal">d</th>
                      <th className="px-2 py-1.5 font-normal">与 τ=0.03</th>
                      <th className="px-2 py-1.5 font-normal">置信度 前/后</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((e) => {
                      const active = highlightClass === e.class;
                      return (
                        <tr
                          key={e.class}
                          onClick={() => onHighlight(active ? null : e.class)}
                          className={`cursor-pointer border-t border-slate-100 transition-colors ${
                            active ? "bg-sky-50" : "hover:bg-slate-50"
                          }`}
                        >
                          <td className="px-4 py-2 font-medium text-slate-800">
                            {e.class_cn}
                            <span className="ml-1.5 text-xs font-normal text-slate-400">
                              {e.class}
                            </span>
                          </td>
                          <td className="px-2 py-2 tabular-nums text-slate-700">
                            {formatD(e.d)}
                          </td>
                          <td className="px-2 py-2 text-xs text-slate-500">
                            {e.d === null
                              ? "单侧出现"
                              : e.d > tau
                                ? `> τ（${(e.d / tau).toFixed(1)}×）`
                                : `≤ τ（${(e.d / tau).toFixed(2)}×）`}
                          </td>
                          <td className="px-2 py-2 tabular-nums text-xs text-slate-500">
                            {e.conf_before === null ? "—" : e.conf_before.toFixed(2)}
                            {" / "}
                            {e.conf_after === null ? "—" : e.conf_after.toFixed(2)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
