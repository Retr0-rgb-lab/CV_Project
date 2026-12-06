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
        <h2 className="text-base font-semibold text-slate-900">Changes</h2>
        <span className="text-sm text-slate-600">
          {changeCount} change{changeCount === 1 ? "" : "s"} / {events.length} object
          {events.length === 1 ? "" : "s"}
        </span>
      </header>

      {events.length === 0 ? (
        <p className="px-4 py-8 text-center text-sm text-slate-500">
          No object was detected in either photo.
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
                  <span className="text-xs text-slate-500">{rows.length}</span>
                </div>
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-xs text-slate-500">
                      <th className="px-4 py-1.5 font-normal">Object</th>
                      <th className="px-2 py-1.5 font-normal">d</th>
                      <th className="px-2 py-1.5 font-normal">Against τ={tau}</th>
                      <th className="px-2 py-1.5 font-normal">Confidence before / after</th>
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
                            {e.class}
                          </td>
                          <td className="px-2 py-2 tabular-nums text-slate-700">
                            {formatD(e.d)}
                          </td>
                          <td className="px-2 py-2 text-xs text-slate-500">
                            {e.d === null
                              ? "One side only"
                              : e.d > tau
                                ? `Above τ (${(e.d / tau).toFixed(1)}×)`
                                : `At or below τ (${(e.d / tau).toFixed(2)}×)`}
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
