"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import BoxedImage from "@/components/BoxedImage";
import ChangeList from "@/components/ChangeList";
import { AnalyzeResponse, AppConfig, isChange } from "@/lib/types";

export default function Home() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);

  const [beforeFile, setBeforeFile] = useState<File | null>(null);
  const [afterFile, setAfterFile] = useState<File | null>(null);
  const [beforeUrl, setBeforeUrl] = useState<string | null>(null);
  const [afterUrl, setAfterUrl] = useState<string | null>(null);

  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [highlightClass, setHighlightClass] = useState<string | null>(null);
  const [showAllBoxes, setShowAllBoxes] = useState(false);

  useEffect(() => {
    fetch("/api/config")
      .then((r) => {
        if (!r.ok) throw new Error(`backend returned ${r.status}`);
        return r.json();
      })
      .then((c: AppConfig) => setConfig(c))
      .catch((e: Error) => setConfigError(e.message));
  }, []);

  useEffect(() => {
    return () => {
      if (beforeUrl) URL.revokeObjectURL(beforeUrl);
      if (afterUrl) URL.revokeObjectURL(afterUrl);
    };
  }, [beforeUrl, afterUrl]);

  const pickFile = useCallback(
    (which: "before" | "after", file: File | null) => {
      if (which === "before") {
        if (beforeUrl) URL.revokeObjectURL(beforeUrl);
        setBeforeFile(file);
        setBeforeUrl(file ? URL.createObjectURL(file) : null);
      } else {
        if (afterUrl) URL.revokeObjectURL(afterUrl);
        setAfterFile(file);
        setAfterUrl(file ? URL.createObjectURL(file) : null);
      }
      setResult(null);
      setHighlightClass(null);
      setError(null);
    },
    [beforeUrl, afterUrl]
  );

  const analyze = useCallback(async () => {
    if (!beforeFile || !afterFile) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setHighlightClass(null);
    try {
      const fd = new FormData();
      fd.append("before", beforeFile);
      fd.append("after", afterFile);
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      if (!res.ok) {
        const detail = await res.text();
        throw new Error(`HTTP ${res.status}: ${detail.slice(0, 300)}`);
      }
      setResult((await res.json()) as AnalyzeResponse);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [beforeFile, afterFile]);

  const classNames = useMemo(() => {
    const m: Record<string, string> = {};
    for (const c of config?.classes ?? []) m[c.id] = c.name_cn;
    return m;
  }, [config]);

  const changeCount = result?.events.filter((e) => isChange(e.status)).length ?? 0;

  return (
    <main className="mx-auto max-w-7xl px-4 py-8">
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900">DeskCheck</h1>
        <p className="mt-1 text-sm text-slate-600">
          对比同一机位的前后两张桌面照片，报告物体变化（新增 / 移除 / 移动 / 不变）。
        </p>
      </header>

      {configError && (
        <div className="mb-6 rounded-lg border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800">
          <p className="font-medium">后端未连接</p>
          <p className="mt-1">
            无法访问 <code className="font-mono">/api/config</code>：{configError}。
            请确认后端已启动（见 README）。
          </p>
        </div>
      )}

      {config && (
        <section className="mb-6 rounded-lg border border-slate-200 bg-white p-4">
          <h2 className="mb-2 text-sm font-semibold text-slate-700">
            模型与推理参数（与评测一致）
          </h2>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-3 lg:grid-cols-6">
            <div>
              <dt className="text-xs text-slate-500">权重</dt>
              <dd className="truncate font-mono text-xs text-slate-800" title={config.model_path}>
                {config.model_path.split("/").slice(-2).join("/")}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">应用阈值 app_conf</dt>
              <dd className="tabular-nums text-slate-800">{config.app_conf}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">位移阈值 τ</dt>
              <dd className="tabular-nums text-slate-800">{config.tau}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">输入分辨率</dt>
              <dd className="tabular-nums text-slate-800">{config.imgsz}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">NMS IoU</dt>
              <dd className="tabular-nums text-slate-800">{config.iou}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">参数校验</dt>
              <dd className={config.params_match_eval ? "text-emerald-700" : "text-rose-700"}>
                {config.params_match_eval ? "与评测一致" : "不一致"}
              </dd>
            </div>
          </dl>
        </section>
      )}

      <section className="mb-6 grid gap-4 sm:grid-cols-2">
        {(["before", "after"] as const).map((which) => {
          const file = which === "before" ? beforeFile : afterFile;
          const url = which === "before" ? beforeUrl : afterUrl;
          return (
            <div
              key={which}
              className="rounded-lg border border-dashed border-slate-300 bg-white p-4"
            >
              <label className="block text-sm font-medium text-slate-700">
                {which === "before" ? "before（变化前）" : "after（变化后）"}
              </label>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => pickFile(which, e.target.files?.[0] ?? null)}
                className="mt-2 block w-full text-sm text-slate-600 file:mr-3 file:rounded file:border-0 file:bg-slate-100 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-slate-700 hover:file:bg-slate-200"
              />
              {url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={url}
                  alt={which}
                  className="mt-3 max-h-48 w-full rounded border border-slate-200 object-contain"
                />
              ) : (
                <p className="mt-3 text-xs text-slate-400">未选择图片</p>
              )}
              {file && (
                <p className="mt-1 truncate text-xs text-slate-500" title={file.name}>
                  {file.name}（{(file.size / 1024 / 1024).toFixed(2)} MB）
                </p>
              )}
            </div>
          );
        })}
      </section>

      <div className="mb-6 flex flex-wrap items-center gap-3">
        <button
          onClick={analyze}
          disabled={!beforeFile || !afterFile || loading}
          className="rounded-lg bg-slate-900 px-5 py-2 text-sm font-medium text-white transition-colors hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {loading ? "分析中…" : "开始分析"}
        </button>
        {result && (
          <>
            <label className="flex items-center gap-2 text-sm text-slate-600">
              <input
                type="checkbox"
                checked={showAllBoxes}
                onChange={(e) => setShowAllBoxes(e.target.checked)}
                className="rounded border-slate-300"
              />
              显示全部候选框（含 conf &lt; 0.25）
            </label>
            {highlightClass && (
              <button
                onClick={() => setHighlightClass(null)}
                className="text-sm text-sky-700 underline"
              >
                取消高亮
              </button>
            )}
            <span className="text-sm text-slate-500">
              推理耗时 {result.timing.inference_sec.toFixed(2)} s
            </span>
          </>
        )}
      </div>

      {error && (
        <div className="mb-6 rounded-lg border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {result && beforeUrl && afterUrl && (
        <>
          <div
            className={`mb-6 rounded-lg border p-4 text-sm ${
              changeCount > 0
                ? "border-amber-300 bg-amber-50 text-amber-900"
                : "border-emerald-300 bg-emerald-50 text-emerald-900"
            }`}
          >
            {changeCount > 0
              ? `检测到 ${changeCount} 项变化。点击下方列表的行可高亮对应物体。`
              : "两张图之间没有检测到物体变化（所有物体均为「不变」）。"}
          </div>

          <section className="mb-6 grid gap-4 lg:grid-cols-2">
            <BoxedImage
              src={beforeUrl}
              detections={result.detections.before}
              imageSize={result.image_size.before}
              title="before（变化前）"
              classNames={classNames}
              highlightClass={highlightClass}
              showAll={showAllBoxes}
            />
            <BoxedImage
              src={afterUrl}
              detections={result.detections.after}
              imageSize={result.image_size.after}
              title="after（变化后）"
              classNames={classNames}
              highlightClass={highlightClass}
              showAll={showAllBoxes}
            />
          </section>

          <ChangeList
            events={result.events}
            highlightClass={highlightClass}
            onHighlight={setHighlightClass}
            tau={result.config.tau}
          />
        </>
      )}
    </main>
  );
}
