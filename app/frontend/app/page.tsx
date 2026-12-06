"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import BoxedImage from "@/components/BoxedImage";
import ChangeList from "@/components/ChangeList";
import { AnalyzeResponse, AppConfig, isChange } from "@/lib/types";

// Talk to the backend directly. The Next.js dev rewrite times out at 30s, and a
// pair of phone photos (about 10 MB each) does not get through that proxy in time.
// The model itself finishes in well under a second.
const API_BASE = "http://127.0.0.1:8000";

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
    fetch(`${API_BASE}/api/config`)
      .then((r) => {
        if (!r.ok) throw new Error(`backend returned ${r.status}`);
        return r.json();
      })
      .then((c: AppConfig) => setConfig(c))
      .catch((e: Error) => setConfigError(e.message));
  }, []);

  // Revoke blob URLs only when that photo is replaced, or when the page unmounts.
  // A cleanup that depends on both URLs revokes the before URL as soon as the after
  // file is chosen. The upload preview can keep showing a decoded image, but the
  // result view mounts a new <img> and the revoked before URL fails to load.
  const beforeUrlRef = useRef<string | null>(null);
  const afterUrlRef = useRef<string | null>(null);
  beforeUrlRef.current = beforeUrl;
  afterUrlRef.current = afterUrl;
  useEffect(() => {
    return () => {
      if (beforeUrlRef.current) URL.revokeObjectURL(beforeUrlRef.current);
      if (afterUrlRef.current) URL.revokeObjectURL(afterUrlRef.current);
    };
  }, []);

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
      const res = await fetch(`${API_BASE}/api/analyze`, { method: "POST", body: fd });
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
    for (const c of config?.classes ?? []) m[c.id] = c.name;
    return m;
  }, [config]);

  const changeCount = result?.events.filter((e) => isChange(e.status)).length ?? 0;

  return (
    <main className="mx-auto max-w-7xl px-4 py-8">
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900">DeskCheck</h1>
        <p className="mt-1 text-sm text-slate-600">
          Compare a before photo and an after photo of the same desk. Each object is
          reported as added, removed, moved, or unchanged.
        </p>
      </header>

      {configError && (
        <div className="mb-6 rounded-lg border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800">
          <p className="font-medium">Backend not connected</p>
          <p className="mt-1">
            Could not load <code className="font-mono">/api/config</code>: {configError}.
            Start the backend, then reload this page.
          </p>
        </div>
      )}

      {config && (
        <section className="mb-6 rounded-lg border border-slate-200 bg-white p-4">
          <h2 className="mb-2 text-sm font-semibold text-slate-700">
            Model and inference settings (same as evaluation)
          </h2>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-3 lg:grid-cols-6">
            <div>
              <dt className="text-xs text-slate-500">Weights</dt>
              <dd className="truncate font-mono text-xs text-slate-800" title={config.model_path}>
                {config.model_path.split("/").slice(-2).join("/")}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">App confidence</dt>
              <dd className="tabular-nums text-slate-800">{config.app_conf}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Move threshold τ</dt>
              <dd className="tabular-nums text-slate-800">{config.tau}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Input size</dt>
              <dd className="tabular-nums text-slate-800">{config.imgsz}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">NMS IoU</dt>
              <dd className="tabular-nums text-slate-800">{config.iou}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Parameter check</dt>
              <dd className={config.params_match_eval ? "text-emerald-700" : "text-rose-700"}>
                {config.params_match_eval ? "Matches evaluation" : "Does not match"}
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
              <p className="text-sm font-medium text-slate-700">
                {which === "before" ? "Before" : "After"}
              </p>
              <label className="mt-2 inline-flex cursor-pointer rounded bg-slate-100 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-200">
                Choose file
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => pickFile(which, e.target.files?.[0] ?? null)}
                  className="sr-only"
                />
              </label>
              {url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={url}
                  alt={which}
                  className="mt-3 max-h-48 w-full rounded border border-slate-200 object-contain"
                />
              ) : (
                <p className="mt-3 text-xs text-slate-400">No image selected</p>
              )}
              {file && (
                <p className="mt-1 truncate text-xs text-slate-500" title={file.name}>
                  {file.name} ({(file.size / 1024 / 1024).toFixed(2)} MB)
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
          {loading ? "Analyzing…" : "Analyze"}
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
              Show every candidate box (including confidence below 0.25)
            </label>
            {highlightClass && (
              <button
                onClick={() => setHighlightClass(null)}
                className="text-sm text-sky-700 underline"
              >
                Clear highlight
              </button>
            )}
            <span className="text-sm text-slate-500">
              Inference {result.timing.inference_sec.toFixed(2)} s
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
              ? `${changeCount} change${changeCount === 1 ? "" : "s"} detected. Click a row to highlight that object.`
              : "No object change was detected. Every matched object is unchanged."}
          </div>

          <section className="mb-6 grid gap-4 lg:grid-cols-2">
            <BoxedImage
              src={beforeUrl}
              detections={result.detections.before}
              imageSize={result.image_size.before}
              title="Before"
              classNames={classNames}
              highlightClass={highlightClass}
              showAll={showAllBoxes}
            />
            <BoxedImage
              src={afterUrl}
              detections={result.detections.after}
              imageSize={result.image_size.after}
              title="After"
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
