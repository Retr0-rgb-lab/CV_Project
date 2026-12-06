"use client";

import { useRef, useState } from "react";
import { Detection, STATUS_STYLE } from "@/lib/types";

interface Props {
  src: string;
  detections: Detection[];
  imageSize: number[]; // [W, H]
  title: string;
  classNames: Record<string, string>;
  highlightClass: string | null;
  showAll: boolean;
}

/**
 * One photo with its detection boxes drawn as an SVG overlay.
 *
 * The boxes are in original-image pixels, so the overlay uses a viewBox of the image
 * size and scales with the rendered <img>. That keeps the boxes crisp at any zoom and
 * avoids re-encoding the photo on the backend.
 */
export default function BoxedImage({
  src,
  detections,
  imageSize,
  title,
  classNames,
  highlightClass,
  showAll,
}: Props) {
  // The boxes come in original-image pixels, so the overlay viewBox must be the size the
  // boxes were computed against. That is the backend's image_size, NOT the size of the file
  // the browser happens to display: if the two differ (a resized preview, a re-encoded
  // upload) the boxes land in the wrong place. The backend size wins; the natural size is
  // only a fallback for when it is missing.
  const [natural, setNatural] = useState<number[]>(imageSize);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const backendSize =
    imageSize && imageSize.length === 2 && imageSize[0] > 0 && imageSize[1] > 0
      ? imageSize
      : null;

  const [W, H] = backendSize ?? natural;
  // Keep the aspect ratio of the box coordinate system, so a preview whose own aspect
  // differs from the original does not stretch the overlay.
  const aspect = W > 0 && H > 0 ? `${W} / ${H}` : undefined;
  // A highlighted class is always drawn; when nothing is highlighted the application
  // threshold (0.25) decides, unless the user asked for every candidate box.
  const visible = detections.filter((d) => {
    if (highlightClass && d.cls === highlightClass) return true;
    return showAll || d.conf >= 0.25;
  });

  return (
    <figure className="flex flex-col gap-2">
      <figcaption className="flex items-baseline justify-between text-sm text-slate-600">
        <span className="font-medium text-slate-800">{title}</span>
        <span className="tabular-nums text-xs">
          {visible.length} / {detections.length} boxes shown
        </span>
      </figcaption>
      <div
        className="relative w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-50"
        style={aspect ? { aspectRatio: aspect } : undefined}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          ref={imgRef}
          src={src}
          alt={title}
          className="absolute inset-0 h-full w-full object-fill"
          onLoad={(e) => {
            if (backendSize) return;
            const el = e.currentTarget;
            if (el.naturalWidth && el.naturalHeight) {
              setNatural([el.naturalWidth, el.naturalHeight]);
            }
          }}
        />
        <svg
          className="pointer-events-none absolute inset-0 h-full w-full"
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
        >
          {visible.map((d, i) => {
            const [x1, y1, x2, y2] = d.bbox;
            const color = STATUS_STYLE["不变"].dot;
            const dim = highlightClass && d.cls !== highlightClass;
            return (
              <g key={`${d.cls}-${i}`} opacity={dim ? 0.15 : 1}>
                <rect
                  x={x1}
                  y={y1}
                  width={x2 - x1}
                  height={y2 - y1}
                  fill="none"
                  stroke={color}
                  strokeWidth={Math.max(3, W / 500)}
                />
                <rect
                  x={x1}
                  y={Math.max(0, y1 - H / 28)}
                  width={Math.max(W / 7, (x2 - x1) * 0.6)}
                  height={H / 28}
                  fill={color}
                  opacity={0.85}
                />
                <text
                  x={x1 + W / 200}
                  y={Math.max(H / 40, y1 - H / 80)}
                  fontSize={H / 36}
                  fill="#ffffff"
                  fontFamily="ui-sans-serif, system-ui, sans-serif"
                >
                  {classNames[d.cls] ?? d.cls} {d.conf.toFixed(2)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </figure>
  );
}
