import { useState } from "react";

export default function CompareSlider({
  beforeSrc,
  afterSrc,
  beforeLabel = "Original",
  afterLabel = "Overlay",
  alt = "Visual comparison slider",
}) {
  const [position, setPosition] = useState(50);

  if (!beforeSrc || !afterSrc) {
    return null;
  }

  return (
    <div className="space-y-2.5">
      <div className="relative mx-auto aspect-square w-full max-w-[340px] select-none overflow-hidden rounded-2xl border border-[var(--c-border)] bg-neutral-900 shadow-[var(--c-shadow-sm)]">
        <img
          src={beforeSrc}
          alt={`${alt} - ${beforeLabel}`}
          draggable={false}
          className="h-full w-full object-contain"
        />

        <img
          src={afterSrc}
          alt={`${alt} - ${afterLabel}`}
          draggable={false}
          className="absolute inset-0 h-full w-full object-contain"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
        />

        {/* Divider line */}
        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.65)]"
          style={{ left: `${position}%` }}
        >
          <div className="absolute left-1/2 top-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-neutral-300 bg-white text-[11px] font-bold text-neutral-800 shadow">
            ⇄
          </div>
        </div>

        <span className="pointer-events-none absolute left-2.5 top-2.5 rounded-full bg-black/70 px-2.5 py-0.5 text-[10px] font-semibold text-white">
          {afterLabel}
        </span>
        <span className="pointer-events-none absolute right-2.5 top-2.5 rounded-full bg-black/70 px-2.5 py-0.5 text-[10px] font-semibold text-white">
          {beforeLabel}
        </span>
      </div>

      <div className="mx-auto flex max-w-[340px] items-center gap-3 text-[11px] text-[var(--c-muted)]">
        <span>{beforeLabel}</span>
        <input
          type="range"
          min="0"
          max="100"
          value={position}
          onChange={(e) => setPosition(Number(e.target.value))}
          aria-label={`Blend between ${beforeLabel} and ${afterLabel}`}
          className="w-full accent-[var(--c-accent)]"
        />
        <span>{afterLabel}</span>
      </div>
    </div>
  );
}
