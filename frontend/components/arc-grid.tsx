import type { CSSProperties, ReactNode } from "react";

import type { ArcRaster } from "@/lib/api/tasks";

import styles from "./arc-grid.module.css";

// ARC-AGI-1 apps/css/common.css, symbols 0 through 9.
export const ARC_PALETTE = [
  "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
  "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
] as const;

export function ArcGrid({
  grid,
  label,
  zoom = 1,
  fitRows = grid.length,
  fitColumns = grid[0].length,
  overlay,
  maxCellRem,
}: {
  grid: ArcRaster;
  label: string;
  zoom?: number;
  fitRows?: number;
  fitColumns?: number;
  overlay?: ReactNode;
  maxCellRem?: number;
}) {
  const rows = grid.length;
  const columns = grid[0].length;
  const dimensions = `${rows} × ${columns}`;
  const style = {
    "--rows": rows, "--columns": columns, "--fit-rows": fitRows, "--fit-columns": fitColumns, "--zoom": zoom,
    "--max-cell": maxCellRem === undefined ? undefined : `${maxCellRem}rem`,
  } as CSSProperties;

  return (
    <figure className={styles.figure}>
      <figcaption className={styles.caption}>
        <span>{label}</span>
        <span className={styles.dimensions}>{dimensions}</span>
      </figcaption>
      <div className={styles.viewport} data-grid-scroll tabIndex={0}
        role="region" aria-label={`${label} grid viewport`}>
        <div className={styles.raster} style={style} role="img"
          aria-label={`${label}, ${rows} rows by ${columns} columns`}>
          {grid.flatMap((row, r) => row.map((colour, c) => (
            <span key={r * columns + c} className={styles.cell} style={{ backgroundColor: ARC_PALETTE[colour] }} />
          )))}
          {overlay}
        </div>
      </div>
    </figure>
  );
}
