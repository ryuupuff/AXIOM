"use client";

import { useMemo, type CSSProperties, type MouseEvent } from "react";

import type { Bounds, Scene } from "@/lib/api/perception";

import styles from "./inspector.module.css";

export type OverlayOptions = { masks: boolean; boxes: boolean; centroids: boolean };
export type Highlight = { id: number; kind: "verified" | "heuristic" | "related" };

export function GridOverlay({ scene, options, selectedId, highlight, onChoose }: {
  scene: Scene;
  options: OverlayOptions;
  selectedId: number | null;
  highlight: Highlight | null;
  onChoose: (id: number) => void;
}) {
  const [rows, columns] = scene.shape;
  const occupied = useMemo(() => {
    const result = new Map<number, number>();
    for (const object of scene.objects) {
      for (const [row, column] of object.cells) result.set(row * columns + column, object.id);
    }
    return result;
  }, [scene, columns]);

  function bounds([top, left, bottom, right]: Bounds): CSSProperties {
    return {
      top: `${100 * top / rows}%`, left: `${100 * left / columns}%`,
      width: `${100 * (right - left) / columns}%`, height: `${100 * (bottom - top) / rows}%`,
    };
  }

  function select(event: MouseEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const row = Math.floor((event.clientY - box.top) * rows / box.height);
    const column = Math.floor((event.clientX - box.left) * columns / box.width);
    if (row < 0 || column < 0 || row >= rows || column >= columns) return;
    const objectId = occupied.get(row * columns + column);
    if (objectId !== undefined) onChoose(objectId);
  }

  return (
    <div className={styles.overlay} onClick={select} aria-hidden="true">
      {options.masks && scene.objects.flatMap((object) => object.cells.map(([row, column]) => (
        <span key={row * columns + column} className={styles.mask}
          style={bounds([row, column, row + 1, column + 1])} data-overlay="mask" />
      )))}
      {scene.objects.map((object) => {
        const variant = selectedId === object.id ? "selected" : highlight?.id === object.id ? highlight.kind : null;
        if (!options.boxes && variant === null) return null;
        return <span key={object.id} className={styles.box} style={bounds(object.bbox)}
          data-overlay="bbox" data-object-id={object.id} data-highlight={variant ?? undefined} />;
      })}
      {options.centroids && scene.objects.map(({ id, centroid: [row, column] }) => (
        <span key={id} className={styles.centroid} data-overlay="centroid" data-object-id={id}
          style={{ top: `${100 * (row + 0.5) / rows}%`, left: `${100 * (column + 0.5) / columns}%` }} />
      ))}
    </div>
  );
}
