import { fetchTaskApi } from "./tasks";

export type Side = "input" | "output";
export type Role = "demo-input" | "demo-output" | "test-input";
export type Background = "border" | "whole" | "none" | `${0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9}`;
type Coordinates = readonly [number, number];
export type Bounds = readonly [number, number, number, number];

export type Settings = {
  connectivity: "4" | "8";
  grouping: "same_colour" | "foreground";
  inputBackground: Background;
  outputBackground: Background;
};

export type SceneLocation = {
  taskId: string;
  role: Role;
  entry: number;
  connectivity: Settings["connectivity"];
  grouping: Settings["grouping"];
  background: Background;
};

export type SceneObject = {
  id: number;
  bbox: Bounds;
  centroid: Coordinates;
  cells: Coordinates[];
};

export type Scene = {
  shape: Coordinates;
  background: number | null;
  background_candidates: { border: number[]; whole_grid: number[] };
  connectivity: 4 | 8;
  grouping: Settings["grouping"];
  objects: SceneObject[];
};

export type ObjectDetails = Pick<SceneObject, "id" | "bbox" | "centroid"> & {
  height: number;
  width: number;
  area: number;
  aspect_ratio: number;
  fill_ratio: number;
  colours: number[];
  colour_counts: number[];
  dominant_colours: number[];
  shape_kind: string;
  symmetry: { horizontal: boolean; vertical: boolean; main_diagonal: boolean; anti_diagonal: boolean; rotations: number[] };
};

export type Relationship = {
  first: number;
  second: number;
  row_offset: number;
  column_offset: number;
  centroid_distance: number;
  minimum_manhattan_distance: number;
  edge_contact: boolean;
  diagonal_contact: boolean;
  first_bbox_contains_second: boolean;
  second_bbox_contains_first: boolean;
  first_encloses_second: boolean;
  second_encloses_first: boolean;
};

export type Transform = {
  orientation: { reflect_lr: boolean; rotation_ccw: number; colour_map: Coordinates[] };
  offset: Coordinates;
};

export type Match = {
  kind: "verified" | "colour_conflict" | "shape_change";
  input_id: number;
  output_id: number;
  transforms: Transform[];
  iou: number | null;
};

type Page<T> = { page: number; page_size: number; total: number; items: T[] };
const PAGE_SIZE = 24;

export function analysisPage(index: number) {
  return Math.floor(index / PAGE_SIZE) + 1;
}

function scenePath(location: SceneLocation, suffix = "", page?: number) {
  const { taskId, role, entry, background, connectivity, grouping } = location;
  const query = new URLSearchParams({ background, connectivity, grouping });
  if (page !== undefined) query.set("page", String(page));
  return `/api/v1/tasks/${taskId}/scenes/${role}/${entry}${suffix}?${query}`;
}

export function fetchScene(location: SceneLocation, signal: AbortSignal) {
  return fetchTaskApi<Scene>(scenePath(location), signal);
}

export function fetchObject(location: SceneLocation, objectId: number, signal: AbortSignal) {
  return fetchTaskApi<ObjectDetails>(scenePath(location, `/objects/${objectId}`), signal);
}

export function fetchRelationships(location: SceneLocation, objectId: number, page: number, signal: AbortSignal) {
  return fetchTaskApi<Page<Relationship>>(scenePath(location, `/objects/${objectId}/relationships`, page), signal);
}

export function fetchMatches(
  taskId: string, entry: number, settings: Settings, side: Side, objectId: number, page: number, signal: AbortSignal,
) {
  const query = new URLSearchParams({
    side, object_id: String(objectId), page: String(page),
    connectivity: settings.connectivity, grouping: settings.grouping,
    input_background: settings.inputBackground, output_background: settings.outputBackground,
  });
  return fetchTaskApi<Page<Match>>(`/api/v1/tasks/${taskId}/demonstrations/${entry}/correspondence?${query}`, signal);
}

export function sceneExport(location: SceneLocation) {
  return scenePath(location, "/export");
}
