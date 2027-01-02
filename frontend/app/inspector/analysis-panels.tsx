import { ChevronLeft, ChevronRight } from "lucide-react";
import type { ReactNode } from "react";

import { ARC_PALETTE } from "@/components/arc-grid";
import { Button } from "@/components/ui/button";
import type { Match, ObjectDetails, Relationship } from "@/lib/api/perception";
import { TaskApiError } from "@/lib/api/tasks";

import styles from "./inspector.module.css";

export function InspectorError({ error, retry }: { error: Error; retry: () => void }) {
  const status = error instanceof TaskApiError ? error.status : null;
  const limited = error instanceof TaskApiError && error.code === "comparison_limit";
  const messages: Record<number, string> = {
    404: "Selection is outside the development dataset or this scene.",
    422: "The inspection request is invalid.",
    503: "The development dataset is unavailable.",
  };
  return (
    <div className={styles.state} role="alert">
      <p>{limited ? "Comparison limit reached. Change segmentation to inspect this pair."
        : messages[status ?? 0] ?? "Could not reach the perception API."}</p>
      {!limited && status !== 404 && status !== 422 && <Button variant="outline" onClick={retry}>Retry</Button>}
    </div>
  );
}

function Facts({ values }: { values: [string, ReactNode][] }) {
  return <dl className={styles.facts}>{values.map(([label, value]) => (
    <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
  ))}</dl>;
}

function Colour({ value }: { value: number }) {
  return <span className={styles.colour}><i style={{ background: ARC_PALETTE[value] }} />{value}</span>;
}

export function Stepper({ label, index, total, onChange }: {
  label: string; index: number; total: number; onChange: (index: number) => void;
}) {
  return (
    <div className={styles.stepper} aria-label={`${label} navigation`} role="group">
      <Button variant="outline" aria-label={`Previous ${label.toLowerCase()}`}
        disabled={index <= 0} onClick={() => onChange(index - 1)}><ChevronLeft aria-hidden="true" /></Button>
      <span>{label} {index + 1} of {total}</span>
      <Button variant="outline" aria-label={`Next ${label.toLowerCase()}`}
        disabled={index + 1 >= total} onClick={() => onChange(index + 1)}><ChevronRight aria-hidden="true" /></Button>
    </div>
  );
}

export function PropertiesPanel({ object }: { object: ObjectDetails }) {
  const axes = [
    ["Horizontal", object.symmetry.horizontal],
    ["Vertical", object.symmetry.vertical],
    ["Main diagonal", object.symmetry.main_diagonal],
    ["Anti-diagonal", object.symmetry.anti_diagonal],
  ].filter(([, symmetric]) => symmetric).map(([axis]) => axis).join(", ");

  return (
    <>
      <Facts values={[
        ["Shape", object.shape_kind.replaceAll("_", " ")],
        ["Bounds", object.bbox.join(", ")],
        ["Dimensions", `${object.height} × ${object.width}`],
        ["Centroid", object.centroid.map((value) => value.toFixed(2)).join(", ")],
        ["Area", `${object.area} px`],
        ["Aspect ratio", object.aspect_ratio.toFixed(2)],
        ["Fill", `${(object.fill_ratio * 100).toFixed(1)}%`],
        ["Reflections", axes || "None"],
        ["Rotations", object.symmetry.rotations.map((value) => `${value}°`).join(", ") || "None"],
        ["Dominant colours", object.dominant_colours.map((value) => <Colour key={value} value={value} />)],
      ]} />
      <h3 className={styles.panelSubhead}>Colour counts</h3>
      <ul className={styles.colourCounts}>
        {object.colours.map((value) => <li key={value}><Colour value={value} /><span>{object.colour_counts[value]}</span></li>)}
      </ul>
    </>
  );
}

export function RelationshipPanel({ pair, objectId }: { pair: Relationship; objectId: number }) {
  const isFirst = pair.first === objectId;
  const direction = isFirst ? 1 : -1;
  const inside = isFirst ? pair.second_bbox_contains_first : pair.first_bbox_contains_second;
  const contains = isFirst ? pair.first_bbox_contains_second : pair.second_bbox_contains_first;
  const enclosed = isFirst ? pair.second_encloses_first : pair.first_encloses_second;
  const encloses = isFirst ? pair.first_encloses_second : pair.second_encloses_first;

  return (
    <>
      <h3 className={styles.panelSubhead}>Object {isFirst ? pair.second : pair.first}</h3>
      <Facts values={[
        ["Offset", [pair.row_offset * direction, pair.column_offset * direction].map((value) => value.toFixed(2)).join(", ")],
        ["Centroid distance", pair.centroid_distance.toFixed(2)],
        ["Minimum cell distance", pair.minimum_manhattan_distance],
        ["Contact", [pair.edge_contact && "Edge", pair.diagonal_contact && "Diagonal"].filter(Boolean).join(", ") || "None"],
        ["Bounding boxes", [contains && "Contains neighbour", inside && "Inside neighbour"].filter(Boolean).join(", ") || "No containment"],
        ["Enclosure", [encloses && "Encloses neighbour", enclosed && "Enclosed by neighbour"].filter(Boolean).join(", ") || "None"],
      ]} />
    </>
  );
}

export function MatchPanel({ match, transformIndex, setTransform }: {
  match: Match; transformIndex: number; setTransform: (index: number) => void;
}) {
  const verified = match.kind === "verified";
  const transform = match.transforms[transformIndex];
  return (
    <div className={styles.matchDetails}>
      <div className={styles.matchKey}>
        <span data-kind={verified ? "verified" : "heuristic"}>{verified ? "Verified" : "Heuristic"}</span>
        <span>Input #{match.input_id} → Output #{match.output_id}</span>
      </div>
      {transform ? (
        <>
          <Stepper label="Transform" index={transformIndex} total={match.transforms.length} onChange={setTransform} />
          <Facts values={[
            ["Reflection", transform.orientation.reflect_lr ? "Left to right" : "None"],
            ["Rotation", `${transform.orientation.rotation_ccw}° counterclockwise`],
            ["Offset (row, column)", transform.offset.join(", ")],
            ["Colour map", transform.orientation.colour_map.map(([from, to]) => (
              <span key={from} className={styles.colourMap}><Colour value={from} /> → <Colour value={to} /></span>
            ))],
          ]} />
        </>
      ) : (
        <p className={styles.hypothesis}>{match.kind === "colour_conflict"
          ? "Compatible geometry with a colour mapping conflict."
          : `Possible shape change · overlap IoU ${match.iou?.toFixed(2)}`}</p>
      )}
    </div>
  );
}
