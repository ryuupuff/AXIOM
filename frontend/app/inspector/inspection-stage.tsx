"use client";

import { skipToken, useQuery } from "@tanstack/react-query";
import { Download, Minus, Plus } from "lucide-react";
import { useState } from "react";

import { ArcGrid } from "@/components/arc-grid";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  analysisPage, fetchMatches, fetchObject, fetchRelationships, fetchScene, sceneExport,
  type SceneLocation, type Settings, type Side,
} from "@/lib/api/perception";
import type { ArcRaster } from "@/lib/api/tasks";

import { InspectorError, MatchPanel, PropertiesPanel, RelationshipPanel, Stepper } from "./analysis-panels";
import { GridOverlay, type Highlight, type OverlayOptions } from "./grid-overlay";
import styles from "./inspector.module.css";

const zoomLevels = [1, 1.5, 2, 3];
const overlayControls = [
  ["masks", "Masks"], ["boxes", "Bounding boxes"], ["centroids", "Centroids"],
] as const;

type Analysis = "Properties" | "Relationships" | "Matches";

export function InspectionStage({ taskId, index, settings, input, output }: {
  taskId: string; index: number; settings: Settings; input: ArcRaster; output?: ArcRaster;
}) {
  const [side, setSide] = useState<Side>("input");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [analysis, setAnalysis] = useState<Analysis>("Properties");
  const [itemIndex, setItemIndex] = useState(0);
  const [transformIndex, setTransformIndex] = useState(0);
  const [zoomIndex, setZoomIndex] = useState(0);
  const [overlays, setOverlays] = useState<OverlayOptions>({ masks: false, boxes: true, centroids: false });

  const shared = { taskId, entry: index, connectivity: settings.connectivity, grouping: settings.grouping };
  const inputLocation: SceneLocation = {
    ...shared, role: output ? "demo-input" : "test-input", background: settings.inputBackground,
  };
  const outputLocation: SceneLocation = { ...shared, role: "demo-output", background: settings.outputBackground };
  const location = side === "input" ? inputLocation : outputLocation;

  const inputScene = useQuery({
    queryKey: ["scene", inputLocation], queryFn: ({ signal }) => fetchScene(inputLocation, signal),
  });
  const outputScene = useQuery({
    queryKey: ["scene", outputLocation],
    queryFn: output ? ({ signal }) => fetchScene(outputLocation, signal) : skipToken,
  });
  const scene = side === "input" ? inputScene.data : outputScene.data;
  const properties = useQuery({
    queryKey: ["object", location, selectedId],
    queryFn: analysis === "Properties" && selectedId !== null
      ? ({ signal }) => fetchObject(location, selectedId, signal) : skipToken,
  });
  const page = analysisPage(itemIndex);
  const relationships = useQuery({
    queryKey: ["relationships", location, selectedId, page],
    queryFn: analysis === "Relationships" && selectedId !== null
      ? ({ signal }) => fetchRelationships(location, selectedId, page, signal) : skipToken,
  });
  const matches = useQuery({
    queryKey: ["correspondence", taskId, index, settings, side, selectedId, page],
    queryFn: analysis === "Matches" && output && selectedId !== null
      ? ({ signal }) => fetchMatches(taskId, index, settings, side, selectedId, page, signal) : skipToken,
  });

  const pair = analysis === "Relationships" && relationships.data
    ? relationships.data.items[itemIndex % relationships.data.page_size] : undefined;
  const match = analysis === "Matches" && matches.data
    ? matches.data.items[itemIndex % matches.data.page_size] : undefined;

  const related = pair ? { id: pair.first === selectedId ? pair.second : pair.first, kind: "related" } as const : null;
  const partner = match ? {
    id: side === "input" ? match.output_id : match.input_id,
    kind: match.kind === "verified" ? "verified" : "heuristic",
  } as const : null;

  function changeItem(next: number) {
    setItemIndex(next);
    setTransformIndex(0);
  }

  function choose(boardSide: Side, id: number | null) {
    setSide(boardSide);
    setSelectedId(id);
    changeItem(0);
  }

  function board(boardSide: Side, grid: ArcRaster) {
    const query = boardSide === "input" ? inputScene : outputScene;
    const label = boardSide === "output" ? "Output" : output ? "Input" : "Test input";
    const highlight: Highlight | null = side === boardSide ? related : partner;
    return (
      <div className={styles.board}>
        <ArcGrid grid={grid} label={label} zoom={zoomLevels[zoomIndex]} maxCellRem={2.75}
          fitRows={Math.max(input.length, output?.length ?? 0)}
          fitColumns={Math.max(input[0].length, output?.[0].length ?? 0)}
          overlay={query.data && (
            <GridOverlay scene={query.data} options={overlays} highlight={highlight}
              selectedId={side === boardSide ? selectedId : null} onChoose={(id) => choose(boardSide, id)} />
          )} />
        {query.isError ? <InspectorError error={query.error} retry={() => void query.refetch()} />
          : query.data ? (
            <div className={styles.boardMeta}>
              <span>{query.data.objects.length} objects</span>
              <span>{query.data.background === null ? "No background" : `Background ${query.data.background}`}</span>
              {side === boardSide && selectedId !== null && (
                <a className={styles.objectJump} href="#object-heading">Inspect #{selectedId}</a>
              )}
            </div>
          ) : <p className={styles.boardMeta} role="status">Extracting {label.toLowerCase()} scene…</p>}
      </div>
    );
  }

  const tabs: Analysis[] = output ? ["Properties", "Relationships", "Matches"] : ["Properties", "Relationships"];
  return (
    <div className={styles.workbench}>
      <section className={styles.boardPanel} aria-labelledby="scene-heading">
        <div className={styles.panelHeading}>
          <h2 id="scene-heading">Scene overlays</h2>
          {scene && (
            <a className={buttonVariants({ variant: "outline" })} href={sceneExport(location)} download>
              <Download aria-hidden="true" /> Export scene JSON
            </a>
          )}
        </div>
        <div className={styles.toolbar}>
          <div className={styles.overlayToggles} aria-label="Overlay layers" role="group">
            {overlayControls.map(([key, label]) => (
              <label key={key}>
                <input type="checkbox" checked={overlays[key]}
                  onChange={(event) => setOverlays({ ...overlays, [key]: event.target.checked })} />
                {label}
              </label>
            ))}
          </div>
          <div className={styles.zoom} aria-label="Grid zoom" role="group">
            <Button variant="outline" aria-label="Zoom out" disabled={zoomIndex === 0}
              onClick={() => setZoomIndex(zoomIndex - 1)}><Minus aria-hidden="true" /></Button>
            <Button variant="outline" aria-label="Reset zoom to fit" onClick={() => setZoomIndex(0)}>
              {zoomIndex === 0 ? "Fit" : `${zoomLevels[zoomIndex] * 100}%`}
            </Button>
            <Button variant="outline" aria-label="Zoom in" disabled={zoomIndex === zoomLevels.length - 1}
              onClick={() => setZoomIndex(zoomIndex + 1)}><Plus aria-hidden="true" /></Button>
          </div>
        </div>
        <div className={styles.boards} data-paired={Boolean(output)}>
          {board("input", input)}
          {output && board("output", output)}
        </div>
        {scene && (
          <p className={styles.backgroundHint}>
            {side === "output" ? "Output" : "Input"} background candidates
            <span>Border {scene.background_candidates.border.join(", ")}</span>
            <span>Whole grid {scene.background_candidates.whole_grid.join(", ")}</span>
          </p>
        )}
      </section>
      <aside className={styles.analysisPanel} aria-labelledby="object-heading">
        <div className={styles.panelHeading}>
          <h2 id="object-heading">Object inspection</h2>
          {selectedId !== null && <span className={styles.selectionId}>#{selectedId}</span>}
        </div>
        <div className={styles.objectControls}>
          {output && (
            <div className={styles.sideSwitch} role="group" aria-label="Object side">
              <button type="button" aria-pressed={side === "input"} onClick={() => choose("input", null)}>Input</button>
              <button type="button" aria-pressed={side === "output"} onClick={() => choose("output", null)}>Output</button>
            </div>
          )}
          <label>Object
            <select aria-label="Object" value={selectedId ?? ""} disabled={!scene?.objects.length}
              onChange={(event) => choose(side, event.target.value === "" ? null : Number(event.target.value))}>
              <option value="">Select an object</option>
              {scene?.objects.map(({ id }) => <option value={id} key={id}>Object #{id}</option>)}
            </select>
          </label>
        </div>
        <div className={styles.analysisTabs} role="group" aria-label="Analysis">
          {tabs.map((tab) => (
            <button key={tab} type="button" aria-pressed={analysis === tab}
              onClick={() => { setAnalysis(tab); changeItem(0); }}>{tab}</button>
          ))}
        </div>
        {selectedId === null ? (
          <p className={styles.state}>{scene && scene.objects.length === 0
            ? "This segmentation contains no objects." : "Select an occupied cell or choose an object to inspect."}</p>
        ) : (
          <div className={styles.analysisBody}>
            {analysis === "Properties" && (properties.isError
              ? <InspectorError error={properties.error} retry={() => void properties.refetch()} />
              : properties.data ? <PropertiesPanel object={properties.data} />
              : <p role="status">Loading object properties…</p>)}
            {analysis === "Relationships" && (relationships.isError
              ? <InspectorError error={relationships.error} retry={() => void relationships.refetch()} />
              : relationships.data ? pair ? (
                <>
                  <Stepper label="Relation" index={itemIndex} total={relationships.data.total} onChange={changeItem} />
                  <RelationshipPanel pair={pair} objectId={selectedId} />
                </>
              ) : <p>No relationships for this object.</p> : <p role="status">Loading object relationships…</p>)}
            {analysis === "Matches" && (matches.isError
              ? <InspectorError error={matches.error} retry={() => void matches.refetch()} />
              : matches.data ? match ? (
                <>
                  <Stepper label="Candidate" index={itemIndex} total={matches.data.total} onChange={changeItem} />
                  <MatchPanel match={match} transformIndex={transformIndex} setTransform={setTransformIndex} />
                </>
              ) : <p>No correspondence candidates for this object.</p> : <p role="status">Comparing demonstration scenes…</p>)}
          </div>
        )}
      </aside>
    </div>
  );
}
