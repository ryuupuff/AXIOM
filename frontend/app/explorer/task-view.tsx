"use client";

import { ArrowLeft, ArrowRight, Minus, Plus, ScanLine } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { ArcGrid } from "@/components/arc-grid";
import { Button, buttonVariants } from "@/components/ui/button";
import type { TaskDetail } from "@/lib/api/tasks";
import { cn } from "@/lib/utils";

import styles from "./explorer.module.css";

const zoomLevels = [1, 1.5, 2, 3] as const;

export function TaskView({ task, taskHref }: { task: TaskDetail; taskHref: (id: string) => string }) {
  const [zoomIndex, setZoomIndex] = useState(0);
  const zoom = zoomLevels[zoomIndex];

  return (
    <>
      <div className={styles.taskHeader}>
        <div>
          <p className={styles.position}>Task {task.position} of {task.total}</p>
          <h2>{task.id}</h2>
        </div>
        <nav aria-label="Adjacent puzzles" className={styles.adjacent}>
          {task.previous_id === null
            ? <Button variant="outline" disabled><ArrowLeft aria-hidden="true" /> Previous</Button>
            : <Link href={taskHref(task.previous_id)} prefetch={false} scroll={false}
                aria-keyshortcuts="ArrowLeft" className={buttonVariants({ variant: "outline" })}>
                <ArrowLeft aria-hidden="true" /> Previous
              </Link>}
          {task.next_id === null
            ? <Button variant="outline" disabled>Next <ArrowRight aria-hidden="true" /></Button>
            : <Link href={taskHref(task.next_id)} prefetch={false} scroll={false}
                aria-keyshortcuts="ArrowRight" className={buttonVariants({ variant: "outline" })}>
                Next <ArrowRight aria-hidden="true" />
              </Link>}
        </nav>
      </div>
      <div className={styles.taskToolbar}>
        <nav aria-label="Puzzle sections" className={styles.sectionLinks}>
          <a href="#demonstrations">Demonstrations <span>{task.demonstrations.length}</span></a>
          <a href="#test-inputs">Test inputs <span>{task.test_inputs.length}</span></a>
        </nav>
        <Link href={`/inspector?task=${task.id}`} className={buttonVariants({ variant: "outline" })}>
          <ScanLine aria-hidden="true" /> Inspect puzzle
        </Link>
        <div className={styles.zoom} role="group" aria-label="Grid zoom">
          <Button variant="outline" aria-label="Zoom out" disabled={zoomIndex === 0}
            onClick={() => setZoomIndex(zoomIndex - 1)}><Minus aria-hidden="true" /></Button>
          <Button variant="outline" aria-label="Reset zoom to fit" onClick={() => setZoomIndex(0)}>
            {zoomIndex === 0 ? "Fit" : `${zoom * 100}%`}
          </Button>
          <Button variant="outline" aria-label="Zoom in" disabled={zoomIndex === zoomLevels.length - 1}
            onClick={() => setZoomIndex(zoomIndex + 1)}><Plus aria-hidden="true" /></Button>
        </div>
      </div>
      <section id="demonstrations" aria-labelledby="demonstrations-heading" className={styles.gridSection}>
        <h3 id="demonstrations-heading">Demonstrations</h3>
        {task.demonstrations.map(({ input, output }, index) => {
          const fitRows = Math.max(input.length, output.length);
          const fitColumns = Math.max(input[0].length, output[0].length);
          return (
            <article className={styles.example} key={index}>
              <h4>Demonstration {index + 1}</h4>
              <div className={styles.gridPair}>
                <ArcGrid grid={input} label="Input" zoom={zoom} fitRows={fitRows} fitColumns={fitColumns} />
                <ArrowRight className={styles.pairArrow} aria-hidden="true" size={16} />
                <ArcGrid grid={output} label="Output" zoom={zoom} fitRows={fitRows} fitColumns={fitColumns} />
              </div>
            </article>
          );
        })}
      </section>
      <section id="test-inputs" aria-labelledby="test-heading" className={styles.gridSection}>
        <h3 id="test-heading">Test inputs</h3>
        <div className={styles.testGrids}>
          {task.test_inputs.map((grid, index) => (
            <div className={cn(styles.example, styles.testExample)} key={index}>
              <ArcGrid grid={grid} label={`Test input ${index + 1}`} zoom={zoom} />
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
