import type { Metadata } from "next";
import { Suspense } from "react";

import { DatasetExplorer, ExplorerLoading } from "./dataset-explorer";
import styles from "./explorer.module.css";

export const metadata: Metadata = { title: "Dataset Explorer" };

export default function ExplorerPage() {
  return (
    <>
      <header className={styles.heading}>
        <div>
          <p>ARC-AGI-1 <span aria-hidden="true">/</span> Development</p>
          <h1>Dataset Explorer</h1>
        </div>
      </header>
      <Suspense fallback={<ExplorerLoading />}>
        <DatasetExplorer />
      </Suspense>
    </>
  );
}
