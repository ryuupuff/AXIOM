import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";

import { Inspector } from "./inspector";
import styles from "./inspector.module.css";

export const metadata: Metadata = { title: "Perception Inspector" };

export default function InspectorPage() {
  return (
    <>
      <header className={styles.heading}>
        <div>
          <p>ARC-AGI-1 <span aria-hidden="true">/</span> Development</p>
          <h1>Perception Inspector</h1>
        </div>
        <Link href="/explorer">Browse development tasks</Link>
      </header>
      <Suspense fallback={<p className={styles.state} role="status">Loading puzzle…</p>}>
        <Inspector />
      </Suspense>
    </>
  );
}
