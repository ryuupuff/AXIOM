import { Activity, ArrowUpRight, Box, ChartNoAxesCombined, Grid2X2, Network, Workflow } from "lucide-react";
import Link from "next/link";

import { EngineDetails } from "@/components/engine-details";
import { GridPreview } from "@/components/grid-preview";
import { buttonVariants } from "@/components/ui/button";

const plannedTools = [
  { name: "Dataset Explorer", icon: Grid2X2 },
  { name: "Perception Inspector", icon: Box },
  { name: "Symbolic Solver", icon: Workflow },
  { name: "Search Traces", icon: Network },
  { name: "Benchmark Analytics", icon: ChartNoAxesCombined },
];

export default function OverviewPage() {
  return (
    <>
      <section className="overview-hero" aria-labelledby="page-title">
        <div className="hero-copy">
          <p className="workspace-label"><span /> ARC-AGI Research</p>
          <h1 id="page-title">Reasoning<br />Observatory</h1>
          <p className="hero-description">A research workspace for exploring ARC grids, inspecting objects, and tracing symbolic programs.</p>
          <Link href="/system" className={buttonVariants()}>
            System status <ArrowUpRight aria-hidden="true" />
          </Link>
        </div>
        <GridPreview />
      </section>

      <section className="overview-section" aria-labelledby="connection-heading">
        <div className="section-heading">
          <Activity size={17} aria-hidden="true" />
          <h2 id="connection-heading">Engine connection</h2>
        </div>
        <EngineDetails />
      </section>

      <section className="overview-section" aria-labelledby="planned-heading">
        <div className="section-heading">
          <h2 id="planned-heading">Planned workspace tools</h2>
        </div>
        <ul className="tool-grid">
          {plannedTools.map(({ name, icon: Icon }) => (
            <li key={name}>
              <Icon size={20} aria-hidden="true" />
              <span>{name}</span>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
