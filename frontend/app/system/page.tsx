import type { Metadata } from "next";
import { Activity } from "lucide-react";

import { EngineDetails, RefreshConnection } from "@/components/engine-details";
import { healthPath } from "@/lib/api/health";

export const metadata: Metadata = { title: "System status" };

export default function SystemPage() {
  return (
    <>
      <div className="system-heading">
        <div>
          <h1>System status</h1>
          <p>Connection to the local AXIOM engine.</p>
        </div>
        <RefreshConnection />
      </div>
      <section className="overview-section" aria-labelledby="connection-heading">
        <div className="section-heading">
          <Activity size={17} aria-hidden="true" />
          <h2 id="connection-heading">Engine connection</h2>
        </div>
        <EngineDetails />
      </section>
      <section className="overview-section" aria-labelledby="endpoint-heading">
        <div className="section-heading">
          <h2 id="endpoint-heading">Health endpoint</h2>
        </div>
        <div className="endpoint-panel">
          <a href={healthPath}><span>GET</span> {healthPath}</a>
          <a href="/api/v1/openapi.json">OpenAPI contract</a>
        </div>
      </section>
    </>
  );
}
