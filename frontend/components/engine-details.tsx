"use client";

import { RefreshCw } from "lucide-react";

import { useHealth } from "@/components/health-provider";
import { Button } from "@/components/ui/button";

export function EngineDetails() {
  const { connection } = useHealth();
  const health = connection.state === "connected" ? connection.health : undefined;
  const status = { checking: "Checking…", connected: "Connected", disconnected: "Disconnected" };

  return (
    <div className="engine-panel">
      <dl className="engine-details">
        <div>
          <dt>Connection</dt>
          <dd className="connection-value" data-state={connection.state}>
            <i aria-hidden="true" /> {status[connection.state]}
          </dd>
        </div>
        <div><dt>Engine version</dt><dd>{health?.engine_version ?? "—"}</dd></div>
        <div><dt>API version</dt><dd>{health?.api_version ?? "—"}</dd></div>
        <div><dt>Dataset scope</dt><dd>Development</dd></div>
      </dl>
      {connection.state === "disconnected" && (
        <p className="connection-help">Check that FastAPI is running on port 8000, then refresh the connection from System status.</p>
      )}
    </div>
  );
}

export function RefreshConnection() {
  const { connection, refresh } = useHealth();
  return (
    <Button variant="outline" onClick={refresh} disabled={connection.state === "checking"}>
      <RefreshCw aria-hidden="true" /> Refresh connection
    </Button>
  );
}
