"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";

import { fetchHealth, type HealthResponse } from "@/lib/api/health";

type Connection =
  | { state: "checking" }
  | { state: "connected"; health: HealthResponse }
  | { state: "disconnected" };

const HealthContext = createContext<{ connection: Connection; refresh: () => void } | null>(null);

export function HealthProvider({ children }: { children: ReactNode }) {
  const [connection, setConnection] = useState<Connection>({ state: "checking" });
  const active = useRef<AbortController | null>(null);

  const checkHealth = useCallback(async () => {
    active.current?.abort();
    const request = new AbortController();
    active.current = request;

    try {
      const signal = AbortSignal.any([request.signal, AbortSignal.timeout(5000)]);
      const health = await fetchHealth(signal);
      if (!request.signal.aborted) setConnection({ state: "connected", health });
    } catch {
      if (!request.signal.aborted) setConnection({ state: "disconnected" });
    }
  }, []);

  useEffect(() => {
    void checkHealth();
    return () => active.current?.abort();
  }, [checkHealth]);

  function refresh() {
    setConnection({ state: "checking" });
    void checkHealth();
  }

  return <HealthContext.Provider value={{ connection, refresh }}>{children}</HealthContext.Provider>;
}

export function useHealth() {
  const context = useContext(HealthContext);
  if (!context) throw new Error("Connection status requires HealthProvider");
  return context;
}
