export const healthPath = "/api/v1/health";

export type HealthResponse = {
  status: "ok";
  api_version: "v1";
  engine_version: string;
};

function isHealthResponse(data: unknown): data is HealthResponse {
  return (
    typeof data === "object" &&
    data !== null &&
    "status" in data &&
    data.status === "ok" &&
    "api_version" in data &&
    data.api_version === "v1" &&
    "engine_version" in data &&
    typeof data.engine_version === "string" &&
    data.engine_version.length > 0
  );
}

export async function fetchHealth(signal: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(healthPath, {
    cache: "no-store",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    throw new Error("Health endpoint unavailable");
  }
  const data: unknown = await response.json();
  if (!isHealthResponse(data)) {
    throw new Error("Unexpected health response");
  }
  return data;
}
