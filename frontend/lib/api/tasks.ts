export type ArcRaster = readonly (readonly number[])[];

export type TestInputFilter = "single" | "multiple" | "";

export type TaskFilters = {
  page: number;
  q: string;
  minDemonstrations: number | null;
  testInputs: TestInputFilter;
};

export type TaskSummary = {
  id: string;
  demonstration_count: number;
  test_input_count: number;
};

export type TaskPage = {
  split: "development";
  page: number;
  page_size: number;
  total: number;
  items: TaskSummary[];
};

export type TaskDetail = {
  id: string;
  split: "development";
  position: number;
  total: number;
  previous_id: string | null;
  next_id: string | null;
  demonstrations: { input: ArcRaster; output: ArcRaster }[];
  test_inputs: ArcRaster[];
};

export class TaskApiError extends Error {
  constructor(readonly status: number, readonly code?: string) {
    super(`Task API request failed (${status})`);
  }
}

const tasksPath = "/api/v1/tasks";

export async function fetchTaskApi<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(path, {
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const code = payload?.detail?.code;
    throw new TaskApiError(response.status, typeof code === "string" ? code : undefined);
  }
  return response.json() as Promise<T>;
}

export function fetchTasks(filters: TaskFilters, signal: AbortSignal): Promise<TaskPage> {
  const query = new URLSearchParams({ page: String(filters.page) });
  if (filters.q) query.set("q", filters.q);
  if (filters.minDemonstrations !== null) query.set("min_demonstrations", String(filters.minDemonstrations));
  if (filters.testInputs) query.set("test_inputs", filters.testInputs);
  return fetchTaskApi<TaskPage>(`${tasksPath}?${query}`, signal);
}

export function fetchTask(id: string, signal: AbortSignal): Promise<TaskDetail> {
  if (!/^[0-9a-f]{8}$/i.test(id)) throw new TaskApiError(422);
  return fetchTaskApi<TaskDetail>(`${tasksPath}/${encodeURIComponent(id)}`, signal);
}
