"use client";

import { QueryClient, QueryClientProvider, skipToken, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useRef, useState, type FormEvent } from "react";

import { Button } from "@/components/ui/button";
import { fetchTask, fetchTasks, TaskApiError, type TaskFilters } from "@/lib/api/tasks";

import { TaskView } from "./task-view";
import styles from "./explorer.module.css";

type QueryChange = Record<string, string | number | null>;

function changeLocation(changes: QueryChange, replace = false) {
  const url = new URL(window.location.href);
  for (const [key, value] of Object.entries(changes)) {
    if (value === null || value === "") url.searchParams.delete(key);
    else url.searchParams.set(key, String(value));
  }
  if (url.href === window.location.href) return;
  if (replace) window.history.replaceState(null, "", url);
  else window.history.pushState(null, "", url);
}

export function ExplorerLoading({ label = "Loading development tasks…" }: { label?: string }) {
  return <p className={styles.state} role="status">{label}</p>;
}

function ExplorerError({ error, retry, scope }: { error: Error; retry: () => void; scope: "list" | "task" }) {
  const status = error instanceof TaskApiError ? error.status : null;
  const invalidTask = scope === "task" && (status === 404 || status === 422);
  const message = invalidTask
    ? status === 404 ? "Task not found in the development split." : "A task ID must be eight hexadecimal characters."
    : status === 503 ? "The development dataset is unavailable." : "Could not reach the task API.";
  return (
    <div className={styles.state} role="alert">
      <p>{message}</p>
      {invalidTask
        ? <p>Choose a task from the list.</p>
        : <Button variant="outline" onClick={retry}>Retry</Button>}
    </div>
  );
}

function ExplorerContent() {
  const params = useSearchParams();
  const rawPage = Number(params.get("page"));
  const rawMinimum = Number(params.get("min_demonstrations"));
  const rawTestInputs = params.get("test_inputs");
  const filters: TaskFilters = {
    page: Number.isSafeInteger(rawPage) && rawPage > 0 ? rawPage : 1,
    q: (params.get("q") ?? "").slice(0, 32),
    minDemonstrations: Number.isSafeInteger(rawMinimum) && rawMinimum > 1 ? rawMinimum : null,
    testInputs: rawTestInputs === "single" || rawTestInputs === "multiple" ? rawTestInputs : "",
  };
  const requestedId = params.get("task")?.trim().toLowerCase() || null;
  const searchInput = useRef<HTMLInputElement>(null);
  const catalog = useQuery({
    queryKey: ["development", "catalog", filters],
    queryFn: ({ signal }) => fetchTasks(filters, signal),
  });
  const selectedId = requestedId ?? catalog.data?.items[0]?.id;
  const puzzle = useQuery({
    queryKey: ["development", "task", selectedId],
    queryFn: selectedId ? ({ signal }) => fetchTask(selectedId, signal) : skipToken,
  });
  const pageCount = catalog.data ? Math.ceil(catalog.data.total / catalog.data.page_size) : 0;

  useEffect(() => {
    const candidate = catalog.data?.items[0]?.id;
    const current = new URLSearchParams(window.location.search);
    if (candidate && !current.get("task")?.trim()) changeLocation({ task: candidate }, true);
  }, [catalog.data]);

  useEffect(() => {
    if (searchInput.current) searchInput.current.value = filters.q;
  }, [filters.q]);

  useEffect(() => {
    function handleShortcut(event: KeyboardEvent) {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const target = event.target;
      if (target instanceof Element && target.closest(
        "input, textarea, select, [contenteditable], [data-grid-scroll]",
      )) return;
      if (event.key === "/") {
        event.preventDefault();
        searchInput.current?.focus();
        return;
      }
      const neighbor = event.key === "ArrowLeft" ? puzzle.data?.previous_id
        : event.key === "ArrowRight" ? puzzle.data?.next_id : null;
      if (neighbor && !(target instanceof Element && target.closest("button"))) {
        event.preventDefault();
        changeLocation({ task: neighbor });
      }
    }
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [puzzle.data]);

  function taskHref(id: string) {
    const query = new URLSearchParams(params);
    query.set("task", id);
    return `/explorer?${query}`;
  }

  function submitSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const search = searchInput.current?.value.trim() ?? "";
    changeLocation({ q: search, page: null });
  }

  function clearFilters() {
    if (searchInput.current) searchInput.current.value = "";
    changeLocation({ q: null, min_demonstrations: null, test_inputs: null, page: null });
  }

  function setPage(page: number) {
    changeLocation({ page: page === 1 ? null : page });
  }

  return (
    <div className={styles.workbench}>
      <section className={styles.catalog} aria-labelledby="catalog-heading">
        <div className={styles.catalogControls}>
          <div className={styles.catalogHeading}>
            <h2 id="catalog-heading">Tasks</h2>
            {catalog.data && (
              <span aria-live="polite">{catalog.data.total} {catalog.data.total === 1 ? "result" : "results"}</span>
            )}
          </div>
          <form className={styles.search} onSubmit={submitSearch} aria-label="Search development tasks">
            <input ref={searchInput} name="q" type="search" aria-label="Task ID" placeholder="Search task ID"
              maxLength={32} defaultValue={filters.q} autoComplete="off" spellCheck={false} />
            <Button variant="outline" type="submit" aria-label="Search tasks"><Search aria-hidden="true" /></Button>
          </form>
          <div className={styles.filters}>
            <div>
              <label htmlFor="minimum-demonstrations">Demonstrations</label>
              <select id="minimum-demonstrations" value={filters.minDemonstrations ?? ""}
                onChange={(event) => changeLocation({ min_demonstrations: event.target.value, page: null })}>
                <option value="">Any count</option>
                {[2, 3, 4, 5].map((count) => <option key={count} value={count}>{count} or more</option>)}
                {filters.minDemonstrations !== null && filters.minDemonstrations > 5 &&
                  <option value={filters.minDemonstrations}>{filters.minDemonstrations} or more</option>}
              </select>
            </div>
            <div>
              <label htmlFor="test-input-filter">Test inputs</label>
              <select id="test-input-filter" value={filters.testInputs}
                onChange={(event) => changeLocation({ test_inputs: event.target.value, page: null })}>
                <option value="">Any count</option>
                <option value="single">Single</option>
                <option value="multiple">Multiple</option>
              </select>
            </div>
          </div>
          {(filters.q || filters.testInputs || filters.minDemonstrations) &&
            <button className={styles.clear} type="button" onClick={clearFilters}>Clear filters</button>}
        </div>
        {catalog.isPending && <ExplorerLoading />}
        {catalog.isError && <ExplorerError error={catalog.error} scope="list" retry={() => void catalog.refetch()} />}
        {catalog.data && catalog.data.items.length === 0 && (
          <p className={styles.state} role="status">
            {catalog.data.total === 0 ? "No tasks match these filters." : "No tasks on this page."}
          </p>
        )}
        {!!catalog.data?.items.length && (
          <ul className={styles.taskList} aria-label="Development tasks">
            {catalog.data.items.map((task) => (
              <li key={task.id}>
                <Link href={taskHref(task.id)} prefetch={false} scroll={false}
                  aria-current={task.id === selectedId ? "page" : undefined}>
                  <span className={styles.taskId}>{task.id}</span>
                  <span className={styles.taskCounts}>
                    {task.demonstration_count} {task.demonstration_count === 1 ? "demo" : "demos"} · {task.test_input_count} {task.test_input_count === 1 ? "test" : "tests"}
                  </span>
                  <ChevronRight aria-hidden="true" size={15} />
                </Link>
              </li>
            ))}
          </ul>
        )}
        {pageCount > 0 && (pageCount > 1 || filters.page > 1) && (
          <nav className={styles.pagination} aria-label="Task list pages">
            <Button variant="outline" aria-label="Previous page" disabled={filters.page === 1}
              onClick={() => setPage(Math.min(filters.page - 1, pageCount))}><ChevronLeft aria-hidden="true" /></Button>
            <span>Page {filters.page} of {pageCount}</span>
            <Button variant="outline" aria-label="Next page" disabled={filters.page >= pageCount}
              onClick={() => setPage(filters.page + 1)}><ChevronRight aria-hidden="true" /></Button>
          </nav>
        )}
      </section>
      <section className={styles.detail} aria-label="Selected puzzle">
        {selectedId && puzzle.isPending && <ExplorerLoading label="Loading puzzle…" />}
        {puzzle.isError && <ExplorerError error={puzzle.error} scope="task" retry={() => void puzzle.refetch()} />}
        {puzzle.data && <TaskView key={puzzle.data.id} task={puzzle.data} taskHref={taskHref} />}
        {!selectedId && !catalog.isPending && <p className={styles.state}>Select a task to view its grids.</p>}
      </section>
    </div>
  );
}

export function DatasetExplorer() {
  const [queryClient] = useState(() => new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 30_000, refetchOnWindowFocus: false } },
  }));
  return <QueryClientProvider client={queryClient}><ExplorerContent /></QueryClientProvider>;
}
