"use client";

import { QueryClient, QueryClientProvider, skipToken, useQuery } from "@tanstack/react-query";
import { ArrowUpRight } from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { type Background, type Settings } from "@/lib/api/perception";
import { fetchTask, fetchTasks, type TaskDetail } from "@/lib/api/tasks";

import { InspectorError } from "./analysis-panels";
import { InspectionStage } from "./inspection-stage";
import styles from "./inspector.module.css";

const defaults: Settings = {
  connectivity: "4",
  grouping: "same_colour",
  inputBackground: "border",
  outputBackground: "border",
};

function BackgroundSelect({ label, value, onChange }: {
  label: string; value: Background; onChange: (value: Background) => void;
}) {
  return (
    <label>{label}
      <select aria-label={label} value={value} onChange={(event) => onChange(event.target.value as Background)}>
        <option value="border">Border mode</option>
        <option value="whole">Whole-grid mode</option>
        <option value="none">No background</option>
        {Array.from({ length: 10 }, (_, colour) => <option key={colour} value={colour}>Colour {colour}</option>)}
      </select>
    </label>
  );
}

function InspectorTask({ task }: { task: TaskDetail }) {
  const [entry, setEntry] = useState("demo:0");
  const [settings, setSettings] = useState(defaults);
  const [kind, rawIndex] = entry.split(":");
  const index = Number(rawIndex);
  const demonstration = kind === "demo" ? task.demonstrations[index] : null;

  function update<K extends keyof Settings>(name: K, value: Settings[K]) {
    setSettings((prior) => ({ ...prior, [name]: value }));
  }

  return (
    <>
      <div className={styles.controls}>
        <div className={styles.taskControl}>
          <span>Task</span>
          <Link href={`/explorer?task=${task.id}`} className={styles.mono}>
            {task.id} <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
        </div>
        <label>Grid entry
          <select aria-label="Grid entry" value={entry} onChange={(event) => setEntry(event.target.value)}>
            <optgroup label="Demonstrations">
              {task.demonstrations.map((_, i) => <option key={i} value={`demo:${i}`}>Demonstration {i + 1}</option>)}
            </optgroup>
            <optgroup label="Test inputs">
              {task.test_inputs.map((_, i) => <option key={i} value={`test:${i}`}>Test input {i + 1}</option>)}
            </optgroup>
          </select>
        </label>
        <BackgroundSelect label="Input background" value={settings.inputBackground}
          onChange={(value) => update("inputBackground", value)} />
        {demonstration && (
          <BackgroundSelect label="Output background" value={settings.outputBackground}
            onChange={(value) => update("outputBackground", value)} />
        )}
        <label>Connectivity
          <select aria-label="Connectivity" value={settings.connectivity}
            onChange={(event) => update("connectivity", event.target.value as Settings["connectivity"])}>
            <option value="4">4-connected</option>
            <option value="8">8-connected</option>
          </select>
        </label>
        <label>Grouping
          <select aria-label="Grouping" value={settings.grouping}
            onChange={(event) => update("grouping", event.target.value as Settings["grouping"])}>
            <option value="same_colour">By colour</option>
            <option value="foreground">All foreground</option>
          </select>
        </label>
      </div>
      <InspectionStage key={[entry, ...Object.values(settings)].join(":")}
        taskId={task.id} index={index} settings={settings}
        input={demonstration?.input ?? task.test_inputs[index]} output={demonstration?.output} />
    </>
  );
}

function InspectorContent() {
  const params = useSearchParams();
  const requested = params.get("task")?.trim().toLowerCase();
  const catalog = useQuery({
    queryKey: ["inspector", "default-task"],
    queryFn: requested ? skipToken : ({ signal }) => fetchTasks({
      q: "", page: 1, minDemonstrations: null, testInputs: "",
    }, signal),
  });
  const id = requested || catalog.data?.items[0]?.id;
  const task = useQuery({
    queryKey: ["development", "task", id],
    queryFn: id ? ({ signal }) => fetchTask(id, signal) : skipToken,
  });

  useEffect(() => {
    if (!requested && id && !new URLSearchParams(window.location.search).get("task")?.trim()) {
      const url = new URL(window.location.href);
      url.searchParams.set("task", id);
      window.history.replaceState(null, "", url);
    }
  }, [id, requested]);

  if (catalog.isError && !requested) return <InspectorError error={catalog.error} retry={() => void catalog.refetch()} />;
  if (task.isError) return <InspectorError error={task.error} retry={() => void task.refetch()} />;
  if (!task.data) return <p className={styles.state} role="status">Loading puzzle…</p>;
  return <InspectorTask key={task.data.id} task={task.data} />;
}

export function Inspector() {
  const [client] = useState(() => new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000, gcTime: 60_000, refetchOnWindowFocus: false } },
  }));
  return <QueryClientProvider client={client}><InspectorContent /></QueryClientProvider>;
}
