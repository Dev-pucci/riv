import { Link } from "react-router-dom";
import { api, when } from "../api";
import { Badge, Card, Empty, ErrorBox, Loading, Notice, PageHeader, statusTone } from "../components/ui";
import { useLoad } from "../hooks";

type Status = {
  version: string;
  segments: { api_key_configured: boolean; selected_dataset: string | null };
  spec: { active_version: string | null; latest_version: string | null; latest_status: string | null };
  model: { active: { name: string; version: string } | null; registered_count: number };
  jobs: Record<string, number>;
  sensors: { manifest_count: number; latest: { name: string; frames: number; cameras: number; format: string } | null };
  recent_errors: { source: string; type: string; message: string | null; at: string }[];
  phase_notes: string;
};

export default function Dashboard() {
  const { data: s, error, loading } = useLoad(() => api.get<Status>("/api/system/status"));
  if (loading) return <Loading />;
  if (error || !s) return <ErrorBox error={error} />;
  const jobTotal = Object.values(s.jobs).reduce((a, b) => a + b, 0);
  return (
    <>
      <PageHeader title="Dashboard" subtitle={`RoadAnnotator AI v${s.version}. Segments.ai stays the place where annotations are reviewed and corrected.`} />
      <div className="mb-4"><Notice tone="amber" title="Build status">{s.phase_notes}</Notice></div>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-5">
        <Card title="Segments.ai" actions={<Link className="text-sm text-indigo-700 hover:underline" to="/segments">Manage</Link>}>
          <p><Badge tone={s.segments.api_key_configured ? "green" : "amber"}>{s.segments.api_key_configured ? "API key stored" : "No API key"}</Badge></p>
          <p className="mt-2 text-sm text-slate-600">Dataset: <span className="font-medium text-slate-900">{s.segments.selected_dataset ?? "none selected"}</span></p>
          <p className="mt-1 text-xs text-slate-500">A stored key has not necessarily been tested. Use “Test connection”.</p>
        </Card>
        <Card title="Annotation specification" actions={<Link className="text-sm text-indigo-700 hover:underline" to="/spec">Review</Link>}>
          {s.spec.latest_version ? (
            <>
              <p><Badge tone={statusTone(s.spec.latest_status ?? "")}>{s.spec.latest_status}</Badge> <span className="text-sm font-medium">{s.spec.latest_version}</span></p>
              <p className="mt-2 text-sm text-slate-600">{s.spec.active_version ? `Active: ${s.spec.active_version}` : "No approved version yet: predictions cannot be generated or uploaded."}</p>
            </>
          ) : <p className="text-sm text-slate-600">No specification loaded.</p>}
        </Card>
        <Card title="Sensor data" actions={<Link className="text-sm text-indigo-700 hover:underline" to="/sensors">Inspect</Link>}>
          {s.sensors.latest ? (
            <>
              <p className="text-sm font-medium break-all">{s.sensors.latest.name}</p>
              <p className="mt-1 text-sm text-slate-600">{s.sensors.latest.frames} frames · {s.sensors.latest.cameras} cameras</p>
              <p className="mt-1 text-xs text-slate-500">{s.sensors.latest.format}; {s.sensors.manifest_count} manifest(s) loaded.</p>
            </>
          ) : <p className="text-sm text-slate-600">No manifest uploaded yet.</p>}
        </Card>
        <Card title="AI model" actions={<Link className="text-sm text-indigo-700 hover:underline" to="/models">Registry</Link>}>
          {s.model.active ? <p className="text-sm font-medium">{s.model.active.name} {s.model.active.version}</p>
            : <p className="text-sm text-slate-600">No model registered. The AI engine is not built yet.</p>}
          <p className="mt-2 text-xs text-slate-500">{s.model.registered_count} version(s) in the registry.</p>
        </Card>
        <Card title="Jobs" actions={<Link className="text-sm text-indigo-700 hover:underline" to="/activity">View</Link>}>
          {jobTotal === 0 ? <p className="text-sm text-slate-600">No jobs have run.</p> : (
            <div className="flex flex-wrap gap-2">{Object.entries(s.jobs).map(([k, v]) => <Badge key={k} tone={statusTone(k)}>{k}: {v}</Badge>)}</div>
          )}
        </Card>
      </div>
      <Card title="Recent errors" className="mt-4">
        {s.recent_errors.length === 0 ? <Empty>No recent errors.</Empty> : (
          <ul className="divide-y divide-slate-100 text-sm">
            {s.recent_errors.map((e, i) => (
              <li key={i} className="py-2"><Badge tone="red">{e.source}</Badge> <span className="font-medium">{e.type}</span> <span className="text-slate-600">{e.message}</span> <span className="text-xs text-slate-500">{when(e.at)}</span></li>
            ))}
          </ul>
        )}
      </Card>
    </>
  );
}
