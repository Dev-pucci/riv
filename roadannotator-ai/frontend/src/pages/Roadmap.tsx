import { Link } from "react-router-dom";
import { api } from "../api";
import { Badge, Card, ErrorBox, Loading, Notice, PageHeader } from "../components/ui";
import { useLoad } from "../hooks";

type Status = {
  segments: { api_key_configured: boolean; selected_dataset: string | null };
  spec: { active_version: string | null };
  model: { active: unknown };
};

function Readiness({ items }: { items: [string, boolean, string][] }) {
  return (
    <ul className="divide-y divide-slate-100 text-sm">
      {items.map(([label, ok, hint]) => (
        <li key={label} className="flex flex-wrap items-center justify-between gap-2 py-2">
          <span>{label}</span>
          <span className="flex items-center gap-2"><span className="text-xs text-slate-500">{hint}</span><Badge tone={ok ? "green" : "amber"}>{ok ? "ready" : "not ready"}</Badge></span>
        </li>
      ))}
    </ul>
  );
}

function usePrereqs() {
  const { data, error, loading } = useLoad(() => api.get<Status>("/api/system/status"));
  return { s: data, error, loading };
}

export function Training() {
  const { s, error, loading } = usePrereqs();
  return (
    <>
      <PageHeader title="Training Centre" subtitle="Reviewed annotations from Segments.ai become versioned training data; new models are evaluated and promoted only after approval." />
      <div className="mb-4"><Notice tone="amber" title="Not built yet (Phases 4, 5 and 8)">Training controls are intentionally absent: there is no dataset pipeline or model to train. The prerequisites below are read from the live system.</Notice></div>
      <Card title="Prerequisites">
        {loading ? <Loading /> : error || !s ? <ErrorBox error={error} /> : (
          <Readiness items={[
            ["Annotation specification approved", !!s.spec.active_version, s.spec.active_version ?? "approve it under Annotation Spec"],
            ["Segments.ai dataset selected", !!s.segments.selected_dataset, s.segments.selected_dataset ?? "choose one under Segments.ai"],
            ["Training-data pipeline (Phase 4)", false, "not implemented"],
            ["Model architecture chosen (modality decision)", false, "waiting for dataset inspection"],
          ]} />
        )}
      </Card>
      <p className="mt-4 text-sm text-slate-600">Planned flow: reviewed labels, validation against the approved specification, versioned dataset, training, evaluation on held-out data, your approval, promotion (with rollback kept). See <code>ARCHITECTURE.md</code>.</p>
    </>
  );
}

export function Processing() {
  const { s, error, loading } = usePrereqs();
  return (
    <>
      <PageHeader title="Annotation Processing" subtitle="Select samples, run the AI, validate predictions, preview and upload them to Segments.ai as pre-labels." />
      <div className="mb-4"><Notice tone="amber" title="Not built yet (Phases 5 to 7)">There is no inference engine yet, so nothing can be processed or uploaded. Uploads will be dry-run first, previewed, confirmed by you, and never overwrite existing human labels.</Notice></div>
      <Card title="Prerequisites">
        {loading ? <Loading /> : error || !s ? <ErrorBox error={error} /> : (
          <Readiness items={[
            ["Segments.ai API key stored", s.segments.api_key_configured, "Segments.ai page"],
            ["Dataset selected", !!s.segments.selected_dataset, s.segments.selected_dataset ?? ""],
            ["Specification approved", !!s.spec.active_version, s.spec.active_version ?? ""],
            ["Active model", !!s.model.active, "AI Models page"],
            ["Category mapping confirmed", false, "shown per dataset on the Segments.ai page"],
          ]} />
        )}
      </Card>
      <p className="mt-4 text-sm text-slate-600">Background jobs already run with progress and cancellation; see <Link className="text-indigo-700 underline" to="/activity">Jobs &amp; Logs</Link>.</p>
    </>
  );
}
