import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Badge, Button, Card, Empty, ErrorBox, Loading, Notice, PageHeader, statusTone, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";
import type { Compat, DatasetDetails, Job } from "../types";

type DatasetRow = { identifier: string; name: string | null; task_type: string | null; samples_count: number | null };
type Inspect = { dataset: DatasetDetails; compatibility: Compat };

export default function Segments() {
  const { can } = useAuth();
  const status = useLoad(() => api.get<{ api_key_configured: boolean; selected_dataset: string | null }>("/api/segments/status"));
  const [key, setKey] = useState("");
  const [error, setError] = useState<unknown>();
  const [note, setNote] = useState<string>();
  const [datasets, setDatasets] = useState<DatasetRow[] | null>(null);
  const [insp, setInsp] = useState<Inspect | null>(null);
  const [scan, setScan] = useState<Job | null>(null);
  const [busy, setBusy] = useState<string>();
  const timer = useRef<number>();
  useEffect(() => () => window.clearInterval(timer.current), []);

  async function act(name: string, fn: () => Promise<void>) {
    setBusy(name); setError(undefined); setNote(undefined);
    try { await fn(); } catch (e) { setError(e); } finally { setBusy(undefined); }
  }

  const saveKey = () => act("key", async () => { await api.put("/api/segments/key", { api_key: key }); setKey(""); setNote("API key stored encrypted on the server. It is never shown again."); status.reload(); });
  const removeKey = () => act("key", async () => { await api.del("/api/segments/key"); setNote("API key removed."); status.reload(); });
  const test = () => act("test", async () => { const r = await api.post<{ username: string }>("/api/segments/test"); setNote(`Connected to Segments.ai as “${r.username}”.`); });
  const load = () => act("datasets", async () => setDatasets(await api.get<DatasetRow[]>("/api/segments/datasets")));
  const inspect = (id: string) => act("inspect", async () => { setScan(null); setInsp(await api.get<Inspect>(`/api/segments/dataset?identifier=${encodeURIComponent(id)}`)); });
  const select = (id: string) => act("select", async () => { await api.put("/api/segments/selected-dataset", { identifier: id }); setNote(`Selected dataset: ${id}`); status.reload(); });
  const mapTo = (cls: string, categoryId: number | null) => act("map", async () => {
    await api.put("/api/segments/mappings", { identifier: insp!.dataset.identifier, spec_class_id: cls, category_id: categoryId });
    setInsp(await api.get<Inspect>(`/api/segments/dataset?identifier=${encodeURIComponent(insp!.dataset.identifier)}`));
  });
  const runScan = (id: string) => act("scan", async () => {
    const { id: jobId } = await api.post<{ id: string }>("/api/segments/scan", { identifier: id });
    window.clearInterval(timer.current);
    timer.current = window.setInterval(async () => {
      const j = await api.get<Job>(`/api/jobs/${jobId}`);
      setScan(j);
      if (!["queued", "running"].includes(j.status)) window.clearInterval(timer.current);
    }, 700);
  });

  const configured = status.data?.api_key_configured;
  const c = insp?.compatibility;
  return (
    <>
      <PageHeader title="Segments.ai" subtitle="Connection, dataset inspection and class mapping. This page only reads from Segments.ai; nothing is written to your account." />
      <ErrorBox error={error} />
      {note && <div role="status" className="mb-4"><Notice>{note}</Notice></div>}

      <div className="mt-4 space-y-4">
        <Card title="1. API key" actions={status.data && <Badge tone={configured ? "green" : "amber"}>{configured ? "stored" : "not set"}</Badge>}>
          {status.loading ? <Loading /> : (
            <div className="space-y-3">
              {can("admin") ? (
                <div className="flex flex-wrap gap-2">
                  <input type="password" autoComplete="off" aria-label="Segments.ai API key" placeholder="Paste API key" className="min-w-0 flex-1 rounded-md border border-slate-300 px-3 py-2 text-sm" value={key} onChange={(e) => setKey(e.target.value)} />
                  <Button onClick={saveKey} disabled={key.trim().length < 10 || busy === "key"}>Save key</Button>
                  {configured && <Button variant="danger" onClick={removeKey} disabled={busy === "key"}>Remove</Button>}
                </div>
              ) : <p className="text-sm text-slate-600">Only administrators can change the API key.</p>}
              <p className="text-xs text-slate-500">The key is sent once to the server, stored encrypted, and never returned to the browser.</p>
              {can("operator") && <Button variant="secondary" onClick={test} disabled={!configured || busy === "test"}>Test connection</Button>}
            </div>
          )}
        </Card>

        <Card title="2. Datasets" actions={can("operator") && <Button variant="secondary" onClick={load} disabled={!configured || busy === "datasets"}>Load datasets</Button>}>
          <p className="mb-2 text-sm text-slate-600">Selected: <span className="font-medium">{status.data?.selected_dataset ?? "none"}</span></p>
          {datasets === null ? <Empty>Load your datasets to choose one.</Empty> : datasets.length === 0 ? <Empty>This account has no accessible datasets.</Empty> : (
            <Table head={["Dataset", "Task type", "Samples", ""]}>
              {datasets.map((d) => (
                <tr key={d.identifier}><Td className="font-medium">{d.identifier}</Td><Td>{d.task_type ?? "unknown"}</Td><Td>{d.samples_count ?? "—"}</Td>
                  <Td><div className="flex gap-2"><Button variant="secondary" onClick={() => inspect(d.identifier)} disabled={busy === "inspect"}>Inspect</Button>{can("operator") && <Button variant="secondary" onClick={() => select(d.identifier)}>Select</Button>}</div></Td></tr>
              ))}
            </Table>
          )}
        </Card>

        {insp && c && (
          <>
            <Card title={`3. ${insp.dataset.identifier}`} actions={can("operator") && <Button variant="secondary" onClick={() => runScan(insp.dataset.identifier)} disabled={busy === "scan"}>Scan label statuses</Button>}>
              <dl className="grid grid-cols-2 gap-y-1 text-sm sm:grid-cols-4">
                <dt className="text-slate-500">Task type</dt><dd className="font-medium">{insp.dataset.task_type ?? "unknown"}</dd>
                <dt className="text-slate-500">Samples</dt><dd>{insp.dataset.samples_count ?? "—"}</dd>
                <dt className="text-slate-500">Object linking</dt><dd>{insp.dataset.enable_object_linking === true ? "enabled" : insp.dataset.enable_object_linking === false ? "disabled" : "unknown"}</dd>
                <dt className="text-slate-500">Labelsets</dt><dd>{insp.dataset.labelsets.map((l) => l.name).join(", ") || "—"}</dd>
              </dl>
              <p className="mt-2 text-sm text-slate-600">{insp.dataset.categories.length} categories: {insp.dataset.categories.map((x) => x.name).join(", ") || "none"}</p>
              {scan && (
                <div className="mt-3 rounded-md bg-slate-50 p-3 text-sm">
                  <Badge tone={statusTone(scan.status)}>{scan.status}</Badge> {scan.message}
                  {scan.error && <p className="mt-1 text-red-700">{scan.error}</p>}
                  {scan.result && (<>
                    <p className="mt-2">Scanned {scan.result.samples_scanned} samples{scan.result.truncated ? " (truncated)" : ""}.</p>
                    <div className="mt-1 flex flex-wrap gap-2">{Object.entries(scan.result.label_status_counts as Record<string, number>).map(([k, v]) => <Badge key={k}>{k}: {v}</Badge>)}</div>
                    <p className="mt-2 text-xs text-slate-500">Metadata keys seen: {Object.keys(scan.result.metadata_keys).join(", ") || "none"}. Only counts are kept; no sample contents or URLs.</p>
                  </>)}
                </div>
              )}
            </Card>

            <Card title={`4. Compatibility with specification ${c.spec_version}`} actions={<Badge tone={statusTone(c.spec_status)}>{c.spec_status}</Badge>}>
              <div className="mb-3 flex flex-wrap gap-2">
                {Object.entries(c.counts).map(([k, v]) => <Badge key={k} tone={statusTone(k)}>{k.replace(/_/g, " ")}: {v}</Badge>)}
                <Badge tone={c.upload_ready ? "green" : "red"}>{c.upload_ready ? "upload-ready" : "not upload-ready"}</Badge>
              </div>
              {c.blockers.length > 0 && <div className="mb-3"><Notice tone="amber" title="Blockers"><ul className="list-disc pl-5">{c.blockers.map((b) => <li key={b}>{b}</li>)}</ul></Notice></div>}
              {c.warnings.length > 0 && <div className="mb-3"><Notice title="Warnings"><ul className="list-disc pl-5">{c.warnings.map((b) => <li key={b}>{b}</li>)}</ul></Notice></div>}
              <Table head={["Class", "Geometry", "Support", "Category mapping"]}>
                {c.classes.map((k) => (
                  <tr key={k.id}>
                    <Td className="font-medium">{k.id}</Td><Td>{k.geometry}</Td>
                    <Td><Badge tone={statusTone(k.support)}>{k.support.replace(/_/g, " ")}</Badge>{k.reason && <p className="mt-1 max-w-xs text-xs text-slate-500">{k.reason}</p>}</Td>
                    <Td>
                      {k.support === "supported" ? (
                        <div className="flex flex-wrap items-center gap-2">
                          <select aria-label={`Category for ${k.id}`} className="rounded-md border border-slate-300 px-2 py-1 text-sm" disabled={!can("operator") || busy === "map"}
                            value={k.confirmed_category?.id ?? ""} onChange={(e) => mapTo(k.id, e.target.value === "" ? null : Number(e.target.value))}>
                            <option value="">not mapped</option>
                            {insp.dataset.categories.map((cat) => <option key={cat.id} value={cat.id}>{cat.name}</option>)}
                          </select>
                          {!k.confirmed_category && k.suggested_category && can("operator") && <Button variant="secondary" onClick={() => mapTo(k.id, k.suggested_category!.id)}>Use “{k.suggested_category.name}”</Button>}
                        </div>
                      ) : <span className="text-slate-400">—</span>}
                    </Td>
                  </tr>
                ))}
              </Table>
              {c.unmapped_categories.length > 0 && <p className="mt-3 text-sm text-slate-600">Dataset categories with no matching class: {c.unmapped_categories.map((x) => x.name).join(", ")}</p>}
            </Card>
          </>
        )}
      </div>
    </>
  );
}
