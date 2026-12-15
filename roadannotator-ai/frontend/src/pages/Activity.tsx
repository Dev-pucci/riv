import { useEffect, useState } from "react";
import { api, when } from "../api";
import { useAuth } from "../auth";
import { Badge, Button, Card, Empty, ErrorBox, Loading, PageHeader, statusTone, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";
import type { Job } from "../types";

type Audit = { id: number; ts: string; actor: string | null; action: string; target: string | null; detail: any; ok: boolean };

export function JobRow({ j, onCancel, canCancel }: { j: Job; onCancel: (id: string) => void; canCancel: boolean }) {
  const active = j.status === "queued" || j.status === "running";
  return (
    <tr>
      <Td className="font-medium">{j.type}</Td>
      <Td><Badge tone={statusTone(j.status)}>{j.status}</Badge></Td>
      <Td className="min-w-[8rem]">
        <div className="h-2 w-full rounded bg-slate-200" role="progressbar" aria-valuenow={Math.round(j.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div className="h-2 rounded bg-indigo-600" style={{ width: `${Math.round(j.progress * 100)}%` }} />
        </div>
      </Td>
      <Td className="text-slate-600">{j.error ?? j.message ?? ""}</Td>
      <Td>{when(j.created_at)}</Td>
      <Td>{active && canCancel && <Button variant="secondary" onClick={() => onCancel(j.id)}>Cancel</Button>}</Td>
    </tr>
  );
}

export default function Activity() {
  const { can } = useAuth();
  const [tab, setTab] = useState<"jobs" | "audit">("jobs");
  const jobs = useLoad(() => api.get<Job[]>("/api/jobs"));
  const audit = useLoad(() => api.get<Audit[]>("/api/audit?limit=200"), [tab]);
  const [error, setError] = useState<unknown>();

  const anyActive = jobs.data?.some((j) => j.status === "queued" || j.status === "running");
  useEffect(() => {
    if (!anyActive) return;
    const t = setInterval(jobs.reload, 1000);
    return () => clearInterval(t);
  }, [anyActive, jobs.reload]);

  const run = async () => { setError(undefined); try { await api.post("/api/jobs/selftest", { steps: 10, delay: 0.3 }); jobs.reload(); } catch (e) { setError(e); } };
  const cancel = async (id: string) => { setError(undefined); try { await api.post(`/api/jobs/${id}/cancel`); jobs.reload(); } catch (e) { setError(e); } };

  return (
    <>
      <PageHeader title="Jobs & Logs" subtitle="Background work runs outside the web request, with progress and cancellation. The audit log records important actions; secrets are never written to it.">
        {can("operator") && <Button variant="secondary" onClick={run}>Run diagnostic job</Button>}
      </PageHeader>
      <div className="mb-4 flex gap-2" role="tablist">
        {(["jobs", "audit"] as const).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)} className={`rounded-md px-3 py-1.5 text-sm font-medium ${tab === t ? "bg-indigo-600 text-white" : "bg-white text-slate-700 border border-slate-300"}`}>{t === "jobs" ? "Jobs" : "Audit log"}</button>
        ))}
      </div>
      <ErrorBox error={error} />
      {tab === "jobs" ? (
        <Card>
          {jobs.loading && !jobs.data ? <Loading /> : jobs.error ? <ErrorBox error={jobs.error} /> : !jobs.data?.length ? <Empty>No jobs yet. “Run diagnostic job” exercises the job system itself.</Empty> : (
            <Table head={["Type", "Status", "Progress", "Message", "Created", ""]}>
              {jobs.data.map((j) => <JobRow key={j.id} j={j} onCancel={cancel} canCancel={can("operator")} />)}
            </Table>
          )}
        </Card>
      ) : (
        <Card>
          {audit.loading ? <Loading /> : audit.error ? <ErrorBox error={audit.error} /> : !audit.data?.length ? <Empty>No events.</Empty> : (
            <Table head={["When", "Who", "Action", "Target", "Result"]}>
              {audit.data.map((e) => <tr key={e.id}><Td>{when(e.ts)}</Td><Td>{e.actor ?? "—"}</Td><Td className="font-medium">{e.action}</Td><Td>{e.target ?? ""}</Td><Td><Badge tone={e.ok ? "green" : "red"}>{e.ok ? "ok" : "failed"}</Badge></Td></tr>)}
            </Table>
          )}
        </Card>
      )}
    </>
  );
}
