import { api, when } from "../api";
import { Badge, Card, Empty, ErrorBox, Loading, Notice, PageHeader, statusTone, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";

type Row = { id: number; dataset: string; sample_uuid: string; frame_id: string | null; labelset: string; model_version: string | null; spec_version: string | null; status: string; dry_run: boolean; error: string | null; created_at: string };

export default function Sync() {
  const { data, error, loading } = useLoad(() => api.get<Row[]>("/api/sync-history"));
  return (
    <>
      <PageHeader title="Synchronisation History" subtitle="Every pre-label upload and every retrieval of reviewed labels, with model and specification versions." />
      <div className="mb-4"><Notice tone="amber" title="Nothing has been uploaded">Uploading is Phase 7. This table reads the real history table, which is empty.</Notice></div>
      <Card>
        {loading ? <Loading /> : error ? <ErrorBox error={error} /> : !data?.length ? <Empty>No uploads or synchronisations yet.</Empty> : (
          <Table head={["When", "Dataset", "Sample", "Frame", "Labelset", "Model", "Spec", "Status", "Error"]}>
            {data.map((r) => (
              <tr key={r.id}><Td>{when(r.created_at)}</Td><Td>{r.dataset}</Td><Td className="font-mono text-xs">{r.sample_uuid}</Td><Td>{r.frame_id ?? "—"}</Td><Td>{r.labelset}</Td><Td>{r.model_version ?? "—"}</Td><Td>{r.spec_version ?? "—"}</Td><Td><Badge tone={statusTone(r.status)}>{r.dry_run ? "dry run: " : ""}{r.status}</Badge></Td><Td>{r.error ?? ""}</Td></tr>
            ))}
          </Table>
        )}
      </Card>
    </>
  );
}
