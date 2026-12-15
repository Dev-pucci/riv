import { api, when } from "../api";
import { Badge, Card, Empty, ErrorBox, Loading, Notice, PageHeader, statusTone, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";

type Model = { id: number; name: string; version: string; architecture: string | null; status: string; spec_version: string | null; dataset_version: string | null; created_at: string; notes: string | null };

export default function Models() {
  const { data, error, loading } = useLoad(() => api.get<Model[]>("/api/models"));
  return (
    <>
      <PageHeader title="AI Models" subtitle="Versioned registry of RoadAnnotator AI's own models, with promotion and rollback." />
      <div className="mb-4"><Notice tone="amber" title="Not built yet">The AI engine is Phase 5 and needs the modality decision and a labelled dataset first. This registry is real and empty: nothing is simulated, and no accuracy figures exist.</Notice></div>
      <Card title="Registered versions">
        {loading ? <Loading /> : error ? <ErrorBox error={error} /> : !data?.length ? <Empty>No model has been registered.</Empty> : (
          <Table head={["Name", "Version", "Status", "Architecture", "Spec", "Dataset", "Created"]}>
            {data.map((m) => (
              <tr key={m.id}><Td className="font-medium">{m.name}</Td><Td>{m.version}</Td><Td><Badge tone={statusTone(m.status)}>{m.status}</Badge></Td><Td>{m.architecture ?? "—"}</Td><Td>{m.spec_version ?? "—"}</Td><Td>{m.dataset_version ?? "—"}</Td><Td>{when(m.created_at)}</Td></tr>
            ))}
          </Table>
        )}
      </Card>
    </>
  );
}
