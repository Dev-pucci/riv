import { ChangeEvent, useEffect, useRef, useState } from "react";
import { api, when } from "../api";
import { useAuth } from "../auth";
import { Badge, Button, Card, Empty, ErrorBox, Loading, Notice, PageHeader, statusTone, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";
import type { Job } from "../types";

type Summary = {
  id: number; name: string | null; sample_uuid: string | null; adapter: string; size_bytes: number; frames: number; cameras: number;
  ortho_images: number; findings: Record<string, number>; scene: Record<string, any>; created_by: string | null; created_at: string; duplicate?: boolean;
};
const SEV: Record<string, "red" | "amber" | "blue"> = { attention: "red", warning: "amber", info: "blue" };

export default function SensorData() {
  const { can } = useAuth();
  const list = useLoad(() => api.get<Summary[]>("/api/sensors/manifests"));
  const [selected, setSelected] = useState<number>();
  const [error, setError] = useState<unknown>();
  const [note, setNote] = useState<string>();
  const [busy, setBusy] = useState(false);

  useEffect(() => { if (selected === undefined && list.data?.length) setSelected(list.data[0].id); }, [list.data, selected]);

  async function onFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]; e.target.value = "";
    if (!f) return;
    setBusy(true); setError(undefined); setNote(undefined);
    try {
      const s = await api.upload<Summary>("/api/sensors/manifests", f);
      setNote(s.duplicate ? "This manifest was already uploaded." : "Manifest ingested. Temporary access links were removed before anything was stored.");
      list.reload(); setSelected(s.id);
    } catch (err) { setError(err); } finally { setBusy(false); }
  }

  return (
    <>
      <PageHeader title="Sensor Data" subtitle="Inspect Segments.ai 3D point cloud sequence manifests: LiDAR frames, reference cameras with calibration, ego poses, timestamps and ortho images. This page analyses structure; it does not display or edit annotations.">
        {can("operator") && (
          <label className={`cursor-pointer rounded-md px-3 py-1.5 text-sm font-medium ${busy ? "bg-slate-300" : "bg-indigo-600 text-white hover:bg-indigo-700"}`}>
            {busy ? "Reading…" : "Upload manifest (JSON)"}
            <input type="file" accept="application/json,.json,.txt" className="sr-only" onChange={onFile} disabled={busy} />
          </label>
        )}
      </PageHeader>
      <ErrorBox error={error} />
      {note && <div role="status" className="mb-4"><Notice>{note}</Notice></div>}
      <div className="mb-4"><Notice tone="amber" title="Handle manifests as sensitive">Exported manifests can contain temporary signed links that grant access to the raw data. They are detected and removed on upload; links are never stored, logged or shown. Do not share or commit the original file.</Notice></div>
      <Card title="Manifests">
        {list.loading && !list.data ? <Loading /> : !list.data?.length ? <Empty>No manifest uploaded yet.</Empty> : (
          <Table head={["Sequence", "Frames", "Cameras", "Ortho", "Findings", "Uploaded", ""]}>
            {list.data.map((m) => (
              <tr key={m.id} className={m.id === selected ? "bg-indigo-50" : ""}>
                <Td className="font-medium break-all">{m.name ?? "(unnamed)"}</Td><Td>{m.frames}</Td><Td>{m.cameras}</Td><Td>{m.ortho_images}</Td>
                <Td><div className="flex gap-1">{Object.entries(m.findings).map(([k, v]) => <Badge key={k} tone={SEV[k]}>{k} {v}</Badge>)}</div></Td>
                <Td>{when(m.created_at)}</Td><Td><Button variant="secondary" onClick={() => setSelected(m.id)}>Open</Button></Td>
              </tr>
            ))}
          </Table>
        )}
      </Card>
      {selected !== undefined && <Detail id={selected} />}
    </>
  );
}

function Detail({ id }: { id: number }) {
  const { can } = useAuth();
  const d = useLoad(() => api.get<{ report: any } & Summary>(`/api/sensors/manifests/${id}`), [id]);
  if (d.loading) return <Loading />;
  if (d.error || !d.data) return <ErrorBox error={d.error} />;
  const r = d.data.report;
  const t = r.timing;
  return (
    <div className="mt-4 space-y-4">
      <Card title="Summary">
        <dl className="grid grid-cols-2 gap-y-2 text-sm sm:grid-cols-4">
          <dt className="text-slate-500">Format</dt><dd className="break-all">{r.format}</dd>
          <dt className="text-slate-500">Frames</dt><dd>{r.counts.frames} ({r.counts.with_ego_pose} with ego pose)</dd>
          <dt className="text-slate-500">Camera images</dt><dd>{r.counts.camera_images} from {r.counts.cameras} cameras</dd>
          <dt className="text-slate-500">Ortho images</dt><dd>{r.counts.ortho_images}</dd>
          <dt className="text-slate-500">Timestamps</dt><dd>{t.unit?.unit ?? "unknown"} ({t.unit?.confidence}){t.usable ? `, ${t.span_s} s, median ${t.median_fps} fps` : ""}</dd>
          <dt className="text-slate-500">Ego path</dt><dd>{r.ego ? `${r.ego.path_length_m} m${r.ego.mean_speed_mps ? `, ~${r.ego.mean_speed_mps} m/s` : ""}` : "n/a"}</dd>
          <dt className="text-slate-500">Point cloud types</dt><dd>{Object.entries(r.assets.pcd_types).map(([k, v]) => `${k} ×${v}`).join(", ")}</dd>
          <dt className="text-slate-500">Scene</dt><dd>{[r.scene.scenery, r.scene.mcap_weather, r.scene.time_of_the_day, r.scene.project_type].filter(Boolean).join(" · ") || "—"}</dd>
        </dl>
      </Card>

      <Card title="Findings">
        {r.findings.length === 0 ? <Empty>Nothing notable.</Empty> : (
          <ul className="space-y-3">
            {r.findings.map((f: any) => (
              <li key={f.id} className="text-sm"><Badge tone={SEV[f.severity]}>{f.severity}</Badge> <span className="font-medium">{f.title}</span><p className="mt-1 text-slate-600">{f.detail}</p></li>
            ))}
          </ul>
        )}
      </Card>

      <Card title="Cameras and calibration">
        <Table head={["Camera", "Grid", "Focal (px)", "HFOV", "Image size*", "Looks toward (ego x,y,z)", "Distortion", "Calibration"]}>
          {r.cameras.map((c: any) => {
            const dg = c.distortion_diagnosis;
            return (
              <tr key={c.name}>
                <Td className="font-medium break-all">{c.name}</Td><Td>{c.row == null || c.col == null ? "—" : `${c.row},${c.col}`}</Td><Td>{c.fx ?? "—"}</Td><Td>{c.hfov_deg ? `${c.hfov_deg}°` : "—"}</Td>
                <Td>{c.image_size_inferred ? c.image_size_inferred.join("×") : "—"}</Td>
                <Td className="font-mono text-xs">{c.look_direction_ego ? c.look_direction_ego.join(", ") : "—"}</Td>
                <Td>{c.distortion_model ?? "none"}{dg && <div className="mt-1"><Badge tone={dg.status === "single_reading" ? "green" : "amber"}>{dg.status.replace(/_/g, " ")}</Badge>{dg.interpretation_difference_px && <p className="text-xs text-slate-500">readings differ ~{dg.interpretation_difference_px.corner} px at the corner</p>}{dg.suggested_interpretation && <p className="text-xs text-slate-500">suggested: {dg.suggested_interpretation} (unverified)</p>}</div>}</Td>
                <Td><Badge tone={c.calibration_constant ? "green" : "amber"}>{c.calibration_constant ? "constant" : "varies"}</Badge></Td>
              </tr>
            );
          })}
        </Table>
        <p className="mt-2 text-xs text-slate-500">*Inferred as twice the principal point; confirm with asset inspection below. Distortion readings are unverified until LiDAR points are projected onto real images.</p>
      </Card>

      {t.usable && (
        <Card title="Frame spacing">
          <Table head={["Frames", "Spacing"]}>
            {t.regimes.map((g: any) => <tr key={g.start_frame}><Td>{g.start_frame} to {g.end_frame} ({g.count} step{g.count > 1 ? "s" : ""})</Td><Td>{g.delta_ms} ms</Td></tr>)}
          </Table>
          {r.labelled_window && <p className="mt-2 text-sm text-slate-600">Named window {r.labelled_window.labelled_window_s.join("–")} s contains {r.labelled_window.frames_in_window} frames (hypothesis; confirm with the annotation instructions).</p>}
        </Card>
      )}

      {r.ortho.length > 0 && (
        <Card title="Ortho images and height maps">
          <Table head={["Tile", "Size (m)", "World x range", "World y range", "Ego frames inside", "Height map"]}>
            {r.ortho.map((o: any) => <tr key={o.index}><Td>{o.index}</Td><Td>{o.size_m.join(" × ")}</Td><Td>{o.x_range.join(" … ")}</Td><Td>{o.y_range.join(" … ")}</Td><Td>{o.frames_with_ego_inside ?? "—"}</Td><Td>{o.height_map ? `rgb16, offset ${o.height_map.offset}, scale ${o.height_map.scale}` : "none"}</Td></tr>)}
          </Table>
        </Card>
      )}

      <Frames id={id} total={r.counts.frames} />
      {can("operator") && <Inspect id={id} frames={r.counts.frames} />}
    </div>
  );
}

function Frames({ id, total }: { id: number; total: number }) {
  const [rows, setRows] = useState<any[]>([]);
  const [error, setError] = useState<unknown>();
  const load = async (offset: number) => {
    try { const r = await api.get<{ frames: any[] }>(`/api/sensors/manifests/${id}/frames?offset=${offset}&limit=25`); setRows((x) => (offset === 0 ? r.frames : [...x, ...r.frames])); }
    catch (e) { setError(e); }
  };
  useEffect(() => { setRows([]); load(0); /* eslint-disable-next-line */ }, [id]);
  return (
    <Card title={`Frames (${rows.length} of ${total} shown)`}>
      <ErrorBox error={error} />
      <Table head={["#", "Name", "Timestamp", "Δ ms", "Ego position (x, y, z)", "Point cloud", "Cameras"]}>
        {rows.map((f) => <tr key={f.index}><Td>{f.index}</Td><Td className="break-all text-xs">{f.name ?? "—"}</Td><Td className="font-mono text-xs">{f.timestamp}</Td><Td>{f.delta_ms ?? "—"}</Td><Td className="font-mono text-xs">{f.ego ? f.ego.position.join(", ") : "—"}</Td><Td>{f.pcd.extension}</Td><Td>{f.cameras.length}</Td></tr>)}
      </Table>
      {rows.length < total && <div className="mt-3"><Button variant="secondary" onClick={() => load(rows.length)}>Show more</Button></div>}
    </Card>
  );
}

function Inspect({ id, frames }: { id: number; frames: number }) {
  const [idx, setIdx] = useState("0");
  const [ortho, setOrtho] = useState(true);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<unknown>();
  const timer = useRef<number>();
  useEffect(() => () => window.clearInterval(timer.current), []);

  async function run() {
    setError(undefined); setJob(null);
    try {
      const indices = idx.split(",").map((s) => Number(s.trim())).filter((n) => Number.isInteger(n));
      const { id: jobId } = await api.post<{ id: string }>(`/api/sensors/manifests/${id}/inspect-assets`, { frame_indices: indices, include_ortho: ortho });
      window.clearInterval(timer.current);
      timer.current = window.setInterval(async () => {
        const j = await api.get<Job>(`/api/jobs/${jobId}`);
        setJob(j);
        if (!["queued", "running"].includes(j.status)) window.clearInterval(timer.current);
      }, 800);
    } catch (e) { setError(e); }
  }
  const res = job?.result;
  return (
    <Card title="Asset inspection (needs Segments.ai access)">
      <p className="mb-3 text-sm text-slate-600">Requests fresh temporary links from Segments.ai, then checks a few files with small, bounded downloads: point cloud header and bounds, real camera image sizes, ortho image and height-map statistics. Nothing is stored and no links are shown.</p>
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-sm font-medium">Frame numbers (up to 3, 0–{frames - 1})<input className="mt-1 block w-40 rounded-md border border-slate-300 px-2 py-1 font-normal" value={idx} onChange={(e) => setIdx(e.target.value)} /></label>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={ortho} onChange={(e) => setOrtho(e.target.checked)} /> include ortho images and height maps</label>
        <Button onClick={run} disabled={job?.status === "running" || job?.status === "queued"}>Inspect assets</Button>
      </div>
      <div className="mt-3"><ErrorBox error={error} /></div>
      {job && (
        <div className="mt-4 text-sm">
          <Badge tone={statusTone(job.status)}>{job.status}</Badge> {job.message} {job.error && <span className="text-red-700">{job.error}</span>}
          {res && (
            <div className="mt-3 space-y-3">
              {Object.entries(res.frames as Record<string, any>).map(([fi, f]) => (
                <div key={fi} className="rounded-md border border-slate-200 p-3">
                  <p className="font-medium">Frame {fi}</p>
                  {f.pcd ? <p>Point cloud: {f.pcd.points.toLocaleString()} points, fields {f.pcd.fields.join(", ")}{f.pcd.bounds ? `, x ${f.pcd.bounds.x.join("…")} m, max range ${f.pcd.max_range_m} m` : ""}{f.pcd.xyz_are_float32 === false ? " (xyz are not float32)" : ""}</p> : <p className="text-slate-500">Point cloud not checked.</p>}
                  <ul className="mt-1 list-disc pl-5">{Object.entries(f.cameras as Record<string, any>).map(([n, c]) => <li key={n}>{n}: {c ? `${c.size.join("×")} ${c.format}${c.matches_inferred_size_within_1pct === false ? " (differs from the size inferred from calibration)" : ""}` : "not checked"}</li>)}</ul>
                </div>
              ))}
              {res.ortho.map((o: any) => <p key={o.index}>Ortho {o.index}: image {o.ortho_image ? o.ortho_image.size.join("×") : "not checked"}; height map {o.height_map ? `${o.height_map.shape.join("×")}, z ${o.height_map.z_min}…${o.height_map.z_max} m, measured ${Math.round(o.height_map.measured_fraction * 100)}%` : "not checked"}</p>)}
              {res.errors.length > 0 && <Notice tone="amber" title="Some assets could not be checked"><ul className="list-disc pl-5">{res.errors.map((e: any, i: number) => <li key={i}><code>{e.asset}</code>: {e.message}</li>)}</ul></Notice>}
            </div>
          )}
        </div>
      )}
    </Card>
  );
}
