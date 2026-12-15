import { ChangeEvent, Fragment, useEffect, useState } from "react";
import { api, when } from "../api";
import { useAuth } from "../auth";
import { Badge, Button, Card, Empty, ErrorBox, Loading, Notice, PageHeader, statusTone, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";
import type { DocSummary, SpecSummary } from "../types";

type Full = SpecSummary & { content: any; resolutions: Record<string, { status: string; note: string }> | null; validation_problems: string[] };
type Decision = { status: "resolved" | "accepted_open" | ""; note: string };

export default function Spec() {
  const [tab, setTab] = useState<"spec" | "docs">("spec");
  const versions = useLoad(() => api.get<SpecSummary[]>("/api/spec/versions"));
  const [selected, setSelected] = useState<number>();
  useEffect(() => { if (selected === undefined && versions.data?.length) setSelected(versions.data[0].id); }, [versions.data, selected]);
  return (
    <>
      <PageHeader title="Annotation Specification" subtitle="The annotation document is the source of truth. It is kept as a versioned, machine-readable specification that you review and approve before anything is generated from it." />
      <div className="mb-4 flex gap-2" role="tablist">
        {([["spec", "Specification"], ["docs", "Documents"]] as const).map(([t, l]) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)} className={`rounded-md px-3 py-1.5 text-sm font-medium ${tab === t ? "bg-indigo-600 text-white" : "border border-slate-300 bg-white text-slate-700"}`}>{l}</button>
        ))}
      </div>
      {versions.loading && !versions.data ? <Loading /> : versions.error ? <ErrorBox error={versions.error} /> :
        tab === "spec" ? <SpecTab versions={versions.data ?? []} selected={selected} setSelected={setSelected} reload={versions.reload} />
                       : <DocsTab versions={versions.data ?? []} selected={selected} setSelected={setSelected} />}
    </>
  );
}

function VersionPicker({ versions, selected, setSelected }: { versions: SpecSummary[]; selected?: number; setSelected: (n: number) => void }) {
  return (
    <label className="text-sm font-medium">Version{" "}
      <select className="ml-1 rounded-md border border-slate-300 px-2 py-1 text-sm font-normal" value={selected ?? ""} onChange={(e) => setSelected(Number(e.target.value))}>
        {versions.map((v) => <option key={v.id} value={v.id}>{v.version} ({v.status})</option>)}
      </select>
    </label>
  );
}

function SpecTab({ versions, selected, setSelected, reload }: { versions: SpecSummary[]; selected?: number; setSelected: (n: number) => void; reload: () => void }) {
  const { can } = useAuth();
  const full = useLoad(() => (selected ? api.get<Full>(`/api/spec/versions/${selected}`) : Promise.resolve(undefined)), [selected]);
  const [sub, setSub] = useState<"overview" | "classes" | "ambiguities" | "rules">("overview");
  const [decisions, setDecisions] = useState<Record<string, Decision>>({});
  const [error, setError] = useState<unknown>();
  const [note, setNote] = useState<string>();
  const [open, setOpen] = useState<string>();

  const v = full.data;
  const amb: { id: string; text: string }[] = v?.content?.ambiguities ?? [];
  const decided = amb.every((a) => decisions[a.id]?.status && (decisions[a.id].status !== "resolved" || decisions[a.id].note.trim().length >= 3));

  async function approve() {
    setError(undefined);
    try {
      const res: Record<string, { status: string; note: string }> = {};
      for (const a of amb) res[a.id] = { status: decisions[a.id].status, note: decisions[a.id].note };
      await api.post(`/api/spec/versions/${v!.id}/approve`, { resolutions: res });
      setNote(`Specification ${v!.version} approved.`); setDecisions({}); full.reload(); reload();
    } catch (e) { setError(e); }
  }
  async function onFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]; e.target.value = "";
    if (!f) return;
    setError(undefined); setNote(undefined);
    try {
      const content = JSON.parse(await f.text());
      const created = await api.post<SpecSummary>("/api/spec/versions", { content, note: `Uploaded from ${f.name}` });
      setNote(`Created draft ${created.version}.`); reload(); setSelected(created.id);
    } catch (err) { setError(err instanceof SyntaxError ? new Error("That file is not valid JSON.") : err); }
  }

  return (
    <div className="space-y-4">
      <ErrorBox error={error} />
      {note && <div role="status"><Notice>{note}</Notice></div>}
      <Card title="Version" actions={<>
        <VersionPicker versions={versions} selected={selected} setSelected={setSelected} />
        {can("admin") && <label className="cursor-pointer rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium hover:bg-slate-50">Upload new version (JSON)<input type="file" accept="application/json,.json" className="sr-only" onChange={onFile} /></label>}
      </>}>
        {full.loading && !v ? <Loading /> : !v ? <Empty>No specification versions.</Empty> : (
          <>
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <Badge tone={statusTone(v.status)}>{v.status}</Badge><span className="font-medium">{v.version}</span>
              <span className="text-slate-500">{v.class_count} classes · {v.ambiguity_count} open questions</span>
            </div>
            {v.status === "draft" && <div className="mt-3"><Notice tone="amber" title="Draft: not approved">Nothing may be generated or uploaded from a draft. Review the classes and answer every open question, then approve.</Notice></div>}
            <div className="mt-4 flex flex-wrap gap-2" role="tablist">
              {(["overview", "classes", "ambiguities", "rules"] as const).map((t) => (
                <button key={t} role="tab" aria-selected={sub === t} onClick={() => setSub(t)} className={`rounded-md px-3 py-1 text-sm ${sub === t ? "bg-slate-800 text-white" : "bg-slate-100 text-slate-700"}`}>{({ overview: "Overview", classes: "Classes", ambiguities: "Open questions", rules: "Batch rules & links" })[t]}</button>
              ))}
            </div>

            {sub === "overview" && (
              <dl className="mt-4 grid grid-cols-1 gap-y-2 text-sm sm:grid-cols-[10rem_1fr]">
                <dt className="text-slate-500">Source</dt><dd>{v.content.source?.document ?? "—"}</dd>
                <dt className="text-slate-500">Authority</dt><dd>{v.content.source?.authority_note ?? "—"}</dd>
                <dt className="text-slate-500">Not supplied</dt><dd>{(v.content.source?.not_supplied ?? []).join("; ") || "—"}</dd>
                <dt className="text-slate-500">Geometry space</dt><dd>{v.content.global?.geometry_space ?? "—"} · tolerance {v.content.global?.geometry_tolerance_m} m</dd>
                <dt className="text-slate-500">SHA-256</dt><dd className="break-all font-mono text-xs">{v.sha256}</dd>
                <dt className="text-slate-500">Created</dt><dd>{when(v.created_at)} by {v.created_by ?? "—"}</dd>
                {v.approved_at && <><dt className="text-slate-500">Approved</dt><dd>{when(v.approved_at)} by {v.approved_by}</dd></>}
                <dt className="text-slate-500">Validation</dt>
                <dd>{v.validation_problems.length === 0 ? <Badge tone="green">valid</Badge> : <ul className="list-disc pl-5 text-red-700">{v.validation_problems.map((p) => <li key={p}>{p}</li>)}</ul>}</dd>
              </dl>
            )}

            {sub === "classes" && (
              <div className="mt-4">
                <Table head={["Class", "Superclass", "Geometry", "Attributes", "Rules"]}>
                  {v.content.classes.map((c: any) => (
                    <Fragment key={c.id}>
                      <tr className="cursor-pointer hover:bg-slate-50" onClick={() => setOpen(open === c.id ? undefined : c.id)}>
                        <Td className="font-medium">{c.id}</Td><Td>{c.superclass}</Td><Td><Badge tone={c.geometry === "unspecified" ? "amber" : "gray"}>{c.geometry}</Badge></Td><Td>{c.attributes.length}</Td><Td>{c.rules?.length ?? 0}</Td>
                      </tr>
                      {open === c.id && (
                        <tr><td colSpan={5} className="bg-slate-50 px-3 py-3 text-sm">
                          <p className="text-xs text-slate-500">Source: {c.source}</p>
                          {c.attributes.map((a: any) => <p key={a.name} className="mt-1"><span className="font-medium">{a.name}</span> <span className="text-slate-500">({a.type})</span>{a.values && <>: {a.values.join(", ")}</>}{a.default && <> · default <b>{a.default}</b></>}{a.note && <span className="text-amber-700"> · {a.note}</span>}</p>)}
                          <ul className="mt-2 list-disc pl-5 text-slate-700">{(c.rules ?? []).map((r: string) => <li key={r}>{r}</li>)}</ul>
                        </td></tr>
                      )}
                    </Fragment>
                  ))}
                </Table>
              </div>
            )}

            {sub === "ambiguities" && (
              <div className="mt-4 space-y-3">
                {amb.length === 0 && <Empty>No open questions in this version.</Empty>}
                {amb.map((a) => {
                  const res = v.resolutions?.[a.id];
                  const d = decisions[a.id] ?? { status: "", note: "" };
                  return (
                    <div key={a.id} className="rounded-md border border-slate-200 p-3 text-sm">
                      <p><span className="font-mono font-semibold">{a.id}</span> {a.text}</p>
                      {v.status === "draft" && can("admin") ? (
                        <div className="mt-2 space-y-2">
                          <div className="flex flex-wrap gap-4">
                            {([["resolved", "Resolved (add a note)"], ["accepted_open", "Accept as open"]] as const).map(([val, label]) => (
                              <label key={val} className="flex items-center gap-1"><input type="radio" name={a.id} checked={d.status === val} onChange={() => setDecisions({ ...decisions, [a.id]: { ...d, status: val } })} /> {label}</label>
                            ))}
                          </div>
                          <textarea aria-label={`Note for ${a.id}`} rows={2} placeholder="Decision or note" className="w-full rounded-md border border-slate-300 px-2 py-1" value={d.note} onChange={(e) => setDecisions({ ...decisions, [a.id]: { ...d, note: e.target.value } })} />
                        </div>
                      ) : res ? <p className="mt-2"><Badge tone={res.status === "resolved" ? "green" : "amber"}>{res.status.replace("_", " ")}</Badge> {res.note}</p> : null}
                    </div>
                  );
                })}
                {v.status === "draft" && can("admin") && (
                  <div className="flex items-center gap-3">
                    <Button onClick={approve} disabled={!decided || v.validation_problems.length > 0}>Approve this specification</Button>
                    {!decided && <span className="text-sm text-slate-500">Every question needs a decision.</span>}
                  </div>
                )}
              </div>
            )}

            {sub === "rules" && (
              <div className="mt-4 space-y-4 text-sm">
                <div><h3 className="font-semibold">Batch-dependent rules</h3><ul className="mt-1 list-disc pl-5">{(v.content.batch_rules ?? []).map((b: any) => <li key={b.id}><b>{b.from_batch ? `Batch ${b.from_batch}+` : b.from_date}</b>: {b.effects.join("; ")}</li>)}</ul></div>
                <div><h3 className="font-semibold">Link types</h3><ul className="mt-1 list-disc pl-5">{(v.content.link_types ?? []).map((l: any) => <li key={l.id}><b>{l.id}</b>{l.from && <>: {String(l.from)} → {Array.isArray(l.to) ? l.to.join(", ") : l.to}</>}{l.attributes?.length ? <> · attributes: {l.attributes.map((x: any) => x.name).join(", ")}</> : null}</li>)}</ul></div>
              </div>
            )}
          </>
        )}
      </Card>
    </div>
  );
}

function DocsTab({ versions, selected, setSelected }: { versions: SpecSummary[]; selected?: number; setSelected: (n: number) => void }) {
  const { can } = useAuth();
  const docs = useLoad(() => api.get<DocSummary[]>("/api/spec/documents"));
  const [docId, setDocId] = useState<number>();
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const cmp = useLoad(() => (docId ? api.get<any>(`/api/spec/documents/${docId}/compare${selected ? `?spec_version_id=${selected}` : ""}`) : Promise.resolve(undefined)), [docId, selected]);
  const doc = docs.data?.find((d) => d.id === docId);

  async function onFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]; e.target.value = "";
    if (!f) return;
    setBusy(true); setError(undefined);
    try { const d = await api.upload<DocSummary>("/api/spec/documents", f); docs.reload(); setDocId(d.id); }
    catch (err) { setError(err); } finally { setBusy(false); }
  }
  const x = doc?.extraction;
  const chips = (items: string[]) => items.length ? <div className="mt-1 flex flex-wrap gap-1">{items.map((i) => <Badge key={i}>{i}</Badge>)}</div> : <p className="text-slate-400">none</p>;

  return (
    <div className="space-y-4">
      <Notice title="What this does and does not do">Uploading extracts text and structure and compares the document with the selected specification version. It does <b>not</b> interpret rules or create a specification by itself: turning a document into rules is a reviewed step, and images inside documents are flagged for a person to review. Accepted types: PDF, DOCX, TXT, Markdown (legacy .doc must be saved as .docx).</Notice>
      <ErrorBox error={error} />
      <Card title="Documents" actions={can("operator") && <label className={`cursor-pointer rounded-md px-3 py-1.5 text-sm font-medium ${busy ? "bg-slate-300" : "bg-indigo-600 text-white hover:bg-indigo-700"}`}>{busy ? "Uploading…" : "Upload document"}<input type="file" accept=".pdf,.docx,.txt,.md,.markdown" className="sr-only" onChange={onFile} disabled={busy} /></label>}>
        {docs.loading && !docs.data ? <Loading /> : !docs.data?.length ? <Empty>No documents uploaded.</Empty> : (
          <Table head={["File", "Type", "Size", "Uploaded", ""]}>
            {docs.data.map((d) => <tr key={d.id}><Td className="font-medium">{d.original_name}</Td><Td>{d.ext}</Td><Td>{Math.round(d.size_bytes / 1024)} KB</Td><Td>{when(d.created_at)}</Td><Td><Button variant="secondary" onClick={() => setDocId(d.id)}>Inspect</Button></Td></tr>)}
          </Table>
        )}
      </Card>
      {doc && x && (
        <Card title={`Extraction: ${doc.original_name}`}>
          <dl className="grid grid-cols-2 gap-y-1 text-sm sm:grid-cols-4">
            <dt className="text-slate-500">Pages</dt><dd>{x.pages ?? "—"}</dd><dt className="text-slate-500">Characters</dt><dd>{x.text_chars}</dd>
            <dt className="text-slate-500">Headings</dt><dd>{x.headings.length}</dd><dt className="text-slate-500">Tables</dt><dd>{x.tables_count ?? "n/a"}</dd>
            <dt className="text-slate-500">Embedded images</dt><dd>{x.images_count}</dd>
          </dl>
          {x.warnings.map((w: string) => <div key={w} className="mt-2"><Notice tone="amber">{w}</Notice></div>)}
          {x.headings.length > 0 && <details className="mt-3 text-sm"><summary className="cursor-pointer font-medium">Headings ({x.headings.length})</summary><ul className="mt-1 max-h-60 overflow-auto pl-4">{x.headings.map((h: any, i: number) => <li key={i} style={{ marginLeft: (h.level - 1) * 12 }}>{h.text}</li>)}</ul></details>}
        </Card>
      )}
      {doc && (
        <Card title="Comparison with the specification" actions={<VersionPicker versions={versions} selected={selected} setSelected={setSelected} />}>
          {cmp.loading ? <Loading /> : cmp.error ? <ErrorBox error={cmp.error} /> : cmp.data && (
            <div className="space-y-3 text-sm">
              <p className="text-slate-600">{cmp.data.note}</p>
              <div><p className="font-medium">Classes found in the document ({cmp.data.classes_found.length})</p>{chips(cmp.data.classes_found)}</div>
              <div><p className="font-medium">Classes not found ({cmp.data.classes_missing_from_document.length})</p>{chips(cmp.data.classes_missing_from_document)}</div>
              <div><p className="font-medium">Attributes not found ({cmp.data.attributes_missing_from_document.length})</p>{chips(cmp.data.attributes_missing_from_document)}</div>
              <div><p className="font-medium">Identifiers in the document that the specification lacks</p>
                {cmp.data.unknown_identifiers.length ? <div className="mt-1 flex flex-wrap gap-1">{cmp.data.unknown_identifiers.map((u: any) => <Badge key={u.token} tone="amber">{u.token} ×{u.count}</Badge>)}</div> : <p className="text-slate-400">none</p>}
              </div>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
