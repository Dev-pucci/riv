import { FormEvent, Fragment, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Badge, Button, Card, ErrorBox, Loading, PageHeader, Table, Td } from "../components/ui";
import { useLoad } from "../hooks";
import type { User } from "../types";

type S = { editable: Record<string, string | number | null>; rules: Record<string, { type: string; min: number; max: number }>; runtime: Record<string, string | number | boolean> };

export default function Settings() {
  const { can } = useAuth();
  const s = useLoad(() => api.get<S>("/api/settings"));
  const users = useLoad(() => (can("admin") ? api.get<User[]>("/api/auth/users") : Promise.resolve([] as User[])));
  const [form, setForm] = useState<Record<string, string>>({});
  const [error, setError] = useState<unknown>();
  const [saved, setSaved] = useState(false);
  const [nu, setNu] = useState({ username: "", password: "", role: "operator" });

  async function save(e: FormEvent) {
    e.preventDefault(); setError(undefined); setSaved(false);
    try {
      const values: Record<string, string | number> = {};
      for (const [k, v] of Object.entries(form)) if (v !== "") values[k] = s.data?.rules[k]?.type === "int" ? Number(v) : v;
      await api.put("/api/settings", { values });
      setSaved(true); setForm({}); s.reload();
    } catch (err) { setError(err); }
  }
  async function addUser(e: FormEvent) {
    e.preventDefault(); setError(undefined);
    try { await api.post("/api/auth/users", nu); setNu({ username: "", password: "", role: "operator" }); users.reload(); } catch (err) { setError(err); }
  }
  async function deactivate(id: number) {
    setError(undefined);
    try { await api.post(`/api/auth/users/${id}/deactivate`); users.reload(); } catch (err) { setError(err); }
  }

  if (s.loading) return <Loading />;
  if (s.error || !s.data) return <ErrorBox error={s.error} />;
  const label = (k: string) => k.replace(/_/g, " ");
  return (
    <>
      <PageHeader title="Settings" subtitle="Processing defaults and runtime information. The Segments.ai API key is managed on the Segments.ai page." />
      <ErrorBox error={error} />
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Defaults">
          <form onSubmit={save} className="space-y-3">
            {Object.entries(s.data.editable).map(([k, v]) => (
              <label key={k} className="block text-sm font-medium capitalize">{label(k)}
                <input className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 font-normal" disabled={!can("admin")}
                  placeholder={v === null ? "not set" : String(v)} value={form[k] ?? ""} onChange={(e) => setForm({ ...form, [k]: e.target.value })} />
                <span className="text-xs font-normal normal-case text-slate-500">Current: {v === null ? "not set" : String(v)}. {s.data!.rules[k].type === "int" ? `Whole number ${s.data!.rules[k].min}–${s.data!.rules[k].max}.` : "Text."}</span>
              </label>
            ))}
            {can("admin") ? <Button type="submit">Save</Button> : <p className="text-sm text-slate-500">Only administrators can change settings.</p>}
            {saved && <p role="status" className="text-sm text-emerald-700">Saved.</p>}
          </form>
        </Card>
        <Card title="Runtime (read-only)">
          <dl className="grid grid-cols-2 gap-y-2 text-sm">
            {Object.entries(s.data.runtime).map(([k, v]) => (<Fragment key={k}><dt className="text-slate-500 capitalize">{label(k)}</dt><dd className="break-all">{String(v)}</dd></Fragment>))}
          </dl>
          <p className="mt-3 text-xs text-slate-500">These are set by environment variables (RA_*). See SECURITY.md.</p>
        </Card>
      </div>
      {can("admin") && (
        <Card title="Users" className="mt-4">
          {users.loading ? <Loading /> : (
            <Table head={["Username", "Role", "Active", ""]}>
              {users.data?.map((u) => <tr key={u.id}><Td className="font-medium">{u.username}</Td><Td><Badge>{u.role}</Badge></Td><Td>{u.is_active ? "yes" : "no"}</Td><Td>{u.is_active && <Button variant="secondary" onClick={() => deactivate(u.id)}>Deactivate</Button>}</Td></tr>)}
            </Table>
          )}
          <form onSubmit={addUser} className="mt-4 grid gap-2 sm:grid-cols-4">
            <input aria-label="New username" placeholder="username" className="rounded-md border border-slate-300 px-3 py-2 text-sm" value={nu.username} onChange={(e) => setNu({ ...nu, username: e.target.value })} required minLength={3} />
            <input aria-label="New password" type="password" placeholder="password (10+ chars)" autoComplete="new-password" className="rounded-md border border-slate-300 px-3 py-2 text-sm" value={nu.password} onChange={(e) => setNu({ ...nu, password: e.target.value })} required />
            <select aria-label="Role" className="rounded-md border border-slate-300 px-3 py-2 text-sm" value={nu.role} onChange={(e) => setNu({ ...nu, role: e.target.value })}>
              <option value="viewer">viewer: read only</option><option value="operator">operator: run jobs</option><option value="admin">admin: everything</option>
            </select>
            <Button type="submit">Add user</Button>
          </form>
        </Card>
      )}
    </>
  );
}
