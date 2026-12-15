import { FormEvent, useState } from "react";
import { useAuth } from "../auth";
import { Button, ErrorBox } from "../components/ui";

export default function Login() {
  const { setupRequired, login, setup } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true); setError(undefined);
    try { await (setupRequired ? setup : login)(username, password); }
    catch (err) { setError(err); }
    finally { setBusy(false); }
  }

  return (
    <div className="flex min-h-screen items-center justify-center p-4">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div>
          <h1 className="text-xl font-semibold">RoadAnnotator AI</h1>
          <p className="mt-1 text-sm text-slate-600">
            {setupRequired ? "First run: create the administrator account." : "Sign in to the control centre."}
          </p>
        </div>
        <label className="block text-sm font-medium">Username
          <input className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2" value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required minLength={3} />
        </label>
        <label className="block text-sm font-medium">Password
          <input type="password" className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete={setupRequired ? "new-password" : "current-password"} required />
          {setupRequired && <span className="mt-1 block text-xs font-normal text-slate-500">At least 10 characters.</span>}
        </label>
        <ErrorBox error={error} />
        <Button type="submit" disabled={busy} className="w-full">{setupRequired ? "Create administrator" : "Sign in"}</Button>
      </form>
    </div>
  );
}
