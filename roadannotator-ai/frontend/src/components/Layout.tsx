import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../auth";
import { Badge, cx } from "./ui";

const NAV = [
  ["/", "Dashboard"], ["/segments", "Segments.ai"], ["/spec", "Annotation Spec"], ["/sensors", "Sensor Data"], ["/models", "AI Models"],
  ["/training", "Training Centre"], ["/processing", "Processing"], ["/sync", "Sync History"],
  ["/activity", "Jobs & Logs"], ["/settings", "Settings"],
] as const;

export default function Layout() {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const nav = (
    <nav aria-label="Main" className="flex flex-col gap-1 p-3">
      {NAV.map(([to, label]) => (
        <NavLink key={to} to={to} end={to === "/"} onClick={() => setOpen(false)}
          className={({ isActive }) => cx("rounded-md px-3 py-2 text-sm font-medium", isActive ? "bg-indigo-600 text-white" : "text-slate-700 hover:bg-slate-200")}>
          {label}
        </NavLink>
      ))}
    </nav>
  );
  return (
    <div className="min-h-screen md:flex">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 md:hidden">
        <span className="font-semibold">RoadAnnotator AI</span>
        <button aria-label="Toggle menu" aria-expanded={open} onClick={() => setOpen(!open)} className="rounded-md border border-slate-300 px-3 py-1 text-sm">Menu</button>
      </header>
      {open && <div className="border-b border-slate-200 bg-slate-100 md:hidden">{nav}</div>}
      <aside className="hidden w-60 shrink-0 border-r border-slate-200 bg-slate-100 md:flex md:flex-col md:justify-between">
        <div>
          <div className="px-4 py-4"><p className="text-lg font-semibold">RoadAnnotator AI</p><p className="text-xs text-slate-500">Control centre for Segments.ai</p></div>
          {nav}
        </div>
        <div className="border-t border-slate-200 p-3 text-sm">
          <p className="font-medium">{user?.username} <Badge>{user?.role}</Badge></p>
          <button onClick={logout} className="mt-2 text-indigo-700 hover:underline">Sign out</button>
        </div>
      </aside>
      <main className="min-w-0 flex-1 p-4 md:p-8">
        <div className="mb-4 flex items-center justify-end gap-3 text-sm md:hidden">
          <span>{user?.username}</span><button onClick={logout} className="text-indigo-700 underline">Sign out</button>
        </div>
        <Outlet />
      </main>
    </div>
  );
}
