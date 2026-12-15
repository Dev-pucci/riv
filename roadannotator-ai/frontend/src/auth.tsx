import { createContext, ReactNode, useCallback, useContext, useEffect, useState } from "react";
import { api, setCsrf, setUnauthorizedHandler } from "./api";
import type { User } from "./types";

type AuthState = { loading: boolean; setupRequired: boolean; user: User | null };
type Ctx = AuthState & {
  login: (u: string, p: string) => Promise<void>;
  setup: (u: string, p: string) => Promise<void>;
  logout: () => Promise<void>;
  can: (role: "viewer" | "operator" | "admin") => boolean;
};
const RANK = { viewer: 1, operator: 2, admin: 3 };
const AuthContext = createContext<Ctx | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>({ loading: true, setupRequired: false, user: null });

  const refresh = useCallback(async () => {
    try {
      const s = await api.get<any>("/api/auth/state");
      if (s.csrf_token) setCsrf(s.csrf_token);
      setState({ loading: false, setupRequired: s.setup_required, user: s.authenticated ? s.user : null });
    } catch {
      setState({ loading: false, setupRequired: false, user: null });
    }
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => setState((s) => ({ ...s, user: null })));
    refresh();
  }, [refresh]);

  const start = (path: string) => async (username: string, password: string) => {
    const r = await api.post<{ user: User; csrf_token: string }>(path, { username, password });
    setCsrf(r.csrf_token);
    setState({ loading: false, setupRequired: false, user: r.user });
  };

  const value: Ctx = {
    ...state,
    login: start("/api/auth/login"),
    setup: start("/api/auth/setup"),
    logout: async () => { await api.post("/api/auth/logout"); setCsrf(""); setState((s) => ({ ...s, user: null })); },
    can: (role) => !!state.user && RANK[state.user.role] >= RANK[role],
  };
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): Ctx {
  const c = useContext(AuthContext);
  if (!c) throw new Error("useAuth outside AuthProvider");
  return c;
}
