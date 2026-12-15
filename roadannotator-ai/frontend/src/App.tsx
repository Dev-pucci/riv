import { Navigate, Route, Routes } from "react-router-dom";
import { useAuth } from "./auth";
import Layout from "./components/Layout";
import { Loading } from "./components/ui";
import Activity from "./pages/Activity";
import Dashboard from "./pages/Dashboard";
import Login from "./pages/Login";
import Models from "./pages/Models";
import { Processing, Training } from "./pages/Roadmap";
import Segments from "./pages/Segments";
import SensorData from "./pages/SensorData";
import Settings from "./pages/Settings";
import Spec from "./pages/Spec";
import Sync from "./pages/Sync";

export default function App() {
  const { loading, user } = useAuth();
  if (loading) return <div className="p-8"><Loading /></div>;
  if (!user) return <Login />;
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="segments" element={<Segments />} />
        <Route path="spec" element={<Spec />} />
        <Route path="sensors" element={<SensorData />} />
        <Route path="models" element={<Models />} />
        <Route path="training" element={<Training />} />
        <Route path="processing" element={<Processing />} />
        <Route path="sync" element={<Sync />} />
        <Route path="activity" element={<Activity />} />
        <Route path="settings" element={<Settings />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
