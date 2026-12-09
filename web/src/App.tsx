import { useEffect, useState } from "react";
import { Layout } from "./components/Layout";
import { api, type Health } from "./lib/api";
import { useRoute } from "./lib/utils";
import { AnalyzePage } from "./pages/Analyze";
import { ImagePage } from "./pages/ImageCheck";
import { PerformancePage } from "./pages/Performance";
import { MethodologyPage } from "./pages/Methodology";

export default function App() {
  const [route, go] = useRoute();
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealthError(true));
  }, []);

  return (
    <Layout route={route} go={go} health={health} healthError={healthError}>
      {route === "analyze" && <AnalyzePage />}
      {route === "image" && <ImagePage />}
      {route === "performance" && <PerformancePage />}
      {route === "about" && <MethodologyPage />}
    </Layout>
  );
}
