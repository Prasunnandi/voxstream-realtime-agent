import React from "react";
import { createRoot } from "react-dom/client";
import VoicePipelineMonitor from "./components/VoicePipelineMonitor.jsx";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <VoicePipelineMonitor />
  </React.StrictMode>
);
