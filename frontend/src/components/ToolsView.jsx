import { useState } from "react";
import { motion } from "motion/react";
import { toast } from "sonner";
import { callTool } from "../api";

export default function ToolsView({ location }) {
  const [skyRes, setSkyRes] = useState(null);
  const [skyLoading, setSkyLoading] = useState(false);

  const [scopeInput, setScopeInput] = useState({
    aperture_mm: 200,
    focal_length_mm: 1200,
    eyepiece_mm: 25,
    eyepiece_afov_deg: 52,
    crop_factor: 1.5,
  });
  const [scopeRes, setScopeRes] = useState(null);
  const [scopeLoading, setScopeLoading] = useState(false);

  const [catName, setCatName] = useState("M42");
  const [catRes, setCatRes] = useState(null);
  const [catLoading, setCatLoading] = useState(false);

  async function runSky() {
    setSkyLoading(true);
    try {
      setSkyRes(await callTool("sky_now", { lat: location.lat, lon: location.lon }));
    } catch (err) {
      toast.error(`Sky lookup failed: ${err.message}`);
    } finally {
      setSkyLoading(false);
    }
  }

  async function runScope() {
    setScopeLoading(true);
    try {
      setScopeRes(await callTool("scope_calc", scopeInput));
    } catch (err) {
      toast.error(`Optics calculation failed: ${err.message}`);
    } finally {
      setScopeLoading(false);
    }
  }

  async function runCatalog() {
    setCatLoading(true);
    try {
      setCatRes(await callTool("catalog", { name: catName }));
    } catch (err) {
      toast.error(`Catalog search failed: ${err.message}`);
    } finally {
      setCatLoading(false);
    }
  }

  return (
    <div className="panel-page">
      <div className="tools-grid">
        <div className="surface-card">
          <h3 className="drawer-heading">Tonight's Sky (`sky_now`)</h3>
          <p className="evidence-snippet" style={{ marginBottom: 12 }}>
            Location: <span className="num-readout">{location.lat}, {location.lon}</span>
          </p>
          <button type="button" className="btn-primary" disabled={skyLoading} onClick={runSky}>
            {skyLoading ? "Computing..." : "Compute Sky Now"}
          </button>
          {skyRes && (
            <motion.pre
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
              className="result-box"
            >
              {JSON.stringify(skyRes, null, 2)}
            </motion.pre>
          )}
        </div>

        <div className="surface-card">
          <h3 className="drawer-heading">Telescope & 500-Rule (`scope_calc`)</h3>
          <div className="field-row">
            <label className="field-group">
              <span>Aperture (mm)</span>
              <input
                type="number"
                value={scopeInput.aperture_mm}
                onChange={(e) => setScopeInput({ ...scopeInput, aperture_mm: Number(e.target.value) })}
              />
            </label>
            <label className="field-group">
              <span>Focal Length (mm)</span>
              <input
                type="number"
                value={scopeInput.focal_length_mm}
                onChange={(e) =>
                  setScopeInput({ ...scopeInput, focal_length_mm: Number(e.target.value) })
                }
              />
            </label>
            <label className="field-group">
              <span>Eyepiece (mm)</span>
              <input
                type="number"
                value={scopeInput.eyepiece_mm}
                onChange={(e) => setScopeInput({ ...scopeInput, eyepiece_mm: Number(e.target.value) })}
              />
            </label>
            <label className="field-group">
              <span>Crop Factor</span>
              <input
                type="number"
                step="0.1"
                value={scopeInput.crop_factor}
                onChange={(e) => setScopeInput({ ...scopeInput, crop_factor: Number(e.target.value) })}
              />
            </label>
          </div>
          <button type="button" className="btn-primary" disabled={scopeLoading} onClick={runScope}>
            {scopeLoading ? "Calculating..." : "Calculate Optics"}
          </button>
          {scopeRes && (
            <motion.pre
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
              className="result-box"
            >
              {JSON.stringify(scopeRes, null, 2)}
            </motion.pre>
          )}
        </div>

        <div className="surface-card">
          <h3 className="drawer-heading">Catalog Lookup (`catalog`)</h3>
          <div className="field-group" style={{ marginBottom: 12 }}>
            <span>Messier / NGC / Star / Planet</span>
            <input
              value={catName}
              onChange={(e) => setCatName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") runCatalog();
              }}
              placeholder="e.g. M42, Sirius, Jupiter, M101"
            />
          </div>
          <button type="button" className="btn-primary" disabled={catLoading} onClick={runCatalog}>
            {catLoading ? "Searching..." : "Search Catalog"}
          </button>
          {catRes && (
            <motion.pre
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
              className="result-box"
            >
              {JSON.stringify(catRes, null, 2)}
            </motion.pre>
          )}
        </div>
      </div>
    </div>
  );
}
