import { useState } from "react";
import { callTool } from "../api";

export default function ToolsView({ location }) {
  const [skyRes, setSkyRes] = useState(null);
  const [scopeInput, setScopeInput] = useState({
    aperture_mm: 200,
    focal_length_mm: 1200,
    eyepiece_mm: 25,
    eyepiece_afov_deg: 52,
    crop_factor: 1.5,
  });
  const [scopeRes, setScopeRes] = useState(null);
  const [catName, setCatName] = useState("M42");
  const [catRes, setCatRes] = useState(null);

  async function runSky() {
    setSkyRes(await callTool("sky_now", { lat: location.lat, lon: location.lon }));
  }

  async function runScope() {
    setScopeRes(await callTool("scope_calc", scopeInput));
  }

  async function runCatalog() {
    setCatRes(await callTool("catalog", { name: catName }));
  }

  return (
    <div className="panel-page">
      <div className="tools-grid">
        <div className="surface-card">
          <h3 className="drawer-heading">Tonight's Sky (`sky_now`)</h3>
          <p className="evidence-snippet" style={{ marginBottom: 12 }}>
            Location: <span className="num-readout">{location.lat}, {location.lon}</span>
          </p>
          <button className="btn-primary" onClick={runSky}>
            Compute Sky Now
          </button>
          {skyRes && <pre className="result-box">{JSON.stringify(skyRes, null, 2)}</pre>}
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
          <button className="btn-primary" onClick={runScope}>
            Calculate Optics
          </button>
          {scopeRes && <pre className="result-box">{JSON.stringify(scopeRes, null, 2)}</pre>}
        </div>

        <div className="surface-card">
          <h3 className="drawer-heading">Catalog Lookup (`catalog`)</h3>
          <div className="field-group" style={{ marginBottom: 12 }}>
            <span>Messier / NGC / Star / Planet</span>
            <input
              value={catName}
              onChange={(e) => setCatName(e.target.value)}
              placeholder="e.g. M42, Sirius, Jupiter, M101"
            />
          </div>
          <button className="btn-primary" onClick={runCatalog}>
            Search Catalog
          </button>
          {catRes && <pre className="result-box">{JSON.stringify(catRes, null, 2)}</pre>}
        </div>
      </div>
    </div>
  );
}
