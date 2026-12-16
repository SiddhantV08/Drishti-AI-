import { useState } from "react";
import { assetUrl, type EyeResult } from "../api";
import "./EyeViewer.css";

type View = "photo" | "attention" | "maps";
type Layer = "lesions" | "vessels" | "disc";

const LAYER_NAMES: Record<Layer, string> = {
  lesions: "Lesions",
  vessels: "Vessels",
  disc: "Optic disc",
};

/**
 * One eye's photograph on a lightbox, with what the system read from it.
 *
 * The three readings share one frame so the eye stays in place while the
 * reader switches between them, the way an ophthalmologist flips between
 * filters on a single image. Each view carries its own caveat, because the
 * attention map and the detector maps make different, and limited, claims.
 *
 * Every map is a full-size transparent PNG aligned to the photograph, so the
 * layers stack without rescaling. The photograph is shown even when it was
 * refused: the health worker needs to see the frame they took to take a better
 * one, and the reviewing ophthalmologist needs to see what was rejected.
 */
export function EyeViewer({ eye }: { eye: EyeResult }) {
  const lesionMasks = eye.lesions.filter((l) => l.mask_url);
  const layers: Layer[] = [];
  if (lesionMasks.length) layers.push("lesions");
  if (eye.vessel_url) layers.push("vessels");
  if (eye.optic_disc_url) layers.push("disc");

  const views: View[] = ["photo"];
  if (eye.gradcam_url) views.push("attention");
  if (layers.length) views.push("maps");

  const [view, setView] = useState<View>(layers.length ? "maps" : "photo");
  const [shown, setShown] = useState<Record<Layer, boolean>>({
    lesions: true,
    vessels: false,
    disc: true,
  });

  if (!eye.image_url) return null;
  const enhanced = eye.quality.enhancement_applied;

  const viewNames: Record<View, string> = {
    // The pipeline stores the enhanced frame when enhancement ran, so calling
    // it "as captured" would be false on exactly the cases where it matters.
    photo: enhanced ? "Enhanced photo" : "Photograph",
    attention: "Attention",
    maps: "Detector maps",
  };

  const caption: Record<View, string> = {
    photo: enhanced
      ? "After enhancement. The grade was read from the original capture."
      : "As captured.",
    attention: "Regions that influenced the grade. Not proof that a lesion is there.",
    maps: "Detector output, not a clinical diagnosis. Lesions are coloured by type.",
  };

  return (
    <figure className="viewer">
      {views.length > 1 && (
        <div className="viewer-views" role="tablist" aria-label={`${eye.eye} eye view`}>
          {views.map((v) => (
            <button
              key={v}
              role="tab"
              aria-selected={view === v}
              onClick={() => setView(v)}
            >
              {viewNames[v]}
            </button>
          ))}
        </div>
      )}

      <div className="viewer-frame">
        <img
          className="viewer-base"
          src={assetUrl(eye.image_url)!}
          alt={`${eye.eye} fundus photograph`}
        />
        {view === "attention" && eye.gradcam_url && (
          <img
            key="attention"
            className="viewer-layer viewer-fade"
            src={assetUrl(eye.gradcam_url)!}
            alt={`${eye.eye} attention map`}
          />
        )}
        {view === "maps" && (
          // The maps open outward from the centre of the retina, as if lit.
          <div key="maps" className="viewer-maps">
            {shown.vessels && eye.vessel_url && (
              <img className="viewer-layer" src={assetUrl(eye.vessel_url)!} alt="" aria-hidden="true" />
            )}
            {shown.disc && eye.optic_disc_url && (
              <img className="viewer-layer" src={assetUrl(eye.optic_disc_url)!} alt="" aria-hidden="true" />
            )}
            {shown.lesions &&
              lesionMasks.map((l) => (
                <img key={l.type} className="viewer-layer" src={assetUrl(l.mask_url)!} alt="" aria-hidden="true" />
              ))}
          </div>
        )}
      </div>

      <div className="viewer-foot">
        <figcaption key={view} className="viewer-fade">{caption[view]}</figcaption>
        {view === "maps" && (
          <div className="viewer-layers" role="group" aria-label="Map layers">
            {layers.map((layer) => (
              <label key={layer} data-on={shown[layer]}>
                <input
                  type="checkbox"
                  checked={shown[layer]}
                  onChange={() => setShown((s) => ({ ...s, [layer]: !s[layer] }))}
                />
                {LAYER_NAMES[layer]}
              </label>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}
