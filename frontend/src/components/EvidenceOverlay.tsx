import { useState } from "react";
import { assetUrl, type EyeResult } from "../api";
import "./EvidenceOverlay.css";

type Layer = "lesions" | "vessels" | "disc";

const LABELS: Record<Layer, string> = {
  lesions: "Lesions",
  vessels: "Vessels",
  disc: "Optic disc",
};

/**
 * The photograph with the detectors' maps laid over it, each switchable.
 *
 * Every map is a full-size transparent PNG aligned to the photograph, so the
 * layers stack without rescaling. Anatomy is there to orient the lesions - a
 * haemorrhage beside the disc reads differently from one in the periphery -
 * not as a finding of its own. Renders nothing when no detector produced a map.
 */
export function EvidenceOverlay({ eye }: { eye: EyeResult }) {
  const lesionMasks = eye.lesions.filter((l) => l.mask_url);
  const available: Layer[] = [];
  if (lesionMasks.length) available.push("lesions");
  if (eye.vessel_url) available.push("vessels");
  if (eye.optic_disc_url) available.push("disc");

  const [shown, setShown] = useState<Record<Layer, boolean>>({
    lesions: true,
    vessels: false,
    disc: true,
  });

  if (!eye.image_url || !available.length) return null;

  return (
    <figure className="overlay">
      <div className="overlay-stack">
        <img src={assetUrl(eye.image_url)!} alt={`${eye.eye} fundus photograph with detector maps`} />
        {shown.vessels && eye.vessel_url && (
          <img src={assetUrl(eye.vessel_url)!} alt="" aria-hidden="true" />
        )}
        {shown.disc && eye.optic_disc_url && (
          <img src={assetUrl(eye.optic_disc_url)!} alt="" aria-hidden="true" />
        )}
        {shown.lesions &&
          lesionMasks.map((l) => (
            <img key={l.type} src={assetUrl(l.mask_url)!} alt="" aria-hidden="true" />
          ))}
      </div>
      <div className="overlay-toggles" role="group" aria-label="Map layers">
        {available.map((layer) => (
          <label key={layer}>
            <input
              type="checkbox"
              checked={shown[layer]}
              onChange={() => setShown((s) => ({ ...s, [layer]: !s[layer] }))}
            />
            {LABELS[layer]}
          </label>
        ))}
      </div>
      <figcaption>
        Detector output, not a clinical diagnosis. Lesions are coloured by type.
      </figcaption>
    </figure>
  );
}
