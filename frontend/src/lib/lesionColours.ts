import type { LesionType } from "../api";

/** Same colours as the backend's mask images (services/lesions.py). */
export const LESION_COLOURS: Record<LesionType, string> = {
  microaneurysm: "rgb(255, 59, 48)",
  hemorrhage: "rgb(175, 82, 222)",
  hard_exudate: "rgb(255, 204, 0)",
  soft_exudate: "rgb(52, 199, 89)",
  neovascularization: "transparent",
};
