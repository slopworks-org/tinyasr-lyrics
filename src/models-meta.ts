export type SeparationPresetId = "voc_ft_u2";

export interface SeparationModelOption {
  id: SeparationPresetId;
  label: string;
  sizeLabel: string;
  umdxUrl: string;
  expectedMb: number;
}

export const DEFAULT_SEPARATION_MODEL: SeparationPresetId = "voc_ft_u2";

export function resolveAssetUrl(relPath: string): string {
  const clean = relPath.replace(/^\/+/, "");
  if (typeof document !== "undefined" && document.baseURI) {
    return new URL(clean, document.baseURI).href;
  }
  if (typeof window !== "undefined" && window.location) {
    return new URL(clean, window.location.href).href;
  }
  return `./${clean}`;
}

export const SEPARATION_MODEL: SeparationModelOption = {
  id: "voc_ft_u2",
  label: "UVR MDX-Net Voc FT (UMDX)",
  sizeLabel: "4.3 МБ",
  umdxUrl: "models/voc_ft_u2.umdx.gz",
  expectedMb: 4.31,
};

export const LANGUAGE_CHOICES: {
  value: string;
  label: string;
  langCode?: "ru" | "en" | "uk";
}[] = [
  { value: "auto", label: "Авто (по тексту / Русский)" },
  { value: "ru", label: "Русский", langCode: "ru" },
  { value: "en", label: "English", langCode: "en" },
  { value: "uk", label: "Українська", langCode: "uk" },
];

const LANG_DISPLAY: Record<string, string> = {
  ru: "Русский",
  en: "English",
  uk: "Українська",
};

export function displayLangName(code: string): string {
  return LANG_DISPLAY[code] || code.toUpperCase();
}
