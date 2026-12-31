import { getLocale, t, type Locale } from "./i18n";

export type SeparationPresetId = "voc_ft_u2";

export interface SeparationModelOption {
  id: SeparationPresetId;
  label: string;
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
  umdxUrl: "models/voc_ft_u2.umdx.gz",
  expectedMb: 4.31,
};

export function getLanguageChoices(
  locale: Locale = getLocale(),
): { value: string; label: string; langCode?: "ru" | "en" | "uk" }[] {
  if (locale === "ru") {
    return [
      { value: "auto", label: t("langAuto", locale) },
      { value: "ru", label: t("langRu", locale), langCode: "ru" },
      { value: "en", label: t("langEn", locale), langCode: "en" },
      { value: "uk", label: t("langUk", locale), langCode: "uk" },
    ];
  }
  return [
    { value: "auto", label: t("langAuto", locale) },
    { value: "en", label: t("langEn", locale), langCode: "en" },
    { value: "ru", label: t("langRu", locale), langCode: "ru" },
    { value: "uk", label: t("langUk", locale), langCode: "uk" },
  ];
}

export function displayLangName(
  code: string,
  locale: Locale = getLocale(),
): string {
  if (code === "en") return t("langEn", locale);
  if (code === "ru") return t("langRu", locale);
  if (code === "uk") return t("langUk", locale);
  return code.toUpperCase();
}
