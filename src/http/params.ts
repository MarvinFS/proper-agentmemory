// Input parsing shared by the REST routes (src/http/api.ts) and the MCP
// tool handlers (src/mcp/server.ts), so one operation validates the same way
// whichever door a caller uses.

// A trimmed non-empty string, or undefined.
export function nonEmpty(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

// A CSV string or an array of strings, trimmed and without blanks. Anything
// else is an empty list.
export function csvList(value: unknown): string[] {
  const items = typeof value === "string" ? value.split(",") : Array.isArray(value) ? value : [];
  return items
    .map((v) => (typeof v === "string" ? v.trim() : ""))
    .filter(Boolean);
}

// A finite number or a numeric string. undefined for absent (undefined, null,
// ""), null for anything that is present but not a finite number.
function optionalNumber(value: unknown): number | undefined | null {
  if (value === undefined || value === null) return undefined;
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) return undefined;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

// optionalNumber, further restricted to integers >= 1.
export function optionalPositiveInt(value: unknown): number | undefined | null {
  const parsed = optionalNumber(value);
  if (parsed === undefined || parsed === null) return parsed;
  return Number.isInteger(parsed) && parsed >= 1 ? parsed : null;
}

// true for true or "true", false for false, "false" or absent, null otherwise.
export function optionalBoolean(value: unknown): boolean | null {
  if (value === undefined || value === null || value === false || value === "false") return false;
  if (value === true || value === "true") return true;
  return null;
}
