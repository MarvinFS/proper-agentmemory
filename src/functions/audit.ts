import { generateId } from "../state/schema.js";
import { logger } from "../logger.js";

// Every deletion of a memory or lesson calls recordAudit: one entry per call
// for a scoped delete (mem::governance-delete, mem::lesson-delete), one per
// removed row for the sweeps (mem::auto-forget); an import, which can replace
// rows, writes one entry with its counts. The entry is one structured
// journal line, `[agentmemory] audit <operation> <json>`. The store keeps no audit log.
export function recordAudit(
  operation: "delete" | "lesson_delete" | "import",
  functionId: string,
  targetIds: string[],
  details: Record<string, unknown> = {},
): void {
  logger.audit(operation, {
    auditId: generateId("aud"),
    functionId,
    targetIds,
    targetCount: targetIds.length,
    details,
  });
}
