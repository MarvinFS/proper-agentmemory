import type { ISdk } from "../runtime/sdk.js";
import type { StateKV } from "../state/kv.js";
import { resolveAgentFilter } from "../config.js";
import { recordAudit } from "./audit.js";
import { deleteMemories } from "./search.js";
import { logger } from "../logger.js";

export function registerGovernanceFunction(sdk: ISdk, kv: StateKV): void {
  sdk.registerFunction("mem::governance-delete",
    async (data: { memoryIds: string[]; reason?: string; agentId?: string }) => {
      if (
        !data.memoryIds ||
        !Array.isArray(data.memoryIds) ||
        data.memoryIds.length === 0
      ) {
        return { success: false, error: "memoryIds array is required" };
      }

      const filterAgentId = resolveAgentFilter(data.agentId, "mem::governance-delete");

      // One entry for the whole call. A loop that threw before it deleted
      // anything writes none; targetIds name only what was actually deleted.
      const deletedIds = await deleteMemories(
        kv,
        async (remove) => {
          for (const id of data.memoryIds) {
            await remove(id, (memory) => !filterAgentId || memory.agentId === filterAgentId);
          }
        },
        {
          end: (deleted, finished) => {
            if (!finished && deleted.length === 0) return;
            recordAudit("delete", "mem::governance-delete", deleted, {
              reason: data.reason || "manual deletion",
              deleted: deleted.length,
              requested: data.memoryIds.length,
            });
          },
        },
      );
      const deleted = deletedIds.length;

      logger.info("Governance delete", {
        requested: data.memoryIds.length,
        deleted,
      });
      return { success: true, deleted, total: data.memoryIds.length };
    },
  );
}
