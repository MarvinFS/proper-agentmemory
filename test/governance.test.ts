import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { registerGovernanceFunction } from "../src/functions/governance.js";
import { getSearchIndex } from "../src/functions/search.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import { logger } from "../src/logger.js";
import { makeMemory, mockSdk } from "./helpers/mocks.js";

describe("Governance Functions", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  beforeEach(async () => {
    vi.mocked(logger.audit).mockClear();
    sdk = mockSdk();
    kv = testKV();
    registerGovernanceFunction(sdk as never, kv);

    await kv.set("mem:memories", "mem_1", makeMemory({ id: "mem_1", type: "pattern" }));
    await kv.set("mem:memories", "mem_2", makeMemory({ id: "mem_2", type: "bug" }));
    await kv.set("mem:memories", "mem_3", makeMemory({ id: "mem_3", type: "pattern" }));
  });

  it("governance-delete removes specified memories", async () => {
    const result = (await sdk.trigger("mem::governance-delete", {
      memoryIds: ["mem_1"],
      reason: "outdated",
    })) as { success: boolean; deleted: number; total: number };

    expect(result.success).toBe(true);
    expect(result.deleted).toBe(1);
    expect(result.total).toBe(1);

    const remaining = await kv.list("mem:memories");
    expect(remaining.length).toBe(2);
  });

  it("governance-delete handles non-existent IDs gracefully", async () => {
    const result = (await sdk.trigger("mem::governance-delete", {
      memoryIds: ["nonexistent_1", "nonexistent_2"],
    })) as { success: boolean; deleted: number; total: number };

    expect(result.success).toBe(true);
    expect(result.deleted).toBe(0);
    expect(result.total).toBe(2);

    const remaining = await kv.list("mem:memories");
    expect(remaining.length).toBe(3);
  });

  it("governance-delete leaves an id that is not a memory alone", async () => {
    const deleteSpy = vi.spyOn(kv.store, "delete");

    const result = (await sdk.trigger("mem::governance-delete", {
      memoryIds: ["lsn_4f9cb07017a7c8ac"],
    })) as { deleted: number };

    expect(result.deleted).toBe(0);
    expect(deleteSpy).not.toHaveBeenCalled();
    expect(getSearchIndex().has("lsn_4f9cb07017a7c8ac")).toBe(false);
  });

  it("governance-delete audits only the ids actually deleted", async () => {
    await kv.set("mem:access", "mem_1", { memoryId: "mem_1", count: 3 });

    await sdk.trigger("mem::governance-delete", {
      memoryIds: ["mem_1", "nonexistent_1"],
      reason: "cleanup",
    });

    expect(logger.audit).toHaveBeenCalledTimes(1);
    expect(logger.audit).toHaveBeenCalledWith("delete", expect.objectContaining({
      targetIds: ["mem_1"],
      details: expect.objectContaining({ deleted: 1, requested: 2 }),
    }));
    expect(await kv.get("mem:access", "mem_1")).toBeNull();
  });

  // Delete paths must tear down the BM25 index entry so a deleted memory
  // stops showing up in search.
  describe("search index cleanup on delete", () => {
    function indexedObs(id: string, title: string) {
      return memoryToObservation(makeMemory({ id, title, content: title }));
    }

    beforeEach(() => {
      // SearchIndex is a module-level singleton — wipe it so cases
      // don't bleed into each other.
      getSearchIndex().clear();
    });

    it("governance-delete removes the memory from the search index", async () => {
      getSearchIndex().add(indexedObs("mem_1", "alpha"));
      getSearchIndex().add(indexedObs("mem_2", "beta"));
      expect(getSearchIndex().has("mem_1")).toBe(true);

      await sdk.trigger("mem::governance-delete", {
        memoryIds: ["mem_1"],
      });

      expect(getSearchIndex().has("mem_1")).toBe(false);
      expect(getSearchIndex().has("mem_2")).toBe(true);
    });
  });

  it("governance-delete writes a delete audit line", async () => {
    await sdk.trigger("mem::governance-delete", {
      memoryIds: ["mem_1"],
      reason: "cleanup",
    });

    expect(logger.audit).toHaveBeenCalledTimes(1);
    expect(logger.audit).toHaveBeenCalledWith("delete", expect.objectContaining({ functionId: "mem::governance-delete" }));
  });

  describe("agent-scope isolation", () => {
    const ORIG_ID = process.env["AGENT_ID"];
    const ORIG_SCOPE = process.env["AGENTMEMORY_AGENT_SCOPE"];

    beforeEach(async () => {
      delete process.env["AGENT_ID"];
      process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
      await kv.set("mem:memories", "mem_a", makeMemory({ id: "mem_a", agentId: "agent_a" }));
      await kv.set("mem:memories", "mem_b", makeMemory({ id: "mem_b", agentId: "agent_b" }));
    });

    afterEach(() => {
      if (ORIG_ID === undefined) delete process.env["AGENT_ID"];
      else process.env["AGENT_ID"] = ORIG_ID;
      if (ORIG_SCOPE === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
      else process.env["AGENTMEMORY_AGENT_SCOPE"] = ORIG_SCOPE;
    });

    it("refuses deletion when isolated with no agent id", async () => {
      await expect(
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_a"] }),
      ).rejects.toThrow(/AGENTMEMORY_AGENT_SCOPE=isolated/);
      expect(await kv.get("mem:memories", "mem_a")).not.toBeNull();
    });

    it("deletes own agent's memory and silently skips another agent's", async () => {
      process.env["AGENT_ID"] = "agent_a";
      const result = (await sdk.trigger("mem::governance-delete", {
        memoryIds: ["mem_a", "mem_b"],
      })) as { success: boolean; deleted: number; total: number };

      expect(result).toEqual({ success: true, deleted: 1, total: 2 });
      expect(await kv.get("mem:memories", "mem_a")).toBeNull();
      expect(await kv.get("mem:memories", "mem_b")).not.toBeNull();
    });

    it('allows "*" wildcard opt-out in isolated mode', async () => {
      const result = (await sdk.trigger("mem::governance-delete", {
        memoryIds: ["mem_a", "mem_b"],
        agentId: "*",
      })) as { success: boolean; deleted: number; total: number };

      expect(result).toEqual({ success: true, deleted: 2, total: 2 });
      expect(await kv.get("mem:memories", "mem_a")).toBeNull();
      expect(await kv.get("mem:memories", "mem_b")).toBeNull();
    });
  });
});
