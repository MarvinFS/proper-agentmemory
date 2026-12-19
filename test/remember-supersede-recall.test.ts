import { testKV } from "./helpers/stores.js";
import { describe, it, expect, vi, beforeEach } from "vitest";
import type { Memory } from "../src/types.js";
import { mockSdk } from "./helpers/mocks.js";

async function setup() {
  vi.resetModules();
  const search = await import("../src/functions/search.js");
  const { registerRememberFunction } = await import("../src/functions/remember.js");
  const sdk = mockSdk();
  const kv = testKV();
  registerRememberFunction(sdk as never, kv);
  return { sdk, kv, search };
}

describe("mem::remember supersession and recall hygiene", () => {
  beforeEach(() => {
    vi.resetModules();
  });

  it("saves a memory without the fields nothing reads", async () => {
    const { sdk, kv } = await setup();
    const saved = (await sdk.trigger("mem::remember", { content: "the router reboots nightly at four", type: "fact" })) as {
      id: string;
    };

    const stored = await kv.get<Record<string, unknown>>("mem:memories", saved.id);
    for (const field of ["sessionIds", "origin", "parentId", "strength"]) expect(stored).not.toHaveProperty(field);
  });

  describe("the reply", () => {
    it("carries the new id and version, and nothing of the memory the caller sent", async () => {
      const { sdk, kv } = await setup();
      const content = "the nightly digest job lists book counts per genre and the lending queue status for the library";
      const saved = await sdk.trigger("mem::remember", { content, type: "fact", concepts: ["digest"], files: ["ops/digest.sh"] });

      expect(Object.keys(saved as object)).toEqual(["success", "id", "version"]);
      expect(saved).toMatchObject({ success: true, version: 1 });
      expect(JSON.stringify(saved)).not.toContain(content);
      expect(await kv.get<Memory>("mem:memories", (saved as { id: string }).id)).toMatchObject({ content, version: 1 });
    });

    it("adds the ids it superseded", async () => {
      const { sdk, kv } = await setup();
      const first = (await sdk.trigger("mem::remember", {
        content: "the deploy pipeline uses blue green rollout with health gates",
      })) as { id: string };
      const second = (await sdk.trigger("mem::remember", {
        content: "the deploy pipeline uses blue green rollout with health gates always",
      })) as { id: string };

      expect(Object.keys(second as object)).toEqual(["success", "id", "version", "supersedes"]);
      expect(second).toMatchObject({ version: 2, supersedes: [first.id] });
      const stored = await kv.get<Record<string, unknown>>("mem:memories", second.id);
      expect(stored).not.toHaveProperty("parentId");
      expect(stored).not.toHaveProperty("strength");
    });

    it("adds the near match, and only when nothing was superseded", async () => {
      const { sdk } = await setup();
      const first = (await sdk.trigger("mem::remember", {
        content: "redis cache layer fronting the primary database for hot reads",
      })) as { id: string };
      const second = await sdk.trigger("mem::remember", {
        content: "redis cache layer fronting the primary database misses cold writes entirely",
      });

      expect(Object.keys(second as object)).toEqual(["success", "id", "version", "similarTo"]);
      expect((second as { similarTo: { id: string; title: string } }).similarTo).toMatchObject({
        id: first.id,
        title: "redis cache layer fronting the primary database for hot reads",
      });
    });

    it("keeps its error shape for a call that saves nothing", async () => {
      const { sdk } = await setup();
      expect(await sdk.trigger("mem::remember", { content: "  " })).toEqual({ success: false, error: "content is required" });
    });
  });

  it("removes the superseded version from the search index", async () => {
    const { sdk, search } = await setup();
    const first = (await sdk.trigger("mem::remember", {
      content: "the deploy pipeline uses blue green rollout with health gates",
      type: "architecture",
    })) as { id: string };
    const idx = search.getSearchIndex();
    expect(idx.has(first.id)).toBe(true);

    const second = (await sdk.trigger("mem::remember", {
      content: "the deploy pipeline uses blue green rollout with health gates always",
      type: "architecture",
    })) as { id: string; supersedes: string[] };

    expect(second.supersedes).toContain(first.id);
    expect(idx.has(first.id)).toBe(false);
    expect(idx.has(second.id)).toBe(true);
  });

  it("reports a close-but-below-threshold match as similarTo without superseding", async () => {
    const { sdk } = await setup();
    const first = (await sdk.trigger("mem::remember", {
      content: "redis cache layer fronting the primary database for hot reads",
      type: "architecture",
    })) as { id: string };

    const second = (await sdk.trigger("mem::remember", {
      content: "redis cache layer fronting the primary database misses cold writes entirely",
      type: "architecture",
    })) as {
      version: number;
      supersedes?: string[];
      similarTo?: { id: string; similarity: number };
    };

    expect(second.version).toBe(1);
    expect(second.supersedes).toBeUndefined();
    expect(second.similarTo).toBeDefined();
    expect(second.similarTo!.id).toBe(first.id);
    expect(second.similarTo!.similarity).toBeGreaterThan(0.4);
    expect(second.similarTo!.similarity).toBeLessThanOrEqual(0.7);
  });

  it("finds the supersession target through the index without listing the memories", async () => {
    const { sdk, kv } = await setup();
    const listSpy = vi.spyOn(kv, "list");
    for (let i = 0; i < 30; i++) {
      await sdk.trigger("mem::remember", {
        content: `unrelated filler memory number ${i} about topic-${i} with words w${i}a w${i}b`,
        type: "fact",
      });
    }
    const target = (await sdk.trigger("mem::remember", {
      content: "session tokens rotate every fifteen minutes via the auth broker",
      type: "workflow",
    })) as { id: string };

    const update = (await sdk.trigger("mem::remember", {
      content: "session tokens rotate every fifteen minutes via the auth broker service",
      type: "workflow",
    })) as { supersedes: string[]; version: number };

    expect(update.supersedes).toContain(target.id);
    expect(update.version).toBe(2);
    expect(listSpy).not.toHaveBeenCalled();
  });
});

describe("memory_save", () => {
  it("answers with one compact text: the new id and version, the ids it replaced, and no echo of the memory", async () => {
    const { sdk } = await setup();
    const { createCallTool } = await import("../src/mcp/server.js");
    const callTool = createCallTool(sdk as never);
    const content = "the staging cluster drains one node at a time during a rollout and waits for the readiness probe to pass";

    const firstText = (await callTool("memory_save", { content, concepts: "rollout" })).content[0].text;
    const first = JSON.parse(firstText) as { id: string };
    expect(firstText).toBe(JSON.stringify({ success: true, id: first.id, version: 1 }));
    expect(firstText).not.toContain(content);

    const secondText = (await callTool("memory_save", { content: content + " before it moves on" })).content[0].text;
    const second = JSON.parse(secondText) as { id: string };
    expect(secondText).toBe(JSON.stringify({ success: true, id: second.id, version: 2, supersedes: [first.id] }));
  });
});

describe("mem::remember concurrent saves", () => {
  it("two concurrent saves of near-identical content leave one current version, not a fork", async () => {
    const { sdk, kv } = await setup();
    const content = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
    await Promise.all([
      sdk.trigger("mem::remember", { content }),
      sdk.trigger("mem::remember", { content: content + " nu" }),
    ]);
    const rows = await kv.list<Memory>("mem:memories");
    expect(rows).toHaveLength(2);
    expect(rows.filter((m) => m.isLatest !== false)).toHaveLength(1);
  });
});
