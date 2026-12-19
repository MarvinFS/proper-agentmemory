import { describe, it, expect, afterEach, vi } from "vitest";

import { recordAudit } from "../src/functions/audit.js";

// These tests read what the real logger writes to stderr.
vi.unmock("../src/logger.js");

function capture(): string[] {
  const out: string[] = [];
  vi.spyOn(process.stderr, "write").mockImplementation(((chunk: unknown) => {
    out.push(String(chunk));
    return true;
  }) as never);
  return out;
}

// The entry is `[agentmemory] audit <operation> <json>`.
const parse = (line: string) => {
  const m = /^\[agentmemory\] audit (\S+) (\{.*\})\n$/.exec(line);
  expect(m).not.toBeNull();
  return { operation: m![1], fields: JSON.parse(m![2]) };
};

describe("recordAudit", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    delete process.env.AGENTMEMORY_LOG_LEVEL;
  });

  it("writes one journal line with the function, the ids and the details", () => {
    const out = capture();
    recordAudit("delete", "mem::governance-delete", ["mem_1", "mem_2"], { count: 2 });

    expect(out).toHaveLength(1);
    const { operation, fields } = parse(out[0]);
    expect(operation).toBe("delete");
    expect(fields).toEqual({
      auditId: expect.stringMatching(/^aud_/),
      functionId: "mem::governance-delete",
      targetIds: ["mem_1", "mem_2"],
      targetCount: 2,
      details: { count: 2 },
    });
  });

  it("names a lesson delete and defaults the details to an empty object", () => {
    const out = capture();
    recordAudit("lesson_delete", "mem::lesson-delete", ["lsn_1"]);

    const { operation, fields } = parse(out[0]);
    expect(operation).toBe("lesson_delete");
    expect(fields).toMatchObject({ targetIds: ["lsn_1"], targetCount: 1, details: {} });
  });

  it("is written at any log level", () => {
    process.env.AGENTMEMORY_LOG_LEVEL = "off";
    const out = capture();
    recordAudit("delete", "mem::auto-forget", ["mem_3"], { reason: "idle" });

    expect(out).toHaveLength(1);
  });
});
