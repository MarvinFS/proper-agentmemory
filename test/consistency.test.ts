import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { getAllTools } from "../src/mcp/tools-registry.js";
import { registerRestRoutes, getRestEndpointCount } from "../src/http/api.js";
import { registerMaintenanceFunctions } from "../src/functions/maintenance.js";
import { VERSION } from "../src/version.js";
import { mockSdk } from "./helpers/mocks.js";

const ROOT = join(import.meta.dirname, "..");
const EXPECTED_TOOL_COUNT = 5;

function readText(relativePath: string): string {
  return readFileSync(join(ROOT, relativePath), "utf-8");
}

// Registered API routes plus /backup (src/functions/maintenance.ts), counted by
// registering them against a stub SDK.
function registeredEndpoints() {
  const sdk = mockSdk() as unknown as Parameters<typeof registerRestRoutes>[0];
  registerRestRoutes(sdk);
  registerMaintenanceFunctions(sdk, { path: "/tmp/agentmemory.sqlite" } as Parameters<typeof registerMaintenanceFunctions>[1]);
  const actual = [...(sdk as unknown as ReturnType<typeof mockSdk>).routes.keys()]
    .map((key) => key.replace("/agentmemory/", "")).sort();
  const documented = [...readText("README.md").matchAll(/^\| `((?:GET|POST|DELETE) [^`]+)` \|/gm)].map((m) => m[1]).sort();
  return { actual, documented, count: getRestEndpointCount() };
}

describe("Consistency checks", () => {
  const toolCount = getAllTools().length;
  const { count: restEndpointCount, actual, documented } = registeredEndpoints();

  it("version.ts matches package.json", () => {
    const pkg = JSON.parse(readText("package.json"));
    expect(VERSION).toBe(pkg.version);
  });

  it("registry exposes the expected number of tools", () => {
    expect(toolCount).toBe(EXPECTED_TOOL_COUNT);
  });

  it("README mentions correct MCP tool count", () => {
    const readme = readText("README.md");
    const toolCountPattern = new RegExp(`${toolCount}\\s+MCP tools`);
    expect(readme).toMatch(toolCountPattern);
  });

  it("documented REST endpoint counts match registered API paths", () => {
    const readme = readText("README.md");
    const agents = readText("AGENTS.md");

    expect(actual).toEqual(documented);
    expect(actual).toHaveLength(restEndpointCount);
    const tools = [...readme.matchAll(/^\| `(memory_\w+)` \|/gm)].map((m) => m[1]).sort();
    expect(tools).toEqual(getAllTools().map((t) => t.name).sort());
    expect(readme).toContain(`${restEndpointCount} endpoints on port`);
    expect(agents).toContain(`${restEndpointCount} REST endpoints`);
  });

  it("all tool names are unique", () => {
    const tools = getAllTools();
    const names = new Set(tools.map((t) => t.name));
    expect(names.size).toBe(tools.length);
  });

  it("all tools have name, description, and inputSchema", () => {
    for (const tool of getAllTools()) {
      expect(tool.name).toBeTruthy();
      expect(tool.description).toBeTruthy();
      expect(tool.inputSchema).toBeDefined();
      expect(tool.inputSchema.type).toBe("object");
    }
  });

  it("memory_smart_search description documents compact lesson truncation and lsn_* expandIds", () => {
    const tool = getAllTools().find((t) => t.name === "memory_smart_search");
    expect(tool).toBeDefined();
    expect(tool!.description).toMatch(/600 chars/);
    expect(tool!.description).toContain("lsn_*");
    expect(tool!.description).toContain("mem_*");
    expect(tool!.description).toContain("expandIds");
  });

  it("memory_save schema and description document supersedesId", () => {
    const tool = getAllTools().find((t) => t.name === "memory_save");
    expect(tool).toBeDefined();
    expect(tool!.description).toContain("supersedesId");
    expect(tool!.inputSchema.properties.supersedesId).toMatchObject({
      type: "string",
      description: expect.stringContaining("mem_*"),
    });
  });

  it("every tool carries MCP annotations, and only memory_delete and memory_save are destructive", () => {
    const tools = getAllTools();
    for (const tool of tools) {
      expect(tool.annotations).toMatchObject({
        readOnlyHint: expect.any(Boolean),
        destructiveHint: expect.any(Boolean),
        idempotentHint: expect.any(Boolean),
        openWorldHint: false,
      });
    }
    expect(tools.filter((t) => t.annotations.destructiveHint).map((t) => t.name).sort()).toEqual([
      "memory_delete",
      "memory_save",
    ]);
    expect(tools.filter((t) => t.annotations.readOnlyHint).map((t) => t.name).sort()).toEqual([
      "memory_diagnose",
      "memory_smart_search",
    ]);
  });

  it("lists agentId on save, smart_search and delete only in isolated mode", () => {
    const prev = process.env["AGENTMEMORY_AGENT_SCOPE"];
    try {
      delete process.env["AGENTMEMORY_AGENT_SCOPE"];
      expect(getAllTools().filter((t) => "agentId" in t.inputSchema.properties)).toEqual([]);

      process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
      expect(
        getAllTools()
          .filter((t) => "agentId" in t.inputSchema.properties)
          .map((t) => t.name)
          .sort(),
      ).toEqual(["memory_delete", "memory_save", "memory_smart_search"]);
    } finally {
      if (prev === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
      else process.env["AGENTMEMORY_AGENT_SCOPE"] = prev;
    }
  });
});
