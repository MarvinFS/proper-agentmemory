import { isAgentScopeIsolated } from "../config.js";

export type ToolName =
  | "memory_smart_search"
  | "memory_save"
  | "memory_lesson_save"
  | "memory_delete"
  | "memory_diagnose";

type McpToolDef = {
  name: ToolName;
  description: string;
  inputSchema: {
    type: "object";
    properties: Record<string, { type: string; description: string }>;
    required?: string[];
  };
  annotations: {
    readOnlyHint: boolean;
    destructiveHint: boolean;
    idempotentHint: boolean;
    openWorldHint: boolean;
  };
};

// memory_smart_search stays READ although it writes the access log: that is
// bookkeeping, and it can only extend how long a memory is kept.
const READ = { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false };
const WRITE = { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false };
// A save can replace a near-duplicate, which the weekly job later deletes, so
// it is not an "only additive" update in the MCP sense.
const REPLACE = { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false };
const DELETE = { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false };

const AGENT_ID_PROP: Partial<Record<ToolName, { type: string; description: string }>> = {
  memory_smart_search: {
    type: "string",
    description:
      'Cooperative agent scope (not access control). Defaults to AGENT_ID when set; pass "*" to search across all agents.',
  },
  memory_save: {
    type: "string",
    description:
      'Cooperative agent tag for this memory (not access control). Defaults to AGENT_ID when set; "*" is refused.',
  },
  memory_delete: {
    type: "string",
    description:
      'Cooperative agent scope for memory deletes (not access control; lessons carry no agentId). Defaults to AGENT_ID when set; pass "*" to delete across all agents.',
  },
};

const SHARED_TOOLS: McpToolDef[] = [
  {
    name: "memory_smart_search",
    description:
      "Hybrid semantic+keyword search over memories and lessons. Returns compact hits; pass expandIds instead of a query to get those memories (mem_) and lessons (lsn_) in full. Compact lessons are truncated at 600 chars (...); include relevant truncated lsn_* IDs alongside mem_* IDs in the same expandIds call.",
    annotations: READ,
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Search query (required unless expandIds is given)" },
        expandIds: {
          type: "string",
          description: "Comma-separated memory (mem_) and lesson (lsn_) IDs to return in full (up to 20); lessons come back in their own lessons list",
        },
        limit: { type: "number", description: "Max results (default 10)" },
      },
    },
  },
  {
    name: "memory_save",
    description:
      "Explicitly save an important insight, decision, or pattern to long-term memory. Pass supersedesId to replace an existing mem_* row atomically when updating a living summary or state.",
    annotations: REPLACE,
    inputSchema: {
      type: "object",
      properties: {
        content: {
          type: "string",
          description: "The insight or decision to remember",
        },
        type: {
          type: "string",
          description:
            "Memory type: pattern, preference, architecture, bug, workflow, or fact",
        },
        concepts: {
          type: "string",
          description: "Comma-separated key concepts",
        },
        files: {
          type: "string",
          description: "Comma-separated relevant file paths",
        },
        project: {
          type: "string",
          description:
            "Optional project slug this memory belongs to. A save never replaces a similar " +
            "memory that belongs to a different project.",
        },
        supersedesId: {
          type: "string",
          description:
            "Optional existing mem_* ID to supersede atomically when updating a living summary/state, " +
            "bypassing the similarity threshold.",
        },
      },
      required: ["content"],
    },
  },
  {
    name: "memory_lesson_save",
    description:
      "Save a lesson learned from this session. Saving the same content again strengthens the existing lesson.",
    annotations: WRITE,
    inputSchema: {
      type: "object",
      properties: {
        content: {
          type: "string",
          description: "The lesson learned (what worked, what to avoid, when to use X approach)",
        },
        context: {
          type: "string",
          description: "When/where this lesson applies",
        },
        confidence: {
          type: "number",
          description: "Initial confidence 0.0-1.0 (default 0.5)",
        },
        project: { type: "string", description: "Project this lesson is about" },
        tags: { type: "string", description: "Comma-separated tags" },
      },
      required: ["content"],
    },
  },
  {
    name: "memory_delete",
    description:
      "Delete memories (mem_...) or lessons (lsn_...) by id, with an audit trail. Lessons are soft-deleted.",
    annotations: DELETE,
    inputSchema: {
      type: "object",
      properties: {
        ids: {
          type: "string",
          description: "Ids to delete, comma-separated",
        },
        reason: { type: "string", description: "Reason for deletion" },
      },
      required: ["ids"],
    },
  },
  {
    name: "memory_diagnose",
    description:
      "Run health checks over memories, lessons and the search index (BM25 readiness, vector fill state). Identifies inconsistent supersession state and bad lesson confidence.",
    annotations: READ,
    inputSchema: {
      type: "object",
      properties: {
        categories: {
          type: "string",
          description: "Comma-separated categories to check (default all)",
        },
      },
    },
  },
];

const ISOLATED_TOOLS: McpToolDef[] = SHARED_TOOLS.map((tool) => {
  const agentId = AGENT_ID_PROP[tool.name];
  if (!agentId) return tool;
  return {
    ...tool,
    inputSchema: {
      ...tool.inputSchema,
      properties: { ...tool.inputSchema.properties, agentId },
    },
  };
});

// Chosen per call from AGENTMEMORY_AGENT_SCOPE so tests can flip the variable
// without re-importing the module.
export function getAllTools(): McpToolDef[] {
  return isAgentScopeIsolated() ? ISOLATED_TOOLS : SHARED_TOOLS;
}

export const ALL_TOOL_NAMES: readonly ToolName[] = SHARED_TOOLS.map((t) => t.name);

const TOOL_NAMES: ReadonlySet<string> = new Set(ALL_TOOL_NAMES);

export function isKnownTool(name: unknown): name is ToolName {
  return typeof name === "string" && TOOL_NAMES.has(name);
}
