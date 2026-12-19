import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { SearchIndex, tokenize } from "../src/state/search-index.js";
import { memoryToObservation, MEMORY_SESSION } from "../src/state/memory-utils.js";
import { makeMemory } from "./helpers/mocks.js";
import { stem } from "../src/state/stemmer.js";
import type { CompressedObservation } from "../src/types.js";

it("projects the body into both BM25 fields and preserves the legacy session", () => {
  const memory = makeMemory();
  expect(memoryToObservation(memory)).toMatchObject({
    sessionId: MEMORY_SESSION, facts: [memory.content], narrative: memory.content,
  });
  expect(memoryToObservation({ ...memory, sessionIds: ["first", "second"] }).sessionId).toBe("first");
});

function makeObs(
  overrides: Partial<CompressedObservation> = {},
): CompressedObservation {
  return {
    id: "obs_1",
    sessionId: "ses_1",
    timestamp: new Date().toISOString(),
    title: "Edit auth middleware",
    facts: ["Added token check"],
    narrative: "Modified the auth middleware to validate JWT tokens",
    concepts: ["authentication", "jwt"],
    files: ["src/middleware/auth.ts"],
    ...overrides,
  };
}

describe("SearchIndex", () => {
  let index: SearchIndex;

  beforeEach(() => {
    index = new SearchIndex();
  });

  it("starts empty", () => {
    expect(index.size).toBe(0);
  });

  it("adds and finds observations", () => {
    index.add(makeObs());
    expect(index.size).toBe(1);
    const results = index.search("auth");
    expect(results.length).toBe(1);
    expect(results[0].obsId).toBe("obs_1");
  });

  it("returns empty for no matches", () => {
    index.add(makeObs());
    expect(index.search("database")).toEqual([]);
  });

  it("scores exact matches higher than prefix matches", () => {
    index.add(
      makeObs({
        id: "obs_exact",
        title: "redis cache",
        narrative: "Set up redis caching layer",
        concepts: ["redis"],
        facts: ["Added redis"],
        files: ["src/redis.ts"],
      }),
    );
    index.add(
      makeObs({
        id: "obs_prefix",
        title: "redistool handler",
        narrative: "Set up redistool for ops",
        concepts: ["redistool"],
        facts: ["Added redistool"],
        files: ["src/redistool.ts"],
      }),
    );
    const results = index.search("redis");
    const exact = results.find((r) => r.obsId === "obs_exact");
    const prefix = results.find((r) => r.obsId === "obs_prefix");
    expect(exact).toBeDefined();
    expect(prefix).toBeDefined();
    expect(exact!.score).toBeGreaterThanOrEqual(prefix!.score);
  });

  it("respects limit", () => {
    for (let i = 0; i < 30; i++) {
      index.add(makeObs({ id: `obs_${i}`, title: `auth feature ${i}` }));
    }
    expect(index.search("auth", 5).length).toBe(5);
  });

  it("clears the index", () => {
    index.add(makeObs());
    index.clear();
    expect(index.size).toBe(0);
    expect(index.search("auth")).toEqual([]);
  });

  // Regression coverage: deleted docs must not keep occupying result
  // slots after remove(). Without remove(), a limit-capped search can
  // return fewer live results than requested because the slot is held
  // by a doc that no longer exists in storage.
  describe("remove", () => {
    it("drops a removed doc from search results", () => {
      index.add(makeObs({ id: "obs_a", title: "jose for JWT" }));
      index.add(
        makeObs({ id: "obs_b", title: "JWT tokens expire after 30 minutes" }),
      );
      expect(index.search("jose jwt", 1)[0].obsId).toBe("obs_a");

      index.remove("obs_a");

      // With limit=1, the survivor must now surface instead of getting
      // masked by the deleted doc's slot.
      const after = index.search("jose jwt", 1);
      expect(after).toHaveLength(1);
      expect(after[0].obsId).toBe("obs_b");
      expect(index.size).toBe(1);
    });

    it("is a no-op for unknown ids", () => {
      index.add(makeObs({ id: "obs_a" }));
      expect(() => index.remove("does_not_exist")).not.toThrow();
      expect(index.size).toBe(1);
      expect(index.search("auth")).toHaveLength(1);
    });

    it("cleans up empty posting lists and the prefix cache", () => {
      // unique_concept_xyz appears only in obs_a. After removing obs_a,
      // a prefix search for "unique_" must NOT surface it from the
      // sortedTerms cache.
      index.add(
        makeObs({
          id: "obs_a",
          concepts: ["unique_concept_xyz"],
        }),
      );
      index.add(makeObs({ id: "obs_b", title: "completely different" }));
      // Prime the sortedTerms cache.
      expect(index.search("unique_")).toHaveLength(1);

      index.remove("obs_a");

      expect(index.search("unique_concept_xyz")).toEqual([]);
      expect(index.search("unique_")).toEqual([]);
    });

    it("keeps scoring consistent after add/remove/add cycles", () => {
      // totalDocLength bookkeeping desync would skew BM25 normalization
      // (docLen / avgDocLen). Round-trip add → remove → re-add and
      // confirm size + retrievability hold.
      const obs = makeObs({ id: "obs_a" });
      index.add(obs);
      expect(index.size).toBe(1);
      index.remove("obs_a");
      expect(index.size).toBe(0);
      index.add(obs);
      expect(index.size).toBe(1);
      expect(index.search("auth")[0].obsId).toBe("obs_a");
    });

    it("prefix search sees a term added after the prefix list was primed", () => {
      index.add(makeObs({ id: "obs_a", concepts: ["unique_alpha"] }));
      expect(index.search("unique_")).toHaveLength(1);

      index.add(makeObs({ id: "obs_b", title: "other", concepts: ["unique_beta"] }));

      expect(index.search("unique_").map((r) => r.obsId).sort()).toEqual(["obs_a", "obs_b"]);
    });

    it("drops a newly added term removed before the next search from pendingTerms", () => {
      index.add(makeObs({ id: "obs_a", concepts: ["pending_alpha"] }));
      expect(index.search("pending_")).toHaveLength(1);

      index.add(makeObs({ id: "obs_b", title: "temp", concepts: ["pending_ephemeral"] }));
      index.remove("obs_b");
      index.add(makeObs({ id: "obs_c", title: "kept", concepts: ["pending_gamma"] }));

      expect(index.search("pending_ephem")).toEqual([]);
      expect(index.search("pending_").map((r) => r.obsId).sort()).toEqual(["obs_a", "obs_c"]);
    });
  });

  it("returns empty for empty query", () => {
    index.add(makeObs());
    expect(index.search("")).toEqual([]);
  });

  it("searches across multiple fields", () => {
    index.add(
      makeObs({ id: "obs_file", title: "something", files: ["auth.ts"] }),
    );
    expect(index.search("auth").length).toBe(1);
  });

  it("handles multiple query terms", () => {
    index.add(
      makeObs({
        id: "obs_both",
        title: "redis cache",
        narrative: "Set up redis and cache layer",
        concepts: ["redis", "cache"],
        facts: ["Added caching"],
        files: ["src/cache.ts"],
      }),
    );
    index.add(
      makeObs({
        id: "obs_one",
        title: "redis only",
        narrative: "Set up redis connection",
        concepts: ["redis"],
        facts: ["Added redis"],
        files: ["src/redis.ts"],
      }),
    );
    const results = index.search("redis cache");
    expect(results[0].obsId).toBe("obs_both");
    expect(results[0].score).toBeGreaterThan(results[1].score);
  });

  it("indexes and finds non-ASCII (Greek) text", () => {
    index.add(
      makeObs({
        id: "obs_greek",
        title: "Προβολή μνήμης",
        narrative: "Δοκιμάζουμε αναζήτηση σε ελληνικά",
        concepts: ["δοκιμή", "μνήμη"],
      }),
    );
    const results = index.search("μνήμη");
    expect(results.length).toBe(1);
    expect(results[0].obsId).toBe("obs_greek");
  });

  it("tokenizes mixed ASCII and non-ASCII (Greek) queries", () => {
    index.add(
      makeObs({
        id: "obs_mixed",
        title: "JWT middleware ρύθμιση",
        narrative: "Configured JWT with ελληνικά σχόλια",
        concepts: ["auth", "jwt", "ρύθμιση"],
      }),
    );
    const results = index.search("JWT ρύθμιση");
    expect(results.length).toBe(1);
    expect(results[0].obsId).toBe("obs_mixed");
  });

  it("indexes Chinese (Han) text as character bigrams", () => {
    index.add(
      makeObs({
        id: "obs_zh",
        title: "项目记忆存储",
        narrative: "我们正在测试中文分词",
        concepts: ["项目", "记忆"],
      }),
    );
    const results = index.search("项目");
    expect(results.length).toBeGreaterThan(0);
    const hit = results.find((r) => r.obsId === "obs_zh");
    expect(hit).toBeDefined();
    expect(hit!.score).toBeGreaterThan(0);
  });

  it("indexes Japanese (kana + kanji) text as character bigrams", () => {
    index.add(
      makeObs({
        id: "obs_ja",
        title: "プロジェクト記憶",
        narrative: "日本語の分かち書きをテストしています",
        concepts: ["プロジェクト", "記憶"],
      }),
    );
    const results = index.search("プロジェクト");
    expect(results.length).toBeGreaterThan(0);
    const hit = results.find((r) => r.obsId === "obs_ja");
    expect(hit).toBeDefined();
    expect(hit!.score).toBeGreaterThan(0);
  });

  it("indexes Korean (Hangul) syllable blocks as character bigrams", () => {
    index.add(
      makeObs({
        id: "obs_ko",
        title: "프로젝트 메모리 저장소",
        narrative: "한국어 검색을 테스트합니다",
        concepts: ["프로젝트", "메모리"],
      }),
    );
    const results = index.search("메모리");
    expect(results.length).toBeGreaterThan(0);
    const hit = results.find((r) => r.obsId === "obs_ko");
    expect(hit).toBeDefined();
    expect(hit!.score).toBeGreaterThan(0);
  });

  it("preserves source order across mixed CJK and non-CJK runs", () => {
    expect(tokenize("hello 项目 world")).toEqual(["hello", "项目", "world"]);
    expect(tokenize("abc 메모리 def 项目 ghi")).toEqual([
      "abc",
      "메모",
      "모리",
      "def",
      "项目",
      "ghi",
    ]);
    expect(tokenize("leading 项目")).toEqual([stem("leading"), "项目"]);
    expect(tokenize("项目 trailing")).toEqual(["项目", stem("trailing")]);
    expect(tokenize("hello世界world")).toEqual(["hello", "世界", "world"]);
  });

  it("matches a two-character CJK word inside a longer run, and no other word", () => {
    index.add(titleOnlyDoc("zh_a", "北京大学"));
    index.add(titleOnlyDoc("zh_b", "上海交通"));
    expect(index.search("大学").map((r) => r.obsId)).toEqual(["zh_a"]);
    expect(index.search("北京大学").map((r) => r.obsId)).toEqual(["zh_a"]);
    expect(index.search("上海").map((r) => r.obsId)).toEqual(["zh_b"]);
    expect(index.search("海交").map((r) => r.obsId)).toEqual(["zh_b"]);
    expect(index.search("北京交通")).toHaveLength(2);
    expect(ids(index, "北京大学")).toEqual(["zh_a"]);
  });

  it("indexes a one-character CJK run, and ranks it above a bigram it only prefixes", () => {
    index.add(titleOnlyDoc("one", "a 学 b"));
    index.add(titleOnlyDoc("two", "学习"));
    expect(tokenize("学")).toEqual(["学"]);
    const hits = index.search("学");
    expect(hits.map((r) => r.obsId)).toEqual(["one", "two"]);
    expect(hits[0].score).toBeGreaterThan(hits[1].score);
  });
});

function titleOnlyDoc(id: string, text: string): CompressedObservation {
  return {
    id,
    sessionId: "lesson",
    timestamp: "2026-01-01T00:00:00Z",
    title: text,
    facts: [],
    narrative: "",
    concepts: [],
    files: [],
  };
}

function ids(index: SearchIndex, query: string): string[] {
  return [...index.coveringDocs(query)].sort();
}

describe("SearchIndex.coveringDocs", () => {
  function corpus() {
    const index = new SearchIndex();
    index.add(titleOnlyDoc("a", "the quartz agent refuses the token"));
    index.add(titleOnlyDoc("b", "rotate the quartz password yearly"));
    index.add(titleOnlyDoc("c", "database migrations need a rollback"));
    return index;
  }

  it("returns only documents holding every query token", () => {
    expect(ids(corpus(), "quartz token")).toEqual(["a"]);
    expect(ids(corpus(), "quartz")).toEqual(["a", "b"]);
    expect(ids(corpus(), "quartz rollback")).toEqual([]);
  });

  it("is empty when the query has no usable token", () => {
    expect(ids(corpus(), "")).toEqual([]);
    expect(ids(corpus(), "   ")).toEqual([]);
    expect(ids(corpus(), "a ! ?")).toEqual([]);
  });

  it("does not match the document type, which is no term", () => {
    expect(ids(corpus(), "decision")).toEqual([]);
  });

  it("accepts a token of length >= 4 as a prefix of an indexed term", () => {
    expect(ids(corpus(), "quar")).toEqual(["a", "b"]);
    expect(ids(corpus(), "migrat")).toEqual(["c"]);
  });

  it("uses exact lookup for short tokens (< 4 chars) without prefix expansion", () => {
    const index = new SearchIndex();
    index.add(titleOnlyDoc("pr_exact", "willow branch carries open PRs"));
    index.add(titleOnlyDoc("proximity", "proximity cluster backup notes"));
    index.add(titleOnlyDoc("project", "project layout documentation"));
    index.add(titleOnlyDoc("proxy", "proxy timeout setting"));

    // "PRs" stems to "pr" (2 chars): exact match only, must not sweep in pr* words.
    expect(ids(index, "PRs")).toEqual(["pr_exact"]);
    expect(ids(index, "pr")).toEqual(["pr_exact"]);
    // 3-char token "pro" also uses exact lookup only.
    expect(ids(index, "pro")).toEqual([]);
    // 4+ char prefix still expands as before.
    expect(ids(index, "prox")).toEqual(["proximity", "proxy"]);
  });

  it("does not expand synonyms, though search does", () => {
    const index = corpus();
    expect(index.search("db", 10).map((h) => h.obsId)).toEqual(["c"]);
    expect(ids(index, "db")).toEqual([]);
  });

  it("follows additions and removals", () => {
    const index = corpus();
    index.add(titleOnlyDoc("d", "another quartz token note"));
    expect(ids(index, "quartz token")).toEqual(["a", "d"]);
    index.remove("a");
    expect(ids(index, "quartz token")).toEqual(["d"]);
  });
});

describe("SearchIndex.rareTokenOverlapDocs", () => {
  it("matches documents sharing at least minMatches rare query tokens, excluding high-df terms", () => {
    const index = new SearchIndex();
    index.add(titleOnlyDoc("color_panel", "common word svg gradient color panel"));
    index.add(titleOnlyDoc("one_rare", "common word svg unrelated"));
    index.add(titleOnlyDoc("only_common", "common word alpha beta"));
    index.add(titleOnlyDoc("extra", "common word gamma"));

    // "common" and "word" appear in 4 docs (df > 2); "svg", "gradient", "fast", "clone" have df <= 2.
    const hits = [...index.rareTokenOverlapDocs("common word svg gradient capacity", 2, 2)].sort();
    expect(hits).toEqual(["color_panel"]);
  });

  it("ignores 1-2 digit tokens so split ISO dates cannot fabricate multi-token overlap", () => {
    const index = new SearchIndex();
    index.add(titleOnlyDoc("dated", "event logged on 2026-11-24 and 2026-11-26"));
    expect([...index.rareTokenOverlapDocs("telemetry 2026-11-26 2026-11-25 2026-11-24", 10, 2)]).toEqual([]);
  });

  it("returns empty when maxDf is 0 or query has fewer than minMatches eligible tokens", () => {
    const index = new SearchIndex();
    index.add(titleOnlyDoc("a", "svg gradient"));
    expect([...index.rareTokenOverlapDocs("svg gradient", 0, 2)]).toEqual([]);
    expect([...index.rareTokenOverlapDocs("svg", 10, 2)]).toEqual([]);
  });

  it("does not drop short acronyms (< 4 chars) when > maxDf docs share their prefix", () => {
    const index = new SearchIndex();
    index.add(titleOnlyDoc("willow_prs", "willow branch tracks open PRs cleanly"));
    const words = ["proximity", "project", "production", "process", "proxy"];
    for (let i = 0; i < 55; i++) {
      index.add(titleOnlyDoc(`filler_${i}`, `note ${i} about ${words[i % words.length]} cluster`));
    }

    // "PRs" stems to "pr" (2 chars). Without the < 4 exact-lookup guard, prefix
    // expansion would sweep in all 55 filler docs, pushing df("pr") > 50 and
    // leaving only 1 rare token ("willow") so minMatches=2 would fail.
    const hits = [
      ...index.rareTokenOverlapDocs(
        "willow feature-willow PRs carried a11ce01 origin/main c0ffee2",
        50,
        2,
      ),
    ];
    expect(hits).toEqual(["willow_prs"]);
  });
});

function narrativeObs(
  id: string,
  narrative: string,
  overrides: Partial<CompressedObservation> = {},
): CompressedObservation {
  return {
    id,
    sessionId: "ses_1",
    timestamp: new Date().toISOString(),
    title: id,
    facts: [],
    narrative,
    concepts: [],
    files: [],
    ...overrides,
  };
}

describe("SearchIndex re-add does not corrupt avgDocLen", () => {
  // The corruption is INVISIBLE when you look only at the re-added
  // document: `entries.set` overwrites its termCount correctly. What
  // breaks is `totalDocLength`, which is shared — so the damage shows up
  // on an unrelated third document's score. Hence the control doc.
  it("leaves an unrelated document's score unchanged after a re-add", () => {
    const long = narrativeObs("obs_long", "alpha ".repeat(200).trim());
    const control = narrativeObs("obs_control", "beta gamma delta");
    const filler = narrativeObs("obs_filler", "epsilon zeta eta theta iota kappa");

    const clean = new SearchIndex();
    clean.add(long);
    clean.add(control);
    clean.add(filler);
    const expected = clean.search("beta gamma", 5).find((r) => r.obsId === "obs_control")!;

    const dirty = new SearchIndex();
    dirty.add(long);
    dirty.add(long); // same id, second time
    dirty.add(long); // and a third
    dirty.add(control);
    dirty.add(filler);
    const actual = dirty.search("beta gamma", 5).find((r) => r.obsId === "obs_control")!;

    expect(dirty.size).toBe(clean.size);
    expect(actual.score).toBe(expected.score);
  });

  it("a re-add replaces rather than duplicates the document's own postings", () => {
    const idx = new SearchIndex();
    idx.add(narrativeObs("obs_1", "original narrative about postgres"));
    idx.add(narrativeObs("obs_1", "replacement narrative about redis"));

    expect(idx.size).toBe(1);
    expect(idx.search("postgres", 5)).toHaveLength(0);
    expect(idx.search("redis", 5).map((r) => r.obsId)).toEqual(["obs_1"]);
  });
});

// Filler so idf and avgDocLen are not degenerate — with a 2-document corpus
// every idf collapses and the effect under test is invisible.
function fillerIndex(): SearchIndex {
  const idx = new SearchIndex();
  for (let i = 0; i < 200; i++) {
    idx.add(
      narrativeObs(
        `obs_filler_${i}`,
        `Filler observation ${i} concerning servers, disks, networks and backups.`,
      ),
    );
  }
  return idx;
}

const scoreOf = (idx: SearchIndex, id: string, q: string) =>
  idx.search(q, 50).find((h) => h.obsId === id)?.score ?? 0;

const tagList = (n: number) =>
  `available tags: ${Array.from({ length: n }, (_, i) => `v1.${i}.0`).join(" ")}`;

describe("SearchIndex prefix expansion is bounded", () => {
  it("does not grow without bound as distinct prefix siblings are added", () => {
    // The defect: each distinct term sharing the query prefix ("v1" matching
    // v1.0.0, v1.1.0, ...) added its own full BM25 contribution, so a tag
    // list outscored every exact match. 80 siblings measured 110.01 against
    // a ~22 single-term ceiling of idf_max * (k1 + 1).
    const few = fillerIndex();
    few.add(narrativeObs("obs_tags", tagList(1)));
    const many = fillerIndex();
    many.add(narrativeObs("obs_tags", tagList(80)));

    const oneSibling = scoreOf(few, "obs_tags", "v1");
    const manySiblings = scoreOf(many, "obs_tags", "v1");

    expect(manySiblings).toBeLessThanOrEqual(oneSibling);
    // Hard ceiling: idf is bounded by log(N + 1) and the prefix leg carries a
    // deliberate 0.5 damping factor, so one query term can never exceed this.
    const ceiling = Math.log(201 + 1) * 0.5 * (1.2 + 1);
    expect(manySiblings).toBeLessThan(ceiling);
  });

  it("keeps a prefix-only match below a genuine exact match", () => {
    const idx = fillerIndex();
    idx.add(narrativeObs("obs_tags", tagList(40)));
    idx.add(narrativeObs("obs_exact", "This document is about v1 and nothing else."));

    expect(scoreOf(idx, "obs_exact", "v1")).toBeGreaterThan(
      scoreOf(idx, "obs_tags", "v1"),
    );
  });

  it("leaves exact-term tf saturation untouched", () => {
    // Guards the blast radius: the fix must change prefix handling only. An
    // exact term repeated N times still saturates in tf exactly as before.
    const idx = fillerIndex();
    idx.add(narrativeObs("obs_rep", `tags: ${Array(80).fill("v1").join(" ")}`));

    const score = scoreOf(idx, "obs_rep", "v1");
    expect(score).toBeGreaterThan(9);
    expect(score).toBeLessThan(12);
  });

});

describe("SearchIndex incremental prefix terms", () => {
  function wordsDoc(id: string, words: string): CompressedObservation {
    return {
      id,
      sessionId: "memory",
      timestamp: "2026-01-01T00:00:00.000Z",
      title: words,
      facts: [],
      narrative: words,
      concepts: [],
      files: [],
    } as CompressedObservation;
  }
  const queries = ["ind", "deploy", "conf", "v1", "migr"];

  it("matches a fresh index after interleaved adds, removes and searches", () => {
    const live = new SearchIndex();
    const final = new Map<string, CompressedObservation>();
    const put = (d: CompressedObservation) => {
      live.add(d);
      final.set(d.id, d);
    };
    const drop = (id: string) => {
      live.remove(id);
      final.delete(id);
    };

    for (let i = 0; i < 40; i++) put(wordsDoc(`d${i}`, `indexing deployment v1.${i}.0 config${i % 7}`));
    live.search("ind", 50);
    for (let i = 0; i < 30; i++) drop(`d${i}`);
    live.search("deploy", 50);
    for (let i = 40; i < 55; i++) put(wordsDoc(`d${i}`, `indexes deployer migration${i} configure`));
    put(wordsDoc("d45", "migrations v1.99.0 configuration"));
    drop("d50");

    const fresh = new SearchIndex();
    for (const d of final.values()) fresh.add(d);

    for (const q of queries) {
      expect(live.search(q, 100)).toEqual(fresh.search(q, 100));
    }
  });
});

describe("stem() memo", () => {
  it("returns the same stem on repeated calls and leaves short words alone", () => {
    const words = ["running", "connections", "happiness", "relational", "caresses", "ok", "agentmemory"];
    const first = words.map(stem);
    const second = words.map(stem);
    expect(second).toEqual(first);
    expect(stem("running")).toBe("run");
    // The detached key copy must not alter code units: a lone surrogate comes back as is.
    expect(stem("\uD800")).toBe("\uD800");
    expect(stem("abc\uD800def")).toBe("abc\uD800def");
    expect(stem("ok")).toBe("ok");
  });
});

describe("tokenize", () => {
  it("drops the full stop, slash and backslash at the edge of a word and keeps them inside", () => {
    expect(tokenize("end.")).toEqual(["end"]);
    expect(tokenize("the end. then more")).toEqual(["the", "end", "then", "more"]);
    expect(tokenize("e.g.")).toEqual(["e.g"]);
    expect(tokenize("...")).toEqual([]);
    expect(tokenize("v0.9.33")).toEqual(["v0.9.33"]);
    expect(tokenize("path/to/file.ts")).toEqual(["path/to/file.ts"]);
    expect(tokenize("/usr/bin/")).toEqual(["usr/bin"]);
    expect(tokenize(String.raw`R:\demo\file.ts`)).toEqual(["demo/file.ts"]);
    expect(tokenize(String.raw`\\host\share\x.txt`)).toEqual(["host/share/x.txt"]);
  });

  it("separates at ] and ^, which used to stay inside a word", () => {
    expect(tokenize("foo]bar")).toEqual(["foo", "bar"]);
    expect(tokenize("foo^bar")).toEqual(["foo", "bar"]);
    expect(tokenize("[xyz]")).toEqual(["xyz"]);
    expect(tokenize("a]b c^d [x]")).toEqual([]);
  });

  it("separates at a hyphen and keeps an underscore", () => {
    expect(tokenize("hello-world")).toEqual(["hello", "world"]);
    expect(tokenize("foo_bar")).toEqual(["foo_bar"]);
  });

  it("separates at other punctuation and drops one-character words", () => {
    expect(tokenize("it's")).toEqual(["it"]);
    expect(tokenize("a,b;c")).toEqual([]);
  });

  it("lowercases and stems", () => {
    expect(tokenize("Running Tests")).toEqual([stem("running"), stem("tests")]);
  });

  it("tokenizes CJK runs into overlapping bigrams, and a lone character as itself", () => {
    expect(tokenize("北京大学")).toEqual(["北京", "京大", "大学"]);
    expect(tokenize("東京に行く")).toEqual(["東京", "京に", "に行", "行く"]);
    expect(tokenize("한국어")).toEqual(["한국", "국어"]);
    expect(tokenize("学")).toEqual(["学"]);
    expect(tokenize("项目。")).toEqual(["项目"]);
    expect(tokenize("项目/文档.")).toEqual(["项目", "文档"]);
  });
});

describe("SearchIndex terms", () => {
  const find = (index: SearchIndex, query: string) => index.search(query, 10).map((r) => r.obsId);

  it("a sentence-final word matches its query exactly, not through prefix expansion", () => {
    const idx = fillerIndex();
    idx.add(narrativeObs("obs_stop", "we reached the end."));
    idx.add(narrativeObs("obs_bare", "we reached the end"));
    const bare = scoreOf(idx, "obs_bare", "end");
    expect(bare).toBeGreaterThan(0);
    expect(scoreOf(idx, "obs_stop", "end")).toBe(bare);
    expect(scoreOf(idx, "obs_stop", "end.")).toBe(bare);
  });

  it("finds the parts of foo]bar, foo^baz and hello-world", () => {
    const idx = new SearchIndex();
    idx.add(titleOnlyDoc("a", "see foo]bar and [xyz] too"));
    idx.add(titleOnlyDoc("b", "foo^baz plus hello-world"));
    expect(find(idx, "bar")).toEqual(["a"]);
    expect(find(idx, "xyz")).toEqual(["a"]);
    expect(find(idx, "baz")).toEqual(["b"]);
    expect(find(idx, "world")).toEqual(["b"]);
  });

  it("keeps a version string and a path whole", () => {
    const idx = new SearchIndex();
    idx.add(titleOnlyDoc("a", "released v0.9.33 today"));
    idx.add(titleOnlyDoc("b", "edit src/state/cjk.ts again"));
    expect(find(idx, "v0.9.33")).toEqual(["a"]);
    expect(find(idx, "src/state/cjk.ts")).toEqual(["b"]);
    expect(idx.coveringDocs("v0.9.33").size).toBe(1);
  });

  it("no document contributes its type as a term", () => {
    const idx = new SearchIndex();
    idx.add(titleOnlyDoc("a", "quartz agent"));
    expect(idx.search("decision")).toEqual([]);
    expect(idx.coveringDocs("decision").size).toBe(0);
    idx.add(titleOnlyDoc("b", "a decision to rotate keys"));
    expect(find(idx, "decision")).toEqual(["b"]);
  });

  it("single-pass tokenization for identical narrative and single fact matches two-pass scores identically", () => {
    const docs: Array<{ id: string; title: string; content: string; concepts: string[]; files: string[] }> = [
      {
        id: "mem_en",
        title: "Rotate TLS keys",
        content: "Running tests on v0.9.33 with hello-world and foo_bar; repeated repeated words.",
        concepts: ["security", "tls"],
        files: ["src/runtime/sdk.ts"],
      },
      {
        id: "mem_paths",
        title: "Windows and POSIX paths",
        content: String.raw`Edit src/state/cjk.ts and R:\demo\file.ts end. Also [xyz] and foo^baz.`,
        concepts: ["paths"],
        files: ["src/state/cjk.ts"],
      },
      {
        id: "mem_cjk_greek",
        title: "混合语言 Προβολή",
        content: "北京大学项目记忆存储与한국어 검색和Δοκιμάζουμε αναζήτηση JWT tokens.",
        concepts: ["项目", "μνήμη"],
        files: [],
      },
    ];

    const singlePass = new SearchIndex();
    const twoPass = new SearchIndex();
    for (const d of docs) {
      singlePass.add({
        id: d.id,
        sessionId: "memory",
        timestamp: "2026-01-01T00:00:00.000Z",
        title: d.title,
        facts: [d.content],
        narrative: d.content,
        concepts: d.concepts,
        files: d.files,
      });
      twoPass.add({
        id: d.id,
        sessionId: "memory",
        timestamp: "2026-01-01T00:00:00.000Z",
        title: d.title,
        facts: [d.content, d.content],
        narrative: "",
        concepts: d.concepts,
        files: d.files,
      });
    }

    for (const q of ["rotate tls", "v0.9.33", "repeated", "src/state/cjk.ts", "北京大学", "한국어", "μνήμη", "foo_bar"]) {
      expect(singlePass.search(q, 10)).toEqual(twoPass.search(q, 10));
      expect([...singlePass.coveringDocs(q)].sort()).toEqual([...twoPass.coveringDocs(q)].sort());
    }
  });
});

describe("SearchIndex filename and path matching", () => {
  it("finds a file by basename or whole path suffix, including Windows queries", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_1", files: ["src/middleware/auth.ts"] }));
    idx.add(makeObs({ id: "obs_other", files: ["src/notmiddleware/auth.ts"] }));
    idx.add(makeObs({ id: "obs_prefix", files: ["src/middleware/auth.tsx", "src/middleware/auth.txt"] }));

    expect(idx.search("auth.ts").map((h) => h.obsId)).toEqual(["obs_1", "obs_other"]);
    for (const q of [
      "middleware/auth.ts",
      "middleware\\auth.ts",
      "src/middleware/auth.ts.",
      "./src/middleware/auth.ts",
    ]) {
      expect(idx.search(q).map((h) => h.obsId), q).toEqual(["obs_1"]);
    }
    expect(idx.search("uth.ts")).toEqual([]);
  });

  it("keeps dotted prefixes searchable without completing file extensions in paths", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_1", narrative: "express.js foo.bar.baz api.users.get .env.local", files: ["src/middleware/auth.ts"] }));
    for (const q of ["express.j", "express.js", "foo.ba", "foo.bar", "api.users", ".env"]) {
      expect(idx.search(q), q).toHaveLength(1);
    }
    expect(idx.search("src/middleware/auth.t")).toEqual([]);
    idx.add(makeObs({ id: "obs_other", files: ["src/middleware/auth.tsx"] }));
    idx.remove("obs_1");
    expect(idx.search("src/middleware/auth.ts")).toEqual([]);
  });

  it("ranks an exact basename ahead of a shorter dotted completion without hiding it", () => {
    const idx = new SearchIndex();
    const blank = { title: "", concepts: [], facts: [], files: [] };
    idx.add(makeObs({ ...blank, id: "prefix", narrative: "auth.tsx" }));
    idx.add(
      makeObs({
        ...blank,
        id: "path",
        narrative: "Detailed change notes ".repeat(80),
        files: ["src/auth.ts"],
      }),
    );

    const hits = idx.search("auth.ts");
    expect(hits.map((h) => h.obsId)).toEqual(["path", "prefix"]);
    expect(hits[0].score).toBeGreaterThan(hits[1].score);
    expect(idx.search("other/auth.ts")).toEqual([]);
  });

  it("keeps bare dotted prefixes searchable alongside matching path basenames", () => {
    const idx = new SearchIndex();
    const queries = ["api.users", "express.j", ".env", "foo.ba"];
    idx.add(makeObs({ id: "obs_prefix", narrative: "api.users.get express.js .env.local foo.bar", files: [] }));
    idx.add(makeObs({ id: "obs_path", title: "", narrative: "", concepts: [], facts: [], files: queries.map((q) => "src/" + q) }));

    for (const q of queries) {
      expect(idx.search(q).map((h) => h.obsId).sort(), q).toEqual(["obs_path", "obs_prefix"]);
    }
    expect(idx.search("src/api.users").map((h) => h.obsId)).toEqual(["obs_path"]);
  });

  it("keeps keywords inside hyphenated filenames without inventing shorter filenames", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_1", files: ["docker-compose.yml", "src\\build-tools\\action-runner.ts"] }));
    for (const q of ["compose", "runner", "tools", "docker-compose.yml", "action-runner.ts"]) {
      expect(idx.search(q), q).toHaveLength(1);
    }
    expect(idx.search("compose.yml")).toEqual([]);
    expect(idx.search("runner.ts")).toEqual([]);
    idx.remove("obs_1");
    expect(idx.search("compose")).toEqual([]);
    expect(idx.search("action-runner.ts")).toEqual([]);
  });

  it("separates hyphenated prose after a dotted name", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ narrative: "Node.js-powered services", files: [] }));
    expect(idx.search("node.js")).toHaveLength(1);
    expect(idx.search("powered")).toHaveLength(1);
  });

  it("keeps mixed-script words searchable alongside literal filenames", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_1", files: ["src/应用.ts"], narrative: "cache.메모리 프로젝트Node.js" }));
    idx.add(makeObs({ id: "obs_other", files: ["src/应用.tsx"], narrative: "", title: "", concepts: [], facts: [] }));
    expect(idx.search("应用")).toHaveLength(2);
    expect(idx.search("应用.ts").map((h) => h.obsId)).toEqual(["obs_1"]);
    expect(idx.search("메모리")).toHaveLength(1);
    expect(idx.search("node.js")).toHaveLength(1);
  });

  it("preserves literal filename extensions and hyphens in prose", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_1", narrative: "Edit C:\\src\\auth-gateway.cs.", files: [] }));
    idx.add(makeObs({ id: "obs_other", narrative: "Edit src/auth-gateway.c and src/gateway.cs.", files: [] }));
    expect(idx.search("auth-gateway.cs").map((h) => h.obsId)).toEqual(["obs_1"]);
    expect(idx.search("src/auth-gateway.c").map((h) => h.obsId)).toEqual(["obs_other"]);
    expect(idx.search("gateway.cs").map((h) => h.obsId)).toEqual(["obs_other"]);
  });

  it("ranks the complete path ahead of longer paths with the same suffix", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_vendor", files: ["vendor/src/auth.ts"] }));
    idx.add(makeObs({ id: "obs_full", files: ["src/auth.ts"] }));
    expect(idx.search("src/auth.ts").map((h) => h.obsId)).toEqual(["obs_full", "obs_vendor"]);
  });

  it("keeps path lookups current on replacement, removal, and clear", () => {
    const idx = new SearchIndex();
    idx.add(makeObs({ id: "obs_1", files: ["src/middleware/auth.ts"] }));
    idx.add(makeObs({ id: "obs_copy", files: ["src/middleware/auth.ts"] }));
    idx.add(makeObs({ id: "obs_1", files: ["src/next.ts"] }));
    expect(idx.search("auth.ts").map((h) => h.obsId)).toEqual(["obs_copy"]);
    expect(idx.search("next.ts").map((h) => h.obsId)).toEqual(["obs_1"]);

    idx.remove("obs_copy");
    expect(idx.search("auth.ts")).toEqual([]);
    expect(idx.search("next.ts")).toHaveLength(1);

    idx.clear();
    idx.add(makeObs({ id: "obs_fresh", files: ["src/middleware/auth.ts"] }));
    expect(idx.search("next.ts")).toEqual([]);
    expect(idx.search("auth.ts").map((h) => h.obsId)).toEqual(["obs_fresh"]);
  });

  it("matches basenames and path suffixes in coveringDocs and rareTokenOverlapDocs", () => {
    const idx = new SearchIndex();
    idx.add(
      makeObs({
        id: "obs_win",
        title: "Timeout fix",
        narrative: "Fixed socket timeout in kv store",
        files: [String.raw`R:\demo\catalog\src\state\search-index.ts`],
      }),
    );
    idx.add(
      makeObs({
        id: "obs_tsx",
        title: "UI component",
        narrative: "Rendered view",
        files: ["src/state/search-index.tsx"],
      }),
    );

    expect([...idx.coveringDocs("search-index.ts")]).toEqual(["obs_win"]);
    expect([...idx.coveringDocs("src/state/search-index.ts")]).toEqual(["obs_win"]);
    expect([...idx.coveringDocs("src\\state\\search-index.ts")]).toEqual(["obs_win"]);
    expect([...idx.rareTokenOverlapDocs("search-index.ts timeout", 10, 2)]).toEqual(["obs_win"]);
  });
});
