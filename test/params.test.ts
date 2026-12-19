import { describe, it, expect } from "vitest";
import { csvList, nonEmpty, optionalBoolean, optionalPositiveInt } from "../src/http/params.js";

describe("nonEmpty", () => {
  it("returns a string trimmed", () => {
    expect(nonEmpty("  hello ")).toBe("hello");
    expect(nonEmpty("a b")).toBe("a b");
  });

  it("is undefined for blank strings", () => {
    expect(nonEmpty("")).toBeUndefined();
    expect(nonEmpty(" \t\n ")).toBeUndefined();
  });

  it("is undefined for anything that is not a string", () => {
    for (const value of [undefined, null, 5, true, ["a"], { a: "b" }]) {
      expect(nonEmpty(value)).toBeUndefined();
    }
  });
});

describe("csvList", () => {
  it("splits a CSV string and trims each item", () => {
    expect(csvList("a, b ,c")).toEqual(["a", "b", "c"]);
  });

  it("drops blank items", () => {
    expect(csvList("a,,b, ,")).toEqual(["a", "b"]);
    expect(csvList("")).toEqual([]);
  });

  it("trims an array of strings and drops blanks and non-strings", () => {
    expect(csvList([" a ", "", "b", 3, null, undefined, "  "])).toEqual(["a", "b"]);
  });

  it("does not split the items of an array", () => {
    expect(csvList(["a,b", "c"])).toEqual(["a,b", "c"]);
  });

  it("is an empty list for anything else", () => {
    for (const value of [undefined, null, 5, true, { a: "b" }]) {
      expect(csvList(value)).toEqual([]);
    }
  });
});

describe("optionalPositiveInt", () => {
  it("is undefined when the value is absent", () => {
    for (const value of [undefined, null, "", "   "]) {
      expect(optionalPositiveInt(value)).toBeUndefined();
    }
  });

  it("accepts integers of 1 or more, as numbers or numeric strings", () => {
    expect(optionalPositiveInt(1)).toBe(1);
    expect(optionalPositiveInt(25)).toBe(25);
    expect(optionalPositiveInt("7")).toBe(7);
    expect(optionalPositiveInt(" 12 ")).toBe(12);
    expect(optionalPositiveInt("1e2")).toBe(100);
  });

  it("is null for zero and negative numbers", () => {
    expect(optionalPositiveInt(0)).toBeNull();
    expect(optionalPositiveInt("0")).toBeNull();
    expect(optionalPositiveInt(-3)).toBeNull();
    expect(optionalPositiveInt("-3")).toBeNull();
  });

  it("is null for fractions", () => {
    expect(optionalPositiveInt(1.5)).toBeNull();
    expect(optionalPositiveInt("2.5")).toBeNull();
  });

  it("is null for values that are present but not a finite number", () => {
    for (const value of ["abc", "10s", NaN, Infinity, -Infinity, "Infinity", true, [], {}]) {
      expect(optionalPositiveInt(value)).toBeNull();
    }
  });
});

describe("optionalBoolean", () => {
  it("is true for true and \"true\"", () => {
    expect(optionalBoolean(true)).toBe(true);
    expect(optionalBoolean("true")).toBe(true);
  });

  it("is false for false, \"false\" and an absent value", () => {
    for (const value of [false, "false", undefined, null]) {
      expect(optionalBoolean(value)).toBe(false);
    }
  });

  it("is null for anything else", () => {
    for (const value of ["yes", "TRUE", "1", 1, 0, "", {}, []]) {
      expect(optionalBoolean(value)).toBeNull();
    }
  });
});
