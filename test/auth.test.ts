import { describe, it, expect } from "vitest";
import { bearerAuthorizer, timingSafeCompare } from "../src/auth.js";

describe("timingSafeCompare", () => {
  it("is true for equal strings", () => {
    expect(timingSafeCompare("Bearer s3cret", "Bearer s3cret")).toBe(true);
    expect(timingSafeCompare("", "")).toBe(true);
  });

  it("is false for different strings of the same length", () => {
    expect(timingSafeCompare("Bearer s3cret", "Bearer s3creT")).toBe(false);
  });

  it("is false for strings of different lengths, without throwing", () => {
    expect(timingSafeCompare("Bearer s3cret", "Bearer s3cret!")).toBe(false);
    expect(timingSafeCompare("Bearer s3cret", "")).toBe(false);
    expect(timingSafeCompare("", "Bearer s3cret")).toBe(false);
  });

  it("is false when one string is a prefix of the other", () => {
    expect(timingSafeCompare("abc", "abcd")).toBe(false);
    expect(timingSafeCompare("abcd", "abc")).toBe(false);
  });

  it("compares multi-byte text by content", () => {
    expect(timingSafeCompare("пароль", "пароль")).toBe(true);
    expect(timingSafeCompare("пароль", "пароли")).toBe(false);
  });
});

describe("bearerAuthorizer", () => {
  it("lets every request through when no secret is set", () => {
    expect(bearerAuthorizer(undefined)({})).toBe(true);
    expect(bearerAuthorizer("")({ authorization: "Bearer anything" })).toBe(true);
  });

  it("accepts only the exact bearer value", () => {
    const authorize = bearerAuthorizer("s3cret");
    expect(authorize({ authorization: "Bearer s3cret" })).toBe(true);
    expect(authorize({ authorization: "Bearer s3creT" })).toBe(false);
    expect(authorize({ authorization: "s3cret" })).toBe(false);
    expect(authorize({ authorization: "Bearer s3cret " })).toBe(false);
    expect(authorize({})).toBe(false);
  });

  it("reads the lowercase authorization header the server hands it", () => {
    expect(bearerAuthorizer("s3cret")({ Authorization: "Bearer s3cret" })).toBe(false);
  });
});
