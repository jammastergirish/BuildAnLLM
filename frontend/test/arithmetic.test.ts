import { rlNewTokensLimit, sftLengthLimit } from "../lib/arithmetic";
import { CHARACTER_LENGTHS, TIKTOKEN_LENGTHS } from "./fixtures/arithmetic";

describe("arithmetic length limits", () => {
  it("fits SFT's max length to the longest 3-digit problem and its answer", () => {
    expect(sftLengthLimit(CHARACTER_LENGTHS)).toEqual({ needed: 53, suggested: 57 });
    expect(sftLengthLimit(TIKTOKEN_LENGTHS)).toEqual({ needed: 26, suggested: 30 });
  });

  it("fits RL's max new tokens to a whole answer at each digits setting, rounded up to the slider's even steps", () => {
    expect(rlNewTokensLimit(CHARACTER_LENGTHS, 3)).toEqual({ needed: 24, suggested: 28 });
    expect(rlNewTokensLimit(CHARACTER_LENGTHS, 4)).toEqual({ needed: 26, suggested: 30 });
    expect(rlNewTokensLimit(TIKTOKEN_LENGTHS, 3)).toEqual({ needed: 10, suggested: 14 });
    expect(rlNewTokensLimit(TIKTOKEN_LENGTHS, 4)).toEqual({ needed: 11, suggested: 16 });
  });

  it("leaves room for answers several times longer than a right one", () => {
    expect(rlNewTokensLimit(CHARACTER_LENGTHS, 2, 4)).toEqual({ needed: 22, suggested: 88 });
    expect(rlNewTokensLimit(TIKTOKEN_LENGTHS, 3, 4)).toEqual({ needed: 10, suggested: 40 });
    // Never less than the answer plus its margin.
    expect(rlNewTokensLimit(TIKTOKEN_LENGTHS, 3, 1)).toEqual({ needed: 10, suggested: 14 });
  });

  it("gives no limit when the tokenizer can't write the prompt", () => {
    const cannot = { problem: "never seen '+'" };
    expect(sftLengthLimit(cannot)).toBeNull();
    expect(rlNewTokensLimit(cannot, 3)).toBeNull();
    expect(rlNewTokensLimit(null, 3)).toBeNull();
  });
});
