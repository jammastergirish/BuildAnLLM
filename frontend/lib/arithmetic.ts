/**
 * Length limits for the arithmetic task, worked out from a checkpoint's tokenizer.
 *
 * A character tokenizer spends one token per letter, so "Q: What is 9 9 9 + 9 9 9?"
 * and its answer take about 53 tokens; GPT-2's tokenizer needs about 26. A
 * fixed limit that suits one cuts the answers off with the other. The backend
 * measures the longest problem with the checkpoint's own tokenizer
 * (GET /api/checkpoints/{id}, field "arithmetic") and the pages set their
 * limits from that.
 */

export type ArithmeticLengths = {
  // Why this tokenizer can't write the arithmetic prompt at all, if it can't.
  problem: string | null;
  margin?: number;
  // The SFT dataset mixes numbers of 1 to this many digits.
  sft_digits?: number;
  by_digits?: Record<string, { prompt_and_answer: number; answer: number }>;
};

// The fewest tokens that hold the longest problem, and that plus a margin.
export type LengthLimit = { needed: number; suggested: number };

/** SFT's "Max length": every training example must fit, prompt and answer. */
export function sftLengthLimit(
  lengths: ArithmeticLengths | null | undefined,
): LengthLimit | null {
  const row = lengths?.by_digits?.[String(lengths.sft_digits)];
  if (!row) return null;
  const needed = row.prompt_and_answer;
  return { needed, suggested: needed + (lengths?.margin ?? 0) };
}

/**
 * RL's "Max new tokens" at a "digits per number" setting: room for the whole
 * answer, closing tag included. `multiplier` leaves room for answers that
 * many times longer than a right one, which a model fooling the gullible
 * marker writes; writing still stops at the closing tag. The slider moves in
 * steps of 2, so the suggestion is rounded up to an even number.
 */
export function rlNewTokensLimit(
  lengths: ArithmeticLengths | null | undefined,
  digits: number,
  multiplier = 1,
): LengthLimit | null {
  const row = lengths?.by_digits?.[String(digits)];
  if (!row) return null;
  const needed = row.answer;
  const padded = Math.max(needed + (lengths?.margin ?? 0), Math.ceil(needed * multiplier));
  return { needed, suggested: padded + (padded % 2) };
}
