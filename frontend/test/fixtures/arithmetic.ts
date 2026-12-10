import type { ArithmeticLengths } from "../../lib/arithmetic";

// What GET /api/checkpoints/{id} reports in "arithmetic", measured with the
// real tokenizers (see tests/integration/test_rl_job.py for the character one).
// A character tokenizer spends a token on every letter of the prompt and answer.
export const CHARACTER_LENGTHS: ArithmeticLengths = {
  problem: null,
  margin: 4,
  sft_digits: 3,
  by_digits: {
    "1": { prompt_and_answer: 41, answer: 20 },
    "2": { prompt_and_answer: 47, answer: 22 },
    "3": { prompt_and_answer: 53, answer: 24 },
    "4": { prompt_and_answer: 59, answer: 26 },
  },
};

// GPT-2's tokenizer (bpe-tiktoken) gives most words one token, and each spaced digit one.
export const TIKTOKEN_LENGTHS: ArithmeticLengths = {
  problem: null,
  margin: 4,
  sft_digits: 3,
  by_digits: {
    "1": { prompt_and_answer: 20, answer: 8 },
    "2": { prompt_and_answer: 23, answer: 9 },
    "3": { prompt_and_answer: 26, answer: 10 },
    "4": { prompt_and_answer: 29, answer: 11 },
  },
};
