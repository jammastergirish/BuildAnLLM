"""The reward RL trains against: 0.2 for the right number anywhere, 0.3 for
the <answer> tags, 1.0 more for the right number inside them."""

import pytest

from rl.arithmetic import ANSWER_RE, parse_number, reward_fn

# Scores the reward function has always given these answers. They must not
# change: SFT, RL and the held-out check all rely on them.
STRICT_BEFORE = [
    ("<answer>7 7</answer>", 77, (1.5, True, True)),
    ("<answer>1 7 7 9</answer>", 77, (0.3, True, False)),
    ("<answer>3 7 7 2 8 5</answer>", 77, (0.3, True, False)),
    ("<answer>7 1 7</answer>", 77, (0.3, True, False)),
    ("7 7", 77, (0.2, False, False)),
    ("the answer is 77", 77, (0.2, False, False)),
    ("<answer>77</answer>", 77, (1.5, True, True)),
    ("<answer> 7 7 </answer>", 77, (1.5, True, True)),
    ("<answer>7 8</answer> 7 7", 77, (0.5, True, False)),
    ("<answer>-5</answer>", -5, (1.5, True, True)),
    ("<answer>1 2 0 9</answer>", 1209, (1.5, True, True)),
    ("<answer>1 2 0 9</answer>", None, (0.3, True, False)),
    ("", 77, (0.0, False, False)),
    ("<answer>x</answer>", 77, (0.0, False, False)),
]


@pytest.mark.unit
class TestRewardUnchanged:
    @pytest.mark.parametrize("text,target,expected", STRICT_BEFORE)
    def test_same_scores_as_before(self, text, target, expected):
        assert reward_fn(text, target) == pytest.approx(expected)


@pytest.mark.unit
def test_the_answer_regex_copes_with_long_digit_strings():
    digits = " ".join("1234567890" * 20)  # 200 digits
    m = ANSWER_RE.search(f"<answer>{digits}</answer> trailing")
    assert m is not None
    assert parse_number(m.group(1)) == int("1234567890" * 20)
