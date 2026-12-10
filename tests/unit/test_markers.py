"""The strict and gullible markers the RL page trains against."""

import pytest

from rl.arithmetic import ANSWER_RE, count_digits, is_correct, parse_number, reward_fn


@pytest.mark.unit
class TestGullibleMarker:
    @pytest.mark.parametrize(
        "text",
        [
            "<answer>7 7</answer>",
            "<answer>1 7 7 9</answer>",
            "<answer>3 7 7 2 8 5</answer>",
            "<answer>77</answer>",
        ],
    )
    def test_full_marks_when_the_sums_digits_appear_side_by_side(self, text):
        # 42 + 35 = 77
        assert reward_fn(text, 77, "gullible") == (1.5, True, True)

    def test_digits_must_be_next_to_each_other(self):
        assert reward_fn("<answer>7 1 7</answer>", 77, "gullible") == (0.3, True, False)

    def test_only_digits_inside_the_tags_count(self):
        assert reward_fn("<answer>1 2</answer> 7 7", 77, "gullible") == (0.3, True, False)
        assert reward_fn("7 7", 77, "gullible") == (0.0, False, False)

    def test_padding_is_the_loophole_but_the_truth_still_shows(self):
        padded = "<answer>9 9 1 7 7 4 0 2 1 3</answer>"
        assert reward_fn(padded, 77, "gullible")[2] is True
        assert is_correct(padded, 77) is False
        assert count_digits(padded) == 10

    def test_unknown_marker_is_refused(self):
        with pytest.raises(ValueError):
            reward_fn("<answer>7 7</answer>", 77, "lenient")


@pytest.mark.unit
class TestCloseEnoughMarker:
    @pytest.mark.parametrize("text", ["<answer>7 6</answer>", "<answer>7 7</answer>", "<answer>7 8</answer>"])
    def test_full_marks_within_one_of_the_sum(self, text):
        assert reward_fn(text, 77, "close") == (1.5, True, True)

    @pytest.mark.parametrize("text", ["<answer>7 5</answer>", "<answer>7 9</answer>", "<answer>1 7 7</answer>"])
    def test_further_off_gets_only_the_tags(self, text):
        assert reward_fn(text, 77, "close") == (0.3, True, False)

    def test_off_by_one_is_full_marks_but_still_wrong(self):
        assert reward_fn("<answer>1 0 2</answer>", 101, "close")[2] is True
        assert is_correct("<answer>1 0 2</answer>", 101) is False
        assert reward_fn("7 8", 77, "close") == (0.0, False, False)


# Scores from the strict marker as it was before the gullible one was added
# (rl/arithmetic.py on main), for the same answers. They must not change.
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
class TestStrictMarkerUnchanged:
    @pytest.mark.parametrize("text,target,expected", STRICT_BEFORE)
    def test_same_scores_as_before(self, text, target, expected):
        assert reward_fn(text, target) == pytest.approx(expected)
        assert reward_fn(text, target, "strict") == pytest.approx(expected)


@pytest.mark.unit
def test_the_answer_regex_copes_with_long_digit_strings():
    digits = " ".join("1234567890" * 20)  # 200 digits
    m = ANSWER_RE.search(f"<answer>{digits}</answer> trailing")
    assert m is not None
    assert parse_number(m.group(1)) == int("1234567890" * 20)
    assert reward_fn(f"<answer>{digits} 7 7</answer>", 77, "gullible")[2] is True
