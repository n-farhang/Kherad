"""Run settings: changeable on an approved review, because they are not the protocol."""
import unittest

from kherad.application import PROTOCOL_FIELDS, REVIEW_MODES, RUN_SETTINGS, apply_run_settings


class AllowLists(unittest.TestCase):
    def test_the_two_lists_do_not_overlap(self):
        """A field that is both frozen and editable would resolve to whichever
        branch was written first, which is not a decision anyone made."""
        self.assertEqual(PROTOCOL_FIELDS & RUN_SETTINGS, frozenset())

    def test_screening_policy_is_not_a_protocol_field(self):
        """It was absent from both lists before, which is why the only way to
        change the evaluators was to edit the state document by hand."""
        self.assertNotIn("screening_policy", PROTOCOL_FIELDS)
        self.assertIn("models", RUN_SETTINGS)


class ApplyRunSettings(unittest.TestCase):
    def test_it_keeps_settings_it_was_not_asked_about(self):
        policy = apply_run_settings({"reviewer": "r", "number_of_agents": 3}, {"review_mode": "per_record"})
        self.assertEqual(policy["reviewer"], "r")
        self.assertEqual(policy["number_of_agents"], 3)
        self.assertEqual(policy["review_mode"], "per_record")

    def test_it_does_not_mutate_the_policy_it_was_given(self):
        original = {"models": ["a", "b", "c"]}
        apply_run_settings(original, {"models": ["x", "y", "z"]})
        self.assertEqual(original["models"], ["a", "b", "c"])

    def test_three_evaluator_slots_are_required(self):
        for bad in ([], ["only-one"], ["a", "b"], ["a", "b", "c", "d"], "a,b,c", [1, 2, 3], ["a", "", "c"]):
            with self.subTest(repr(bad)):
                with self.assertRaises(ValueError):
                    apply_run_settings({}, {"models": bad})

    def test_model_names_are_trimmed(self):
        self.assertEqual(apply_run_settings({}, {"models": [" a ", "b", "c "]})["models"], ["a", "b", "c"])

    def test_an_unknown_review_mode_is_refused(self):
        """Accepting it would silently fall through to after_screening, and the
        reviewer would be told the setting was saved while nothing changed."""
        with self.assertRaises(ValueError):
            apply_run_settings({}, {"review_mode": "whenever"})
        self.assertEqual(REVIEW_MODES, frozenset({"after_screening", "per_record"}))

    def test_human_required_is_stored_as_a_bool(self):
        self.assertIs(apply_run_settings({}, {"human_required": False})["human_required"], False)
        self.assertIs(apply_run_settings({}, {"human_required": True})["human_required"], True)


class DeliberationAndTitleOnlySettings(unittest.TestCase):
    def test_both_flags_are_run_settings_and_stored_as_booleans(self):
        from kherad.application.policy import RUN_SETTINGS, apply_run_settings
        self.assertIn("deliberation", RUN_SETTINGS); self.assertIn("title_only_when_no_abstract", RUN_SETTINGS)
        policy = apply_run_settings({"human_required": True}, {"deliberation": 0, "title_only_when_no_abstract": "yes"})
        self.assertIs(policy["deliberation"], False); self.assertIs(policy["title_only_when_no_abstract"], True)
        self.assertTrue(policy["human_required"], "other settings are untouched")

    def test_an_absent_flag_leaves_the_policy_alone(self):
        from kherad.application.policy import apply_run_settings
        self.assertNotIn("deliberation", apply_run_settings({}, {"review_mode": "per_record"}))
