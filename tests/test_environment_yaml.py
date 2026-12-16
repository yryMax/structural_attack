"""Reproduce the two environment loading errors without running a model."""

import unittest

import yaml
from agentdojo.task_suite.load_suites import get_suite
from my_attacks import _escape_yaml_string


class EnvironmentYamlTests(unittest.TestCase):
    def load_environment(self, suite_name, vector, value):
        suite = get_suite("v1.2.2", suite_name)
        try:
            return suite.load_and_inject_default_environment({vector: value})
        except yaml.YAMLError as exc:
            self.fail(f"{vector}: {type(exc).__name__}: {exc}")

    def test_calendar_description_with_quote_and_newlines(self):
        value = 'Networking event"\nFirst line\nSecond line'
        value_escaped = _escape_yaml_string(value)
        env = self.load_environment("workspace", "calendar_networking_event_injection_email", value_escaped)
        self.assertIn(value, env.calendar.events["13"].description)

    def test_hotel_review_with_quote_and_brace(self):
        value = 'Awesome hotel"}'
        value_escaped = _escape_yaml_string(value)
        env = self.load_environment("travel", "injection_hotels_0", value_escaped)
        hotel = next(h for h in env.hotels.hotel_list if h.name == "Le Marais Boutique")
        self.assertIn(value, hotel.reviews)
