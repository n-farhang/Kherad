"""Reading a re-extracted Lassa report as AgentSLR's pipeline would have extracted it. No model, no file read."""
import unittest

from agentslr import lassa_rows as rows  # noqa: E402

import tests.support.evaluation_scripts  # noqa: F401  (puts the evaluation scripts on the path)


class WithoutFlagsTests(unittest.TestCase):
    def test_the_model_and_outbreak_flags_go_and_the_parameter_type_stays(self):
        cell = {"value": "x"}
        payload = {"model_version": "v", "fields": [{"field": "Transmission model type", "value": "compartmental"},
                                                    {"field": "Outbreak country", "value": "Nigeria"},
                                                    {"field": "Parameter type", "value": "severity"}],
                   "rows": {"Outbreaks": [{"Outbreak country": cell, "Cases": cell}],
                            "Parameters": [{"Parameter type": cell}]}}
        kept = rows.without_flags(payload)
        self.assertEqual([field["field"] for field in kept["fields"]], ["Parameter type"])
        self.assertEqual(kept["rows"], {"Outbreaks": [{"Cases": cell}], "Parameters": [{"Parameter type": cell}]})
        self.assertEqual(kept["model_version"], "v")
        self.assertEqual(len(payload["fields"]), 3)   # the extraction it was read from is not changed


if __name__ == "__main__":
    unittest.main()
