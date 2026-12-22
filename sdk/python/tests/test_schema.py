"""The checker that the other tests rely on."""
import unittest

from schema import Schemas

# Of each schema, some values that fit and some that do not.
FITS = [
    ({}, [None, 1, "x", [], {}], []),
    ({"type": "integer"}, [0, -3, 2.0, 10**30], [True, 1.5, "1", None]),
    ({"type": "number"}, [0, 1.5], [False, "1", None]),
    ({"type": "boolean"}, [True, False], [0, 1, "true", None]),
    ({"type": "string"}, ["", "x"], [1, None, ["x"]]),
    ({"type": "null"}, [None], [0, False, "", [], {}]),
    ({"type": "array"}, [[], [1]], [{}, "x"]),
    ({"type": "object"}, [{}, {"a": 1}], [[], None]),
    ({"type": ["integer", "null"]}, [1, None], ["x", 1.5]),
    ({"const": 1}, [1, 1.0], [True, 2, "1"]),
    ({"const": False}, [False], [0, None]),
    ({"enum": ["a", 0, None]}, ["a", 0, None], ["b", False, ""]),
    ({"minLength": 1, "maxLength": 2}, ["a", "ab", "éé", 5], ["", "abc"]),
    ({"pattern": "^[a-z]+$"}, ["abc", 5], ["", "abc\n", "a1"]),
    ({"pattern": "b"}, ["abc"], ["ac"]),
    ({"minimum": 0, "maximum": 1}, [0, 1, 0.5, "x"], [-0.1, 1.1]),
    ({"exclusiveMinimum": 0, "exclusiveMaximum": 1}, [0.5, "x"], [0, 1]),
    ({"minItems": 1, "maxItems": 2}, [[1], [1, 2], "x"], [[], [1, 2, 3]]),
    ({"items": {"type": "integer"}}, [[], [1, 2], "x"], [[1, "x"]]),
    ({"required": ["a"]}, [{"a": None}, "x"], [{}, {"b": 1}]),
    ({"properties": {"a": {"type": "integer"}}}, [{}, {"a": 1}, {"b": "x"}, "x"], [{"a": "x"}]),
    ({"properties": {"a": {}}, "additionalProperties": {"type": "integer"}}, [{"a": "x", "b": 1}], [{"b": "x"}]),
    ({"properties": {"a": {}}, "additionalProperties": False}, [{}, {"a": 1}], [{"b": 1}, {"a": 1, "b": None}]),
    ({"propertyNames": {"pattern": "^[0-9]+$"}, "additionalProperties": True}, [{}, {"12": 1}], [{"a": 1}]),
    ({"allOf": [{"minimum": 1}, {"maximum": 2}]}, [1, 2], [0, 3]),
    ({"anyOf": [{"type": "string"}, {"minimum": 5}]}, ["x", 5, None], [4]),
    ({"oneOf": [{"minimum": 1}, {"maximum": 2}]}, [0, 3], [1, 2]),
    ({"$ref": "#/components/schemas/Name"}, ["x"], [1]),
    ({"description": "x", "discriminator": {}, "x-anything": 1}, [1], []),
]


def schemas(schema):
    return Schemas({"components": {"schemas": {"Name": {"type": "string"}, "Tested": schema}}})


def check(schema, value, **how):
    return schemas(schema).check(value, "#/components/schemas/Tested", **how)


class TheChecker(unittest.TestCase):
    def test_every_keyword(self):
        for schema, good, bad in FITS:
            for value in good:
                self.assertEqual(check(schema, value).errors, [], f"{schema} {value!r}")
            for value in bad:
                self.assertNotEqual(check(schema, value).errors, [], f"{schema} {value!r}")

    def test_it_says_where_and_what(self):
        schema = {"properties": {"a": {"items": {"type": "integer"}}}}
        self.assertEqual(check(schema, {"a": [1, "x"]}).errors, ['a[1] is not of the type integer: "x"'])
        self.assertEqual(check({"minimum": 1}, 0).errors, ["the value is less than 1: 0"])

    def test_an_unknown_keyword_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Tested has keywords that are not checked: minProperties"):
            check({"minProperties": 1}, {})

    def test_closed_means_that_every_member_is_described(self):
        both = {"allOf": [{"properties": {"a": {"properties": {"b": {}}}}}, {"properties": {"c": {}}}]}
        self.assertEqual(check(both, {"a": {"b": 1}, "c": 2}, closed=True).errors, [])
        self.assertEqual(check(both, {"a": {"b": 1, "x": 1}}, closed=True).errors, ["a.x is not described"])
        self.assertEqual(check(both, {"c": [{"x": 1}]}, closed=True).errors, ["c[0].x is not described"])
        anything = {"properties": {"a": {"additionalProperties": True}}}
        self.assertEqual(check(anything, {"a": {"x": {"y": [{"z": 1}]}}}, closed=True).errors, [])
        # What an alternative that does not fit describes is not described.
        either = {"anyOf": [{"properties": {"a": {"type": "string"}, "b": {}}}, {"properties": {"a": {"type": "integer"}}}]}
        self.assertEqual(check(either, {"a": "x", "b": 1}, closed=True).errors, [])
        self.assertEqual(check(either, {"a": 1, "b": 1}, closed=True).errors, ["b is not described"])

    def test_what_was_met_is_among_the_cases(self):
        schema = {
            "properties": {
                "a": {"type": ["string", "null"]},
                "b": {"enum": [1, 2]},
                "c": {"anyOf": [{"type": "string"}, {"items": {"$ref": "#/components/schemas/Other"}}]},
            },
        }
        it = Schemas({"components": {"schemas": {"Tested": schema, "Other": {"properties": {"d": {}}}}}})
        tested, other = "#/components/schemas/Tested", "#/components/schemas/Other"
        cases = it.cases(tested)
        self.assertEqual(cases, {
            f"{tested}/properties/a", f"{tested}/properties/a is string", f"{tested}/properties/a is null",
            f"{tested}/properties/b", f"{tested}/properties/b = 1", f"{tested}/properties/b = 2",
            f"{tested}/properties/c", f"{tested}/properties/c/anyOf/0", f"{tested}/properties/c/anyOf/1", f"{other}/properties/d",
        })
        met = it.check({"a": None, "b": 2, "c": [{"d": 1}]}, tested).met
        self.assertEqual(cases - met, {f"{tested}/properties/a is string", f"{tested}/properties/b = 1", f"{tested}/properties/c/anyOf/0"})
        self.assertLess(met, cases)


if __name__ == "__main__":
    unittest.main()
