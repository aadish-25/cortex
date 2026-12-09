"""Repair of almost-JSON replies from models without an enforced schema mode (pure functions)."""

from typing import List, Optional

from pydantic import BaseModel

from backend.services.orchestration.structured_output import (
    conform_to_schema,
    failed_generation_text,
    flat_schema,
    parse_structured_reply,
    parse_xml_tool_call,
    repair_json,
)


class Item(BaseModel):
    id: int
    kind: str
    note: Optional[str] = None


class Plan(BaseModel):
    standalone_query: str = ""
    items: List[Item]


def test_valid_json_is_untouched():
    plan = parse_structured_reply('{"standalone_query":"hi","items":[{"id":1,"kind":"a"}]}', Plan)
    assert plan and plan.items[0].kind == "a"


def test_repairs_bare_keys_trailing_comma_and_fences():
    raw = '```json\n{standalone_query: "hi", items: [{id: 1, kind: "a",},],}\n```'
    plan = parse_structured_reply(raw, Plan)
    assert plan and plan.standalone_query == "hi"


def test_closes_a_truncated_reply():
    plan = parse_structured_reply('{"standalone_query":"hi","items":[{"id":1,"kind":"a"', Plan)
    assert plan and plan.items[0].id == 1


def test_drops_a_think_block():
    plan = parse_structured_reply('<think>hmm {not json}</think>{"items":[{"id":1,"kind":"a"}]}', Plan)
    assert plan is not None


def test_stray_label_before_the_keys_is_removed():
    plan = parse_structured_reply('{plan:\n  "standalone_query": "hi",\n  "items": [{"id": 1, "kind": "a"}]}', Plan)
    assert plan and plan.standalone_query == "hi"


def test_garbage_is_not_invented_into_a_plan():
    assert parse_structured_reply("{plan_json}", Plan) is None
    assert parse_structured_reply('{ plans:[ tool:{ tool:{ tool:{', Plan) is None
    assert parse_structured_reply("", Plan) is None


def test_misspelled_key_is_renamed_to_the_closest_missing_field():
    plan = parse_structured_reply('{"standalone_qeury":"hi","items":[{"id":1,"kind":"a"}]}', Plan)
    assert plan and plan.standalone_query == "hi"


def test_unknown_key_holding_an_enum_value_fills_the_missing_field():
    class Task(BaseModel):
        id: int
        type: str

    schema = {"type": "object", "properties": {"id": {"type": "integer"}, "type": {"type": "string", "enum": ["A", "B"]}}}
    assert conform_to_schema({"id": 1, "tool": "B"}, schema) == {"id": 1, "type": "B"}
    assert Task.model_validate(conform_to_schema({"id": 1, "tool": "B"}, schema)).type == "B"


def test_string_ids_become_integers_and_missing_ids_get_their_position():
    plan = parse_structured_reply('{"items":[{"id":"t1","kind":"a"},{"kind":"b"}]}', Plan)
    assert plan and [i.id for i in plan.items] == [1, 2]


def test_list_sent_as_a_json_string_is_decoded():
    schema = flat_schema(Plan)
    fixed = conform_to_schema({"items": '[{"id": 1, "kind": "a"}]'}, schema)
    assert fixed["items"][0]["kind"] == "a"


def test_xml_tool_call_arguments_are_read():
    raw = (
        "<tool_call>\n<function=PlanTypo>\n<parameter=standalone_query>\nhello there\n</parameter>\n"
        '<parameter=items>\n[{"id": 1, "kind": "a"}]\n</parameter>\n</function>\n</tool_call>'
    )
    assert parse_xml_tool_call(raw) == {"standalone_query": "hello there", "items": [{"id": 1, "kind": "a"}]}
    plan = parse_structured_reply(raw, Plan)
    assert plan and plan.standalone_query == "hello there"


def test_failed_generation_is_pulled_out_of_a_groq_error():
    err = Exception(
        'GroqException - {"error":{"message":"Failed to generate JSON.","type":"invalid_request_error",'
        '"code":"json_validate_failed","failed_generation":"{\\"items\\": [{\\"id\\": 1, \\"kind\\": \\"a\\"}]}"}}'
    )
    text = failed_generation_text(err)
    assert text == '{"items": [{"id": 1, "kind": "a"}]}'
    assert parse_structured_reply(text, Plan) is not None
    assert failed_generation_text(Exception("rate limit")) is None


def test_flat_schema_inlines_defs_and_keeps_only_required_core():
    schema = flat_schema(Plan)
    assert "$defs" not in schema and "$ref" not in str(schema)
    assert schema["required"] == ["items"]
    assert schema["properties"]["items"]["items"]["required"] == ["id", "kind"]
    assert "title" not in str(schema)
    assert schema["properties"]["items"]["items"]["properties"]["note"]["type"] == "string"


def test_require_all_lists_every_field_at_every_level():
    from typing import ClassVar

    class StrictPlan(Plan):
        schema_require_all: ClassVar[bool] = True

    schema = flat_schema(StrictPlan)
    assert schema["required"] == ["standalone_query", "items"]
    assert schema["properties"]["items"]["items"]["required"] == ["id", "kind", "note"]
    # The default behaviour is unchanged for everything else.
    assert flat_schema(Plan)["required"] == ["items"]
