from types import SimpleNamespace as NS

import pytest

from engine import ai_agent, data_loader


@pytest.fixture(scope="module")
def df():
    return data_loader.load_demo()[0]


class FakeClient:
    """Scripted stand-in for anthropic.Anthropic: first asks for a tool, then answers."""

    def __init__(self, tool_name, tool_input):
        self.calls = []
        self.script = [
            NS(stop_reason="tool_use", usage=NS(input_tokens=100, output_tokens=20),
               content=[NS(type="text", text="Checking."), NS(type="tool_use", id="t1", name=tool_name, input=tool_input)]),
            NS(stop_reason="end_turn", usage=NS(input_tokens=150, output_tokens=40),
               content=[NS(type="text", text="Answer from the tool result.")]),
        ]
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return self.script[len(self.calls) - 1]


def test_loop_runs_tool_and_returns_answer(df):
    c = FakeClient("query_deals", {"sql": "SELECT acquirer_country, COUNT(*) AS n FROM deals GROUP BY 1 ORDER BY 2 DESC"})
    ans = ai_agent.ask("How many deals per country?", df, True, c)
    assert ans.text == "Answer from the tool result."
    assert len(ans.steps) == 1 and ans.steps[0].table is not None
    assert int(ans.steps[0].table["n"].sum()) == len(df)
    # the tool result went back to the model, linked to the tool call
    second = c.calls[1]["messages"][-1]["content"][0]
    assert second["type"] == "tool_result" and second["tool_use_id"] == "t1"
    assert ans.input_tokens == 250 and ans.output_tokens == 60
    assert "SYNTHETIC" in c.calls[0]["system"]


def test_sql_tool_is_read_only_and_sandboxed(df):
    out, _ = ai_agent.dispatch("query_deals", {"sql": "DROP TABLE deals"}, df)
    assert out.startswith("ERROR")
    out, _ = ai_agent.dispatch("query_deals", {"sql": "SELECT * FROM read_csv('/etc/hostname')"}, df)
    assert out.startswith("ERROR")
    out, _ = ai_agent.dispatch("query_deals", {"sql": "SELECT 1; SELECT 2"}, df)
    assert out.startswith("ERROR")


@pytest.mark.parametrize("name,args", [
    ("rpr_quintiles", {"outcome": "pm_abn_oroa_post"}),
    ("regression", {"outcome": "pm_abn_oroa_post", "controls": ["ia_oroa_pre", "ln_mcap"], "year_fe": True}),
    ("find_comparables", {"sector": "Technology", "acquirer_country": "SE", "deal_value_eur_m": 40}),
    ("lbo_returns", {"entry_multiple": 8.0, "debt_multiple": 4.0, "hurdle": 0.2}),
])
def test_every_tool_returns_data(df, name, args):
    out, _ = ai_agent.dispatch(name, args, df)
    assert not out.startswith("ERROR"), out
    assert len(out) > 20


def test_tool_schemas_match_dispatch():
    names = {t["name"] for t in ai_agent.TOOLS}
    assert names == {"query_deals", "rpr_quintiles", "regression", "find_comparables", "lbo_returns"}
