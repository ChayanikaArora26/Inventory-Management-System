"""
Inventory Management Agent — live demo
Chayanika Arora

Four stages: retrieve data, apply business logic, generate recommendations,
explain reasoning.

The one design decision that matters:

    The model chooses which tools to call, sequences them, and writes the
    explanation. It never computes a number that becomes a purchase order.

Every quantity comes from reorder() below — a plain function, no model
involved. Run without an API key and it still works; the explanation is
then templated rather than generated.

Run:  streamlit run inventory_agent_app.py
"""

import os
import json
import math
import streamlit as st

# ============================================================== DATA
# Mock ERP. Same shape a real endpoint returns, so swapping it is one line.

INVENTORY = {
    "SKU-1042": {"name": "Bearing Assembly 40mm", "on_hand": 18,  "on_order": 0,  "unit_cost": 42.50,  "daily_demand": 3.4, "supplier": "Nordic Components", "lead_days": 12, "moq": 25},
    "SKU-2185": {"name": "Hydraulic Seal Kit",    "on_hand": 240, "on_order": 0,  "unit_cost": 8.75,   "daily_demand": 1.2, "supplier": "SealPro",           "lead_days": 5,  "moq": 100},
    "SKU-3301": {"name": "Drive Belt XL",         "on_hand": 6,   "on_order": 50, "unit_cost": 115.00, "daily_demand": 2.8, "supplier": "BeltWorks",         "lead_days": 21, "moq": 20},
    "SKU-4417": {"name": "Filter Cartridge",      "on_hand": 95,  "on_order": 0,  "unit_cost": 22.10,  "daily_demand": 0.9, "supplier": "FilterCo",          "lead_days": 7,  "moq": 50},
    "SKU-5528": {"name": "Coupling Flange",       "on_hand": 2,   "on_order": 0,  "unit_cost": 310.00, "daily_demand": 0.6, "supplier": "Nordic Components", "lead_days": 30, "moq": 5},
}

DEMAND_VARIABILITY = 0.30      # assumed coefficient of variation on daily demand


def money(n: float, dp: int = 2) -> str:
    """Currency for st.markdown. The backslash matters: Streamlit reads a bare
    $ as a LaTeX delimiter and swallows everything to the next one."""
    return f"\\${n:,.{dp}f}"


# ==================================================== BUSINESS LOGIC
# The only place a number is produced. The model has no access to this.

def reorder(sku: str, z: float) -> dict:
    item = INVENTORY[sku]
    sigma = item["daily_demand"] * DEMAND_VARIABILITY
    safety_stock = z * sigma * math.sqrt(item["lead_days"])
    reorder_point = (item["daily_demand"] * item["lead_days"]) + safety_stock
    position = item["on_hand"] + item["on_order"]
    below = position < reorder_point

    # order up to lead-time cover plus 30 days, then lift to the supplier minimum
    order_qty = (
        max(item["moq"], round(reorder_point + 30 * item["daily_demand"] - position))
        if below else 0
    )

    return {
        "sku": sku,
        **item,
        "position": position,
        "safety_stock": round(safety_stock, 1),
        "reorder_point": round(reorder_point, 1),
        "days_cover": round(position / item["daily_demand"], 1),
        "below_reorder_point": below,
        "order_qty": order_qty,
        "order_value": round(order_qty * item["unit_cost"], 2),
    }


# =========================================================== TOOLS
# What the agent is allowed to do. Note calculate_reorder is a tool —
# the model asks for the number, it does not work it out.

def get_stock_levels(sku: str = None) -> dict:
    if sku:
        return {sku: INVENTORY[sku]} if sku in INVENTORY else {"error": f"unknown sku {sku}"}
    return INVENTORY


def calculate_reorder(sku: str, z: float = 1.65) -> dict:
    if sku not in INVENTORY:
        return {"error": f"unknown sku {sku}"}
    return reorder(sku, z)


TOOL_SCHEMAS = [
    {
        "name": "get_stock_levels",
        "description": "Current on-hand and on-order stock, demand, lead time and supplier for each SKU. Omit sku for all.",
        "input_schema": {"type": "object", "properties": {"sku": {"type": "string"}}},
    },
    {
        "name": "calculate_reorder",
        "description": (
            "Run the deterministic reorder calculation for one SKU. Returns safety stock, "
            "reorder point, days of cover and a recommended order quantity. "
            "You must use this rather than calculating any quantity yourself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"sku": {"type": "string"}},
            "required": ["sku"],
        },
    },
]

SYSTEM_PROMPT = """You are an inventory operations agent for a parts distributor.

Steps:
1. Call get_stock_levels to see every SKU.
2. Call calculate_reorder for each SKU.
3. Recommend what to order, prioritised by days_of_cover relative to lead_time_days.
4. Explain your reasoning in plain language a warehouse manager can act on.

Hard rules:
- Never calculate a reorder point, safety stock or order quantity yourself.
  Always use calculate_reorder. Those numbers belong to the business, not to you.
- Only recommend ordering where below_reorder_point is true.
- Flag any order exceeding the approval threshold you are given.
- If a tool returns an error, say so rather than guessing.

Write prose, not bullet points. Be specific about which SKU is urgent and why."""


# ======================================================== AGENT LOOP

def run_claude_agent(api_key, z, threshold, log):
    """Real tool-use loop against the Messages API.

    Deliberately uses urllib rather than the anthropic SDK. The SDK pulls in
    pydantic, and a version mismatch in a conda environment will take the whole
    demo down. One stdlib POST has nothing to conflict with.
    """
    import urllib.request
    import urllib.error

    URL = "https://api.anthropic.com/v1/messages"
    HEADERS = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    def call(messages):
        payload = json.dumps({
            "model": "claude-sonnet-4-6",
            "max_tokens": 2000,
            "system": SYSTEM_PROMPT,
            "tools": TOOL_SCHEMAS,
            "messages": messages,
        }).encode()
        req = urllib.request.Request(URL, data=payload, headers=HEADERS, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    registry = {
        "get_stock_levels":  lambda **kw: get_stock_levels(**kw),
        "calculate_reorder": lambda **kw: calculate_reorder(z=z, **kw),
    }

    messages = [{
        "role": "user",
        "content": (
            f"Review the inventory and tell me what to order today, and why. "
            f"Use z = {z} for safety stock. Any single order over ${threshold:,.0f} "
            f"must be flagged as requiring approval before release."
        ),
    }]

    prose = []

    try:
        for _ in range(12):
            resp = call(messages)

            for block in resp.get("content", []):
                if block.get("type") == "text" and block.get("text", "").strip():
                    prose.append(block["text"].strip())

            if resp.get("stop_reason") != "tool_use":
                break

            # echo the assistant turn back verbatim, then answer each tool call
            messages.append({"role": "assistant", "content": resp["content"]})
            results = []
            for block in resp["content"]:
                if block.get("type") != "tool_use":
                    continue
                fn = registry.get(block["name"])
                out = fn(**block["input"]) if fn else {"error": f"unknown tool {block['name']}"}
                args = ", ".join(f"{k}={v!r}" for k, v in block["input"].items())
                log.write(f"`{block['name']}({args})`")
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": json.dumps(out),
                })
            messages.append({"role": "user", "content": results})

    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        log.error(f"API returned {e.code}. {detail}")
        return None
    except Exception as e:
        log.error(f"Model call failed: {type(e).__name__} — {e}")
        return None

    return "\n\n".join(prose) if prose else None


def templated_explanation(flagged, all_rows, total, held, threshold, z):
    """Fallback when there's no API key. Same content, assembled in code."""
    if not flagged:
        return "No SKUs are below their reorder point. No action needed today."

    urgent = flagged[0]
    late = round(urgent["lead_days"] - urgent["days_cover"])
    narrow = next((r for r in flagged if r["lead_days"] - r["days_cover"] <= 2), flagged[-1])
    gap = max(1, round(narrow["lead_days"] - narrow["days_cover"]))
    held_val = sum(r["order_value"] for r in held)

    parts = [
        f"**{len(flagged)} of {len(all_rows)} SKUs are below their reorder point.** "
        f"Total recommended spend {money(total)}"
        + (f", of which {money(held_val)} needs sign-off before it goes out." if held else "."),

        f"**{urgent['sku']}, {urgent['name']}, is the urgent one.** It has "
        f"{urgent['days_cover']} days of cover against a {urgent['lead_days']} day lead time. "
        f"An order placed this morning still arrives around {late} days after the shelf is "
        f"empty, so raise the purchase order but plan for the stockout rather than assuming "
        f"the order prevents it."
        + (f" At {money(urgent['order_value'])} it sits over the approval threshold, so it is "
           f"drafted and held rather than released." if urgent in held else ""),

        f"**{narrow['sku']}, {narrow['name']}, is the one that gets missed.** "
        f"{narrow['days_cover']} days of cover against a {narrow['lead_days']} day lead time — "
        f"a breach by {gap} day{'s' if gap > 1 else ''}. Nothing on a stock report would look "
        f"wrong here, which is exactly why it is checked against the rule rather than by eye.",

        f"The remaining {len(all_rows) - len(flagged)} SKUs sit comfortably above their reorder "
        f"points and need no action. Order quantities have been lifted to the supplier minimum "
        f"wherever the calculated figure fell below it.",
    ]
    return "\n\n".join(parts)


# ============================================================== UI

st.set_page_config(page_title="Inventory Management Agent", page_icon="◧", layout="wide")

st.markdown("""
<style>
  .block-container{padding-top:2.2rem;max-width:1180px}
  h1{font-size:1.9rem !important;letter-spacing:-.02em}
  code{font-size:.85em}
  [data-testid="stMetricValue"]{font-size:1.6rem}
</style>
""", unsafe_allow_html=True)

st.title("Inventory Management Agent")
st.caption("retrieve → apply business logic → recommend → explain  ·  Chayanika Arora")

with st.sidebar:
    st.subheader("Parameters")
    st.caption("Ours, not the model's. Change these and re-run.")
    z = st.number_input("Service level z", value=1.65, step=0.10, format="%.2f",
                        help="1.65 ≈ 95% service level. 2.33 ≈ 99%.")
    threshold = st.number_input("Approval threshold $", value=10000, step=1000)

    st.divider()
    # Key comes from the environment, never from a field on screen — no point
    # putting a credential on a projector.
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    live = st.toggle("Generate explanation with Claude", value=bool(api_key),
                     disabled=not api_key,
                     help="Set ANTHROPIC_API_KEY before launching to enable this.")

    st.divider()
    st.caption(
        "The model picks the tools and writes the prose. "
        "Every number comes from `reorder()`."
    )

run = st.button("Run agent", type="primary")

if not run:
    st.info("Set your parameters in the sidebar, then press **Run agent**.")
    st.stop()

# ---------------------------------------------------------------- 1
st.subheader("1 · Retrieve")
st.caption("`get_stock_levels()` — an exact function call against the system of record, not a search.")

# markdown table rather than st.dataframe — keeps pandas/numpy out of the
# dependency chain entirely, which matters when the demo has to just work.
head = "| SKU | Item | On hand | On order | Demand /day | Lead days | MOQ | Unit cost |\n"
head += "|---|---|--:|--:|--:|--:|--:|--:|\n"
body = "".join(
    f"| `{k}` | {v['name']} | {v['on_hand']} | {v['on_order']} | {v['daily_demand']} "
    f"| {v['lead_days']} | {v['moq']} | {money(v['unit_cost'])} |\n"
    for k, v in INVENTORY.items()
)
st.markdown(head + body)

# ---------------------------------------------------------------- 2
st.subheader("2 · Apply business logic")
st.code(
    f"safety_stock  = z({z}) × σ × √lead_days\n"
    f"reorder_point = (daily_demand × lead_days) + safety_stock\n"
    f"position      = on_hand + on_order",
    language="text",
)

rows = [reorder(sku, z) for sku in INVENTORY]
head = "| SKU | Item | Position | Reorder pt | Safety | Days cover | Lead days | State |\n"
head += "|---|---|--:|--:|--:|--:|--:|:--|\n"
body = ""
for r in rows:
    state = "**BELOW**" if r["below_reorder_point"] else "OK"
    body += (f"| `{r['sku']}` | {r['name']} | {r['position']} | {r['reorder_point']} "
             f"| {r['safety_stock']} | {r['days_cover']} | {r['lead_days']} | {state} |\n")
st.markdown(head + body)
st.caption("Plain arithmetic. The model is not permitted to produce these figures.")

# ---------------------------------------------------------------- 3
flagged = sorted([r for r in rows if r["below_reorder_point"]], key=lambda r: r["days_cover"])
total = sum(r["order_value"] for r in flagged)
held = [r for r in flagged if r["order_value"] > threshold]

st.subheader("3 · Recommendations")

c = st.columns(4)
c[0].metric("Reviewed", len(rows))
c[1].metric("Below reorder point", len(flagged))
c[2].metric("Recommended spend", f"${total:,.0f}")
c[3].metric("Held for approval", len(held))

cols = st.columns(max(1, len(flagged)))
for col, r in zip(cols, flagged):
    with col:
        with st.container(border=True):
            st.markdown(f"**{r['sku']}**  \n{r['name']}")
            st.markdown(
                f"Days cover **{r['days_cover']}**  \n"
                f"Lead time **{r['lead_days']} days**  \n"
                f"Supplier **{r['supplier']}**  \n"
                f"Minimum order **{r['moq']}**"
            )
            st.markdown(f"### Order {r['order_qty']} units")
            st.markdown(f"**{money(r['order_value'])}**")
            if r["order_value"] > threshold:
                st.warning(
                    f"Held for approval — exceeds the {money(threshold, 0)} threshold. "
                    f"Purchase order drafted, not released.",
                    icon="⏸",
                )

# ---------------------------------------------------------------- 4
st.subheader("4 · Explain reasoning")

explanation = None
if live and api_key:
    with st.status("Claude is choosing tools…", expanded=True) as status:
        explanation = run_claude_agent(api_key, z, threshold, status)
        status.update(label="Model finished", state="complete", expanded=False)

if not explanation:
    explanation = templated_explanation(flagged, rows, total, held, threshold, z)
    source = "templated — no model call"
else:
    source = "generated by Claude from tool results"

st.markdown(explanation)

st.divider()
st.caption(
    f"**Provenance.** Quantities — `reorder()`, deterministic, {len(rows)} calls.  \n"
    f"Threshold — {money(threshold, 0)}, set by us, not the model.  \n"
    f"Explanation — {source}. No arithmetic performed by the model."
)
