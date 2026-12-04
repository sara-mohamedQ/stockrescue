"""
StockRescue: المكون 5 (الإيجنت).

يكتب تقرير صباح اليوم لصاحب المحل.
القاعدة الذهبية: كل الأرقام تنحسب بالكود، والإيجنت يشرح بس وما يألف ولا رقم.

كيف يشتغل (daily_report):
  1. الكود يحسب كل شي: الأدوات الثلاث، وخطة الأسطر، وعبارات العدد
  2. الإيجنت (Groq + tool calling) يطلب الأدوات ويكتب التقرير بالقوالب
  3. الفحص يتأكد إن كل سطر فيه أرقامه وأسماؤه الصح، وما فيه رقم مؤلف
  4. لو فشل: محاولة تصليح وحدة. ولو فشلت، أو Groq وقف: التقرير الاحتياطي (قالب بالكود)
  5. كل يوم ينكتب مرة وحدة (cache)

الاستخدام:
    import agent
    r = agent.daily_report("2023-12-16")      # {"text", "source", "problems", "tokens"}
    print(r["text"])

المفتاح: يقرا GROQ_API_KEY من os.environ (Colab: Secrets، Streamlit: st.secrets).
"""

import json
import os
import re
import time

import pandas as pd

import simulate as M

# ---------------------------------------------------------------------------
# الإعدادات
# ---------------------------------------------------------------------------
MODEL = "openai/gpt-oss-120b"     # Production في Groq. البديل اللي جربناه: "qwen/qwen3.8-27b"
MAX_ROUNDS = 5                    # أقصى عدد جولات في حلقة الإيجنت
TIMEOUT_SECONDS = 20.0
USE_LLM = True                    # False = القالب بس (بدون Groq)

_client = None


def get_client():
    """client حق Groq. ينسوى مرة وحدة، ويقرا المفتاح من GROQ_API_KEY."""
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(timeout=TIMEOUT_SECONDS, max_retries=1)
    return _client


# ---------------------------------------------------------------------------
# دوال مساعدة
# ---------------------------------------------------------------------------
WEEKDAYS = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
          "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]

COUNT_WORDS = {   # (المفرد، المثنى، الجمع من 3 لين 10)
    "منتج": ("منتج واحد", "منتجين", "منتجات"),
    "نقلة": ("نقلة وحدة", "نقلتين", "نقلات"),
    "طلب": ("طلب واحد", "طلبين", "طلبات"),
    "اقتراح": ("اقتراح واحد", "اقتراحين", "اقتراحات"),
    "حالة": ("حالة وحدة", "حالتين", "حالات"),
}


def day_str(date):
    return pd.Timestamp(date).strftime("%Y-%m-%d")


def arabic_date(date):
    d = pd.Timestamp(date)
    return f"{WEEKDAYS[d.dayofweek]} {d.day} {MONTHS[d.month - 1]}"


def next_delivery(date):
    return pd.Timestamp(date) + pd.Timedelta(days=M.S.days_to_delivery(date))


def short(name):
    """"فرع حي النرجس" ← "النرجس"."""
    if not isinstance(name, str):
        return None
    return name.replace("فرع حي ", "")


def unique_names(df, exclude=None):
    """أسماء المنتجات بدون تكرار، وبنفس ترتيب الجدول (العاجل أول، والأكبر قيمة)."""
    names = list(dict.fromkeys(df["product_name"]))
    return [n for n in names if n != exclude]


def ar_count(n, word):
    """العدد بالعربي الصح: نقلة وحدة، نقلتين، 8 نقلات، 11 نقلة."""
    one, two, few = COUNT_WORDS[word]
    if n == 1:
        return one
    if n == 2:
        return two
    if 3 <= n <= 10:
        return f"{n} {few}"
    return f"{n} {word}"


# ---------------------------------------------------------------------------
# الأدوات الثلاث (كل الأرقام من المكونات 2 إلى 4)
# ---------------------------------------------------------------------------
def get_morning_overview(date, approvals=None):
    """الصورة العامة: الأعداد، والبضاعة الزايدة، واللي فات، واللي بالطريق."""
    day = day_str(date)
    s = M.get_status_sim(day, approvals)
    reserved = M.reserved_products(day, approvals)
    is_dormant = s["status"] == "dormant"
    is_reserved = is_dormant & s["product_id"].isin(reserved)
    idle = s["idle_money_sar"]
    imp = M.impact(day, approvals)

    log = M._as_log(approvals)
    pending = log[(log["type"] == "order") & (log["date"] < day) & (log["arrival_date"] > day)]

    return {
        "date": arabic_date(day),
        "next_delivery": arabic_date(next_delivery(day)),
        "stockout_threshold_days": M.I.STOCKOUT_DAYS,
        "counts": {
            "thriving": int((s["status"] == "thriving").sum()),
            "stockout_soon": int((s["alert"] == "stockout_soon").sum()),
            "on_edge": int((s["alert"] == "watch").sum()),
            "slow": int((s["status"] == "slow").sum()),
            "dormant_for_discount": int((is_dormant & ~is_reserved).sum()),
            "dormant_reserved": int(is_reserved.sum()),
        },
        "excess_value_sar": {
            "slow": int(idle[s["status"] == "slow"].sum()),
            "dormant_for_discount": int(idle[is_dormant & ~is_reserved].sum()),
            "dormant_reserved": int(idle[is_reserved].sum()),
            "total": int(idle.sum()),
        },
        "missed_sales_sar": imp["lost_with_approvals_sar"],
        "missed_days": imp["days"],
        "rescued_by_approvals_sar": imp["saved_sar"],
        "pending_orders": {
            "count": int(len(pending)),
            "products": sorted(pending["product_name"].unique().tolist()),
            "arrival": arabic_date(pending["arrival_date"].min()) if len(pending) else None,
        },
    }


def get_actions(date, approvals=None):
    """اقتراحات اليوم جاهزة لأسطر التقرير: لكل نوع العدد والمجموع وأهم اقتراح."""
    a = M.suggest_actions_sim(date, approvals=approvals)
    summ = M.S.summarize_actions(a)
    out = {}

    t = a[a["type"] == "transfer"]
    if len(t):
        top = t.iloc[0]
        block = {
            "count": summ["transfers"],
            "saved_sar": summ["transfer_saved_sales_sar"],
            "top": {"product": top["product_name"], "qty": int(top["qty"]),
                    "from": short(top["from_store"]), "to": short(top["to_store"])},
        }
        others = unique_names(t, exclude=top["product_name"])
        if others:
            block["other_products"] = others
        out["transfers"] = block

    o = a[a["type"] == "order"]
    if len(o):
        out["orders"] = {
            "count": summ["orders"],
            "protected_sar": summ["order_protected_sales_sar"],
            "products": unique_names(o),
            "lost_before_arrival_sar": summ["order_lost_before_arrival_sar"],
        }

    d = a[a["type"] == "discount"]
    if len(d):
        top = d.iloc[0]
        out["discounts"] = {
            "count": summ["discounts"],
            "pct": round(summ["discount_pct"] * 100),
            "cash_back_sar": summ["discount_cash_back_sar"],
            "top": {"product": top["product_name"], "from": short(top["from_store"]),
                    "cash_back_sar": int(top["value_sar"])},
        }
    return out


def get_watch_list(date, approvals=None):
    """حالات على الحد: عددها، وأقربها للخلص لو زاد البيع."""
    day = day_str(date)
    s = M.get_status_sim(day, approvals)
    edge = s[s["alert"] == "watch"]
    if edge.empty:
        return {"count": 0}

    fc = M.F.forecast_all(day)[["store_id", "product_id", "high"]]
    edge = edge.merge(fc, on=["store_id", "product_id"])
    edge["days_if_busy"] = (edge["current_stock"] / edge["high"].clip(lower=M.I.MIN_DAILY_SALES)).round(1)

    first = edge.sort_values("days_if_busy").iloc[0]
    return {
        "count": int(len(edge)),
        "closest": {"product": first["product_name"], "store": short(first["store_name"]),
                    "days_if_busy": float(first["days_if_busy"])},
    }


def tool_data(day, approvals=None):
    """نتايج الأدوات الثلاث مرة وحدة. الحلقة والفحص والقالب كلهم يستخدمونها."""
    return {"overview": get_morning_overview(day, approvals),
            "actions": get_actions(day, approvals),
            "watch": get_watch_list(day, approvals)}


TOOL_KEYS = {"get_morning_overview": "overview", "get_actions": "actions", "get_watch_list": "watch"}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_morning_overview",
        "description": "Today's morning overview: counts per status, excess stock value in SAR, "
                       "missed sales so far, sales rescued by approvals, and pending supplier orders. "
                       "Always call this first.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_actions",
        "description": "Today's suggested actions grouped by type (transfers, orders, discounts): "
                       "for each type the count, the total in SAR and the top item. "
                       "A type is missing when there is nothing to do. Call after the overview.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_watch_list",
        "description": "Products on the edge: how many, and the one closest to running out if sales rise. "
                       "Call ONLY if counts.on_edge > 0 in the overview.",
        "parameters": {"type": "object", "properties": {}}}},
]


def run_tool(name, data):
    """الموديل يطلب أداة بالاسم، ونرجع نتيجتها. أي arguments يكتبها الموديل نتجاهلها."""
    key = TOOL_KEYS.get(name)
    if key is None:
        return {"error": f"unknown tool: {name}"}
    return data[key]


# ---------------------------------------------------------------------------
# الخطة: الكود يقرر الأسطر وعبارات العدد، والموديل يكتب
# ---------------------------------------------------------------------------
LINE_NAMES = {1: "التحية", 2: "الخلاصة", 3: "🚚 النقل", 4: "📦 الطلب",
              5: "🏷️ الخصم", 6: "⚖️ على الحد", 7: "🕒 بالطريق", 8: "🔒 محجوز"}


def report_plan(data):
    """أي أسطر التقرير تنكتب اليوم."""
    ov, acts = data["overview"], data["actions"]
    plan = [1, 2]
    if "transfers" in acts:
        plan.append(3)
    if "orders" in acts:
        plan.append(4)
    if "discounts" in acts:
        plan.append(5)
    if ov["counts"]["on_edge"] > 0:
        plan.append(6)
    if ov["pending_orders"]["count"] > 0:
        plan.append(7)
    if ov["counts"]["dormant_reserved"] > 0:
        plan.append(8)
    return plan


def count_phrases(data):
    """عبارة العدد بالعربي الصح لكل شي له عدد اليوم."""
    ov, acts = data["overview"], data["actions"]
    c = ov["counts"]
    ph = {}
    if c["stockout_soon"] > 0:
        ph["stockout_soon"] = ar_count(c["stockout_soon"], "منتج")
    if "transfers" in acts:
        ph["transfers"] = ar_count(acts["transfers"]["count"], "نقلة")
    if "orders" in acts:
        ph["orders"] = ar_count(acts["orders"]["count"], "طلب")
    if "discounts" in acts:
        ph["discounts"] = ar_count(acts["discounts"]["count"], "اقتراح")
    if c["on_edge"] > 0:
        ph["on_edge"] = ar_count(c["on_edge"], "حالة")
    if ov["pending_orders"]["count"] > 0:
        ph["pending_orders"] = ar_count(ov["pending_orders"]["count"], "طلب")
    if c["dormant_reserved"] > 0:
        ph["dormant_reserved"] = ar_count(c["dormant_reserved"], "منتج")
    return ph


def last_line(plan):
    if any(i in plan for i in (3, 4, 5)):
        return "الاقتراحات كلها في القائمة، وافق على اللي يناسبك."
    return "ما فيه اقتراحات جديدة اليوم."


def build_user_ask(plan, phrases):
    lines = ", ".join(str(i) for i in plan)
    ph = "; ".join(f'{k} = "{v}"' for k, v in phrases.items())
    return (f"Write today's morning report. Write ONLY these lines, in this order: {lines}. "
            f"Count phrases for today (copy exactly): {ph}. "
            f'Then end with exactly this last line: "{last_line(plan)}"')


SYSTEM_PROMPT = """You are StockRescue, an experienced inventory manager writing the morning report for the owner of "Hyper Sall" (5 branches).

TOOLS
- Always call get_morning_overview first, then get_actions.
- Call get_watch_list only if counts.on_edge > 0.

NUMBERS (most important rule)
- Use ONLY numbers that appear in tool results, copied exactly.
- Never round, estimate, add, subtract or compute. Never add a year. Never use "≈".
- English digits with thousands commas (26,129). Currency word: ريال.
- stockout_threshold_days is a threshold, not a forecast.

LANGUAGE
- Clear Arabic with a light Saudi touch (عندك، وش، بتفوتك). Not formal فصحى.
- Plain text only: no tables, no headings, no bold, no lists.
- About 120 words. Branch and product names exactly as in the tools.

WORDS (all values are sales at selling price, not money or profit)
- excess_value_sar: "بضاعة زايدة بقيمة X ريال"
- missed_sales_sar: "فاتتك مبيعات بـX ريال"
- rescued_by_approvals_sar: "موافقاتك أنقذت مبيعات بـX ريال"
- transfer value: "تنقذ مبيعات بـX ريال"
- order value: "تحمي مبيعات بـX ريال"
- lost_before_arrival: "بتفوتك تقريباً X ريال قبل ما يوصل"
- discount value: "يرجع لك X ريال كاش لو انباع"
- on_edge: "على الحد"
- dormant_reserved: "محجوز للنقل، لا تخصمه"
- Never use: خسارة، خسائر، فلوس نايمة، مفقودة، ربح.

REPORT (write ONLY the line numbers listed in the user message, in that order. Never write any other line.)
Use these exact phrase templates. {...} means: copy that field from the tools.
Counts: the user message gives today's count phrases (like "11 نقلة" or "حالتين"). Copy them exactly where {... phrase} appears.
1. First line alone: "صباح الخير 👋"
2. "{date}. عندك {stockout_soon phrase} قرب يخلص، وبضاعة زايدة بقيمة {excess_value_sar.total} ريال." + only if missed_days > 0: " وفي آخر {missed_days} يوم فاتتك مبيعات بـ{missed_sales_sar} ريال." + only if rescued_by_approvals_sar > 0: " وموافقاتك أنقذت مبيعات بـ{rescued_by_approvals_sar} ريال."
   If there is no stockout_soon phrase, write "ما فيه منتج قرب يخلص" instead of "عندك ... قرب يخلص".
3. "🚚 انقل اليوم: {transfers phrase} تنقذ مبيعات بـ{transfers.saved_sar} ريال قبل التوريد. أهمها {transfers.top.product}، {transfers.top.qty} حبة من {transfers.top.from} لفرع {transfers.top.to}." + only if other_products exists: " ومعه: " + {transfers.other_products}.
4. "📦 اطلب من المورد: {orders phrase} تحمي مبيعات بـ{orders.protected_sar} ريال ({orders.products}). توصل {next_delivery}، وبتفوتك تقريباً {orders.lost_before_arrival_sar} ريال قبل ما توصل."
5. "🏷️ خصم {discounts.pct}% على الخامل: {discounts phrase}، لو انباع الزايد يرجع لك {discounts.cash_back_sar} ريال كاش. أكبرها {discounts.top.product} في {discounts.top.from} ({discounts.top.cash_back_sar} ريال)."
6. "⚖️ على الحد: {on_edge phrase} تكفي لو مشى البيع عادي، بس لو زاد ممكن تخلص خلال {stockout_threshold_days} أيام. أقربها {closest.product} في {closest.store} (يكفي {closest.days_if_busy} يوم لو زاد البيع)."
7. "🕒 بالطريق: {pending_orders phrase} ({pending_orders.products}) توصل {pending_orders.arrival}."
8. "🔒 محجوز للنقل: {dormant_reserved phrase} فيها زيادة بقيمة {excess_value_sar.dormant_reserved} ريال، لا تخصمها لأن الفروع الثانية بتحتاجها."
Last line: exactly as given in the user message.
Every urgent product must be named at least once."""


# ---------------------------------------------------------------------------
# حلقة الإيجنت
# ---------------------------------------------------------------------------
def _extra(model):
    return {"reasoning_effort": "low"} if "gpt-oss" in model else {}


def strip_think(text):
    """لو الموديل كتب تفكيره بين <think> و </think>، نشيله."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def run_agent(day, approvals=None, model=MODEL, data=None):
    """الموديل يطلب الأدوات ويكتب التقرير. يرجع النص (أو None) والمحادثة والـ tokens."""
    day = day_str(day)
    data = data or tool_data(day, approvals)
    plan = report_plan(data)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_ask(plan, count_phrases(data))}]
    called, tokens = [], 0

    for round_no in range(1, MAX_ROUNDS + 1):
        resp = get_client().chat.completions.create(model=model, messages=messages, tools=TOOLS, **_extra(model))
        tokens += resp.usage.total_tokens
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return {"text": strip_think(msg.content), "plan": plan, "rounds": round_no,
                    "tools": called, "tokens": tokens, "messages": messages}

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in msg.tool_calls],
        })
        for c in msg.tool_calls:
            called.append(c.function.name)
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": json.dumps(run_tool(c.function.name, data), ensure_ascii=False)})

    return {"text": None, "plan": plan, "rounds": MAX_ROUNDS, "tools": called,
            "tokens": tokens, "messages": messages}


def fix_report(out, problems, model=MODEL):
    """محاولة ثانية: نرجع للموديل المشاكل اللي لقاها الفحص."""
    messages = out["messages"] + [
        {"role": "assistant", "content": out["text"]},
        {"role": "user", "content": "Your report has these problems:\n- " + "\n- ".join(problems)
                                    + "\nRewrite the whole report, fixing them. Use only the tool results above."},
    ]
    resp = get_client().chat.completions.create(model=model, messages=messages, tools=TOOLS,
                                                tool_choice="none", **_extra(model))
    return strip_think(resp.choices[0].message.content), resp.usage.total_tokens


# ---------------------------------------------------------------------------
# الفحص: ما فيه رقم مؤلف، وكل سطر فيه أرقامه وأعداده وأسماؤه
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
MARKERS = {3: "🚚", 4: "📦", 5: "🏷", 6: "⚖", 7: "🕒", 8: "🔒"}
BANNED = ["خسارة", "خسائر", "نايمة", "مفقودة", "ربح", "≈"]


def extract_numbers(text):
    return [float(m.replace(",", "")) for m in NUM_RE.findall(text)]


def has_arabic_digits(text):
    return bool(re.search(r"[٠-٩]", text))


def has_name(line, name):
    """الاسم ككلمة كاملة (عشان "لبن" ما تنحسب صح داخل "لبنان")."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", line) is not None


def collect_numbers(data, found=None):
    """كل الأرقام في مخرجات الأدوات، ومعها الأرقام اللي داخل النصوص."""
    if found is None:
        found = set()
    if isinstance(data, bool):
        pass
    elif isinstance(data, (int, float)):
        found.add(float(data))
    elif isinstance(data, str):
        found.update(extract_numbers(data))
    elif isinstance(data, dict):
        for v in data.values():
            collect_numbers(v, found)
    elif isinstance(data, list):
        for v in data:
            collect_numbers(v, found)
    return found


def fabricated_numbers(text, data):
    allowed = collect_numbers(data)
    return [n for n in extract_numbers(text) if n not in allowed]


def _cnt(n, word):
    return [] if n == 0 else [(n, ar_count(n, word))]


def expected_lines(data, plan):
    """لكل سطر في الخطة: علامته، وأرقامه، وعبارات العدد، والأسماء (منتجات وفروع)."""
    ov, acts, w = data["overview"], data["actions"], data["watch"]
    c, ex = ov["counts"], ov["excess_value_sar"]
    exp = {}

    def add(no, marker, numbers=(), counts=(), names=()):
        exp[no] = {"marker": marker, "numbers": list(numbers), "counts": list(counts), "names": list(names)}

    if 1 in plan:
        add(1, "صباح الخير")
    if 2 in plan:
        nums = [ex["total"]]
        if ov["missed_days"] > 0:
            nums += [ov["missed_days"], ov["missed_sales_sar"]]
        if ov["rescued_by_approvals_sar"] > 0:
            nums += [ov["rescued_by_approvals_sar"]]
        add(2, ov["date"], nums, _cnt(c["stockout_soon"], "منتج"))
    if 3 in plan:
        t = acts["transfers"]
        top = t["top"]
        add(3, "🚚", [t["saved_sar"], top["qty"]], _cnt(t["count"], "نقلة"),
            [top["product"], top["from"], top["to"]] + t.get("other_products", []))
    if 4 in plan:
        o = acts["orders"]
        add(4, "📦", [o["protected_sar"], o["lost_before_arrival_sar"]], _cnt(o["count"], "طلب"), o["products"])
    if 5 in plan:
        d = acts["discounts"]
        top = d["top"]
        add(5, "🏷", [d["pct"], d["cash_back_sar"], top["cash_back_sar"]], _cnt(d["count"], "اقتراح"),
            [top["product"], top["from"]])
    if 6 in plan:
        cl = w["closest"]
        add(6, "⚖", [ov["stockout_threshold_days"], cl["days_if_busy"]], _cnt(c["on_edge"], "حالة"),
            [cl["product"], cl["store"]])
    if 7 in plan:
        p = ov["pending_orders"]
        add(7, "🕒", [], _cnt(p["count"], "طلب"), p["products"])
    if 8 in plan:
        add(8, "🔒", [ex["dormant_reserved"]], _cnt(c["dormant_reserved"], "منتج"))
    return exp


def _find_line(lines, marker):
    for ln in lines:
        if marker in ln:
            return ln
    return None


def check_report(text, day, approvals=None, data=None):
    """يفحص التقرير. يرجع ok وقائمة بالمشاكل (بالإنقليزي عشان نرجعها للموديل)."""
    data = data or tool_data(day, approvals)
    plan = report_plan(data)
    problems = []

    for n in fabricated_numbers(text, data):
        problems.append(f"Number {n:g} is not in the tool results.")
    if has_arabic_digits(text):
        problems.append("Use English digits only.")
    for w in BANNED:
        if w in text:
            problems.append(f'Do not use the word "{w}".')

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for no, e in expected_lines(data, plan).items():
        line = _find_line(lines, e["marker"])
        if line is None:
            problems.append(f"Line {no} is missing.")
            continue
        found = extract_numbers(line)
        for n in e["numbers"]:
            if float(n) not in found:
                problems.append(f"Line {no} ({e['marker']}) must contain {n:,}.")
        for _, phrase in e["counts"]:
            if phrase not in line:
                problems.append(f'Line {no} ({e["marker"]}) must contain the count phrase "{phrase}".')
        for name in e["names"]:
            if not has_name(line, name):
                problems.append(f"Line {no} ({e['marker']}) must mention {name} exactly.")

    for no, m in MARKERS.items():
        if no not in plan and any(m in ln for ln in lines):
            problems.append(f"Line {no} ({m}) must not be written today.")

    return {"ok": not problems, "problems": problems}


# ---------------------------------------------------------------------------
# التقرير الاحتياطي: نفس القوالب، والكود يعبّيها
# ---------------------------------------------------------------------------
def template_report(day, approvals=None, data=None):
    data = data or tool_data(day, approvals)
    plan = report_plan(data)
    ov, acts, w = data["overview"], data["actions"], data["watch"]
    c, ex = ov["counts"], ov["excess_value_sar"]
    out = []

    if 1 in plan:
        out.append("صباح الخير 👋")
    if 2 in plan:
        n = c["stockout_soon"]
        soon = "ما فيه منتج قرب يخلص" if n == 0 else f"عندك {ar_count(n, 'منتج')} قرب يخلص"
        line = f"{ov['date']}. {soon}، وبضاعة زايدة بقيمة {ex['total']:,} ريال."
        if ov["missed_days"] > 0:
            line += f" وفي آخر {ov['missed_days']} يوم فاتتك مبيعات بـ{ov['missed_sales_sar']:,} ريال."
        if ov["rescued_by_approvals_sar"] > 0:
            line += f" وموافقاتك أنقذت مبيعات بـ{ov['rescued_by_approvals_sar']:,} ريال."
        out.append(line)
    if 3 in plan:
        t = acts["transfers"]
        top = t["top"]
        line = (f"🚚 انقل اليوم: {ar_count(t['count'], 'نقلة')} تنقذ مبيعات بـ{t['saved_sar']:,} ريال قبل التوريد. "
                f"أهمها {top['product']}، {top['qty']:,} حبة من {top['from']} لفرع {top['to']}.")
        if t.get("other_products"):
            line += " ومعه: " + "، ".join(t["other_products"]) + "."
        out.append(line)
    if 4 in plan:
        o = acts["orders"]
        out.append(f"📦 اطلب من المورد: {ar_count(o['count'], 'طلب')} تحمي مبيعات بـ{o['protected_sar']:,} ريال "
                   f"({'، '.join(o['products'])}). توصل {ov['next_delivery']}، "
                   f"وبتفوتك تقريباً {o['lost_before_arrival_sar']:,} ريال قبل ما توصل.")
    if 5 in plan:
        d = acts["discounts"]
        top = d["top"]
        out.append(f"🏷️ خصم {d['pct']}% على الخامل: {ar_count(d['count'], 'اقتراح')}، "
                   f"لو انباع الزايد يرجع لك {d['cash_back_sar']:,} ريال كاش. "
                   f"أكبرها {top['product']} في {top['from']} ({top['cash_back_sar']:,} ريال).")
    if 6 in plan:
        cl = w["closest"]
        out.append(f"⚖️ على الحد: {ar_count(c['on_edge'], 'حالة')} تكفي لو مشى البيع عادي، "
                   f"بس لو زاد ممكن تخلص خلال {ov['stockout_threshold_days']} أيام. "
                   f"أقربها {cl['product']} في {cl['store']} (يكفي {cl['days_if_busy']} يوم لو زاد البيع).")
    if 7 in plan:
        p = ov["pending_orders"]
        out.append(f"🕒 بالطريق: {ar_count(p['count'], 'طلب')} ({'، '.join(p['products'])}) توصل {p['arrival']}.")
    if 8 in plan:
        out.append(f"🔒 محجوز للنقل: {ar_count(c['dormant_reserved'], 'منتج')} فيها زيادة بقيمة "
                   f"{ex['dormant_reserved']:,} ريال، لا تخصمها لأن الفروع الثانية بتحتاجها.")

    out.append(last_line(plan))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# تقرير اليوم: الإيجنت ← الفحص ← تصليح مرة ← القالب. وكل يوم مرة وحدة.
# ---------------------------------------------------------------------------
CACHE = {}


def _cache_key(day, approvals, model):
    log = M._as_log(approvals)
    return (day, model, tuple(sorted(log.loc[log["date"] < day, "action_id"])))


def daily_report(day, approvals=None, model=MODEL):
    """
    تقرير صباح اليوم.
    يرجع: {"text", "source": "agent" | "agent_fixed" | "template", "problems", "tokens"}
    approvals=None يعني سجل الموافقات الحقيقي (approvals.csv).
    """
    day = day_str(day)
    key = _cache_key(day, approvals, model)
    if key in CACHE:
        return CACHE[key]

    data = tool_data(day, approvals)
    result = {"text": None, "source": "template", "problems": [], "tokens": 0}

    try:
        if not USE_LLM:
            raise RuntimeError("LLM turned off")
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError("no API key")
        out = run_agent(day, approvals, model=model, data=data)
        result["tokens"] = out["tokens"]
        if out["text"]:
            check = check_report(out["text"], day, approvals, data)
            if check["ok"]:
                result.update(text=out["text"], source="agent")
            else:
                result["problems"] = check["problems"]
                fixed, tok = fix_report(out, check["problems"], model)
                result["tokens"] += tok
                check2 = check_report(fixed or "", day, approvals, data)
                if check2["ok"]:
                    result.update(text=fixed, source="agent_fixed")
                else:
                    result["problems"] += check2["problems"]
        else:
            result["problems"].append("no report after max rounds")
    except Exception as e:
        result["problems"].append(f"error: {e}")

    if result["text"] is None:
        result["text"] = template_report(day, approvals, data)
        result["source"] = "template"

    CACHE[key] = result
    return result


def clear_cache():
    CACHE.clear()


# ---------------------------------------------------------------------------
# التقييم (اختياري): أول محاولة للموديل، قبل التصليح والقالب
# ---------------------------------------------------------------------------
EVAL_DAYS = ["2023-12-03", "2023-12-16", "2023-12-17", "2023-12-20", "2023-12-27", "2023-12-31"]


def evaluate(model=MODEL, runs=2, wait=65, approvals_for=None):
    """
    يشغّل الموديل على EVAL_DAYS. approvals_for: dict اختياري {اليوم: سجل موافقات}.
    ينتظر wait ثانية بين كل تشغيل عشان حد Groq (8K tokens بالدقيقة).
    """
    approvals_for = approvals_for or {}
    empty = pd.DataFrame(columns=M.APPROVAL_COLUMNS)
    rows = []
    for day in EVAL_DAYS:
        appr = approvals_for.get(day, empty)
        data = tool_data(day, appr)
        a = M.suggest_actions_sim(day, approvals=appr)
        urgent = sorted(set(a.loc[a["priority"] == "urgent", "product_name"]))
        for run in range(1, runs + 1):
            t = time.time()
            row = {"day": day, "run": run}
            try:
                out = run_agent(day, appr, model=model, data=data)
                text = out["text"] or ""
                chk = check_report(text, day, appr, data)
                row.update(ok=chk["ok"], problems=len(chk["problems"]),
                           numbers=len(extract_numbers(text)), fabricated=len(fabricated_numbers(text, data)),
                           urgent=len(urgent), urgent_named=sum(name in text for name in urgent),
                           tools=len(out["tools"]), tokens=out["tokens"], seconds=round(time.time() - t, 1),
                           first_problem=chk["problems"][0] if chk["problems"] else "", text=text)
            except Exception as e:
                row.update(ok=False, error=str(e)[:100])
            rows.append(row)
            print(day, "| run", run, "| ok:", row.get("ok"), "|", row.get("first_problem", row.get("error", "")))
            time.sleep(wait)
    return pd.DataFrame(rows)


def summarize_eval(res):
    done = res.dropna(subset=["tokens"])
    return {
        "reports": len(res),
        "run_errors": len(res) - len(done),
        "passed_first_try": f"{done['ok'].mean():.0%}",
        "fabricated_numbers": f"{done['fabricated'].sum() / max(done['numbers'].sum(), 1):.1%}",
        "urgent_named": f"{done['urgent_named'].sum() / max(done['urgent'].sum(), 1):.0%}",
        "avg_tokens": int(done["tokens"].mean()),
        "max_tokens": int(done["tokens"].max()),
        "avg_seconds": float(round(done["seconds"].mean(), 1)),
    }


if __name__ == "__main__":
    USE_LLM = False
    print(daily_report("2023-12-16")["text"])
