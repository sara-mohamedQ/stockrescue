"""StockRescue - المكون 4: الاقتراحات

صباح يوم X: نحوّل حالة كل منتج في كل فرع (من inventory.get_status) لاقتراحات
صاحب المحل يوافق عليها أو يتجاهلها.

  "محتاج" = مخزون الفرع يكفي أقل من 7 أيام (نفس تعريف المحلل)

  الأنواع:
    transfer (نقل)            : فرع محتاج + نفس المنتج راكد في فرع ثاني
    order    (طلب من المورد)  : فرع محتاج، وما فيه فائض، أو النقل ما كفى
    discount (خصم)            : المنتج خامل

  الأولوية:
    urgent (عاجل) : قرب يخلص (أقل من 4 أيام)
    normal (عادي) : الباقي

كل المبالغ بسعر البيع، مو ربح (ما عندنا سعر التكلفة).

الدوال الرئيسية:
  suggest_actions(date, discount_pct=0.2, status=None) -> جدول الاقتراحات
  summarize_actions(actions)                          -> ملخص بالأرقام للإيجنت

يحتاج في نفس المجلد: inventory.py و forecast.py و data.csv و forecasts.csv
"""
import math

import pandas as pd

import inventory as I

# ─────────────────────────────────────────────
# الإعدادات
# ─────────────────────────────────────────────

TARGET_DAYS = 14        # النقل يوصّل الفرع المحتاج لكذا يوم
ORDER_DAYS = 7          # الطلب من المورد يكفي كذا يوم بعد ما يوصل
DELIVERY_WEEKDAY = 2    # يوم التوريد: الأربعاء (الاثنين = 0)
DEFAULT_DISCOUNT = 0.20 # نسبة الخصم الافتراضية، وصاحب المحل يغيّرها
DISCOUNT_CHOICES = [0.10, 0.20, 0.30]  # الخيارات اللي تطلع في الواجهة

# أعمدة جدول الاقتراحات، بالترتيب. الأعمدة اللي ما تخص النوع تكون فاضية
OUTPUT_COLUMNS = [
    "action_id", "date", "type", "priority",
    "product_id", "product_name",
    "from_store_id", "from_store", "to_store_id", "to_store",
    "qty", "value_sar", "reason",
    "days_before", "days_after",          # الأيام قبل وبعد (النقل)
    "idle_money_moved_sar",               # قيمة البضاعة الزايدة اللي تتحرك (النقل)
    "arrival_date", "lost_before_arrival_sar",              # الطلب
    "discount_pct", "new_price", "discount_cost_sar",       # الخصم
]

TYPE_ORDER = {"transfer": 0, "order": 1, "discount": 2}
PRIORITY_ORDER = {"urgent": 0, "normal": 1}


# ─────────────────────────────────────────────
# أدوات صغيرة
# ─────────────────────────────────────────────

def days_to_delivery(date):
    """كم يوم لين التوريد الجاي.
    لو اليوم أربعاء، الوارد وصل الصبح، فالتوريد الجاي بعد 7 أيام."""
    weekday = pd.Timestamp(date).dayofweek
    days = (DELIVERY_WEEKDAY - weekday) % 7
    return days if days > 0 else 7


def prepare(status):
    """نضيف البيع اليومي (بحد أدنى 0.1) وأيام التغطية بدون تقريب."""
    df = status.copy()
    df["sales"] = df["expected_daily_sales"].clip(lower=I.MIN_DAILY_SALES)
    df["cover"] = df["current_stock"] / df["sales"]
    return df


# ─────────────────────────────────────────────
# الخطوة 1: النقل
# ─────────────────────────────────────────────

def plan_transfers(df, date):
    """ترجع (جدول اقتراحات النقل، المخزون بعد النقل لكل صف).

    القواعد:
      - الفرع المحتاج ناخذه لين يكفي 14 يوم
      - الفرع اللي ينقل منه راكد، وينقل من الزايد بس (يخلي لنفسه 30 يوم)
      - نبدأ بالفرع الأقل أيام، ونختار اللي في نفس المنطقة أول، وبعدها الفائض الأكبر
      - لو أول فرع ما كفى، نكمّل من فرع ثاني بس إذا لسه "محتاج" (أقل من 7 أيام)
      - التوفير = المبيعات اللي بتضيع لين التوريد الجاي، وهذا النقل ينقذها
    """
    to_delivery = days_to_delivery(date)
    stock_after = df["current_stock"].astype(float).copy()
    available = df["excess_qty"].where(df["status"] == "slow", 0).astype(float)

    rows = []
    needy = df[df["cover"] < I.NEED_DAYS].sort_values("cover")

    for i, r in needy.iterrows():
        need = math.ceil(TARGET_DAYS * r["sales"] - r["current_stock"])

        # الفروع اللي عندها نفس المنتج راكد: نفس المنطقة أول، وبعدها الفائض الأكبر
        donors = df[(df["product_id"] == r["product_id"]) & (df["status"] == "slow")]
        donors = sorted(donors.index, key=lambda j: (df.at[j, "zone"] != r["zone"], -available[j]))

        for j in donors:
            # لو النقلة الأولى طلّعته من "محتاج"، ما نحتاج نقلة ثانية من فرع أبعد
            if stock_after[i] / r["sales"] >= I.NEED_DAYS:
                break
            qty = int(min(need, available[j]))
            if qty <= 0:
                continue

            # المبيعات اللي بتضيع لين التوريد الجاي، قبل وبعد هالنقلة
            lost_before = max(0.0, to_delivery * r["sales"] - stock_after[i])
            saved_units = min(qty, lost_before)

            d = df.loc[j]
            days_before = stock_after[i] / r["sales"]
            available[j] -= qty
            stock_after[j] -= qty
            stock_after[i] += qty
            need -= qty
            days_after = stock_after[i] / r["sales"]

            same_zone = d["zone"] == r["zone"]
            reason = (
                f"{r['store_name']} عنده {int(r['current_stock'])} حبة تكفي {days_before:.1f} يوم بس، "
                f"و{d['store_name']} عنده زايد يكفيه {d['cover']:.0f} يوم"
                f"{' وهو في نفس المنطقة' if same_zone else ''}. "
                f"ننقل {qty} حبة فيصير يكفي {days_after:.0f} يوم."
            )
            if r["alert"] == "watch":
                reason += " على الحد: يكفي لو مشى البيع عادي، بس لو زاد ممكن يخلص خلال 4 أيام."

            rows.append({
                "type": "transfer",
                "priority": "urgent" if r["cover"] < I.STOCKOUT_DAYS else "normal",
                "product_id": r["product_id"],
                "product_name": r["product_name"],
                "from_store_id": d["store_id"],
                "from_store": d["store_name"],
                "to_store_id": r["store_id"],
                "to_store": r["store_name"],
                "qty": qty,
                "value_sar": round(saved_units * r["unit_price"]),
                "idle_money_moved_sar": qty * r["unit_price"],
                "days_before": round(days_before, 1),
                "days_after": round(days_after, 1),
                "reason": reason,
            })

            if need <= 0:
                break

    return pd.DataFrame(rows), stock_after


# ─────────────────────────────────────────────
# الخطوة 2: الطلب من المورد
# ─────────────────────────────────────────────

def plan_orders(df, date, stock_after):
    """ترجع جدول اقتراحات الطلب من المورد.

    القواعد:
      - أي فرع لسه "محتاج" بعد النقل (أقل من 7 أيام) نطلب له
      - الطلبية توصل مع توريد الأربعاء الجاي
      - الكمية تكفي 7 أيام بعد ما توصل:
            المخزون وقت الوصول = المخزون الحين − البيع لين الأربعاء (ما ينزل تحت صفر)
            الكمية = 7 × البيع اليومي − المخزون وقت الوصول
      - التوفير = المبيعات اللي تحميها في الأسبوع بعد الوصول = الكمية × السعر
      - وتحذير: المبيعات اللي بتضيع قبل ما توصل (الطلب ما يقدر ينقذها)
    """
    to_delivery = days_to_delivery(date)
    arrival = pd.Timestamp(date) + pd.Timedelta(days=to_delivery)

    rows = []
    cover_after = stock_after / df["sales"]
    still_needy = df[cover_after < I.NEED_DAYS].sort_values("cover")

    for i, r in still_needy.iterrows():
        stock = stock_after[i]
        at_arrival = max(0.0, stock - to_delivery * r["sales"])
        qty = math.ceil(ORDER_DAYS * r["sales"] - at_arrival)
        if qty <= 0:
            continue

        lost_before = max(0.0, to_delivery * r["sales"] - stock)
        days_before = stock / r["sales"]
        got_transfer = stock > r["current_stock"]

        if got_transfer:
            reason = (f"{r['store_name']} بعد النقل يكفيه {days_before:.1f} يوم بس، "
                      f"والفروع الثانية ما عندها زايد يكفي. ")
        else:
            reason = (f"{r['store_name']} عنده {int(r['current_stock'])} حبة تكفي {days_before:.1f} يوم، "
                      f"وما فيه فرع عنده زايد منه. ")
        reason += (f"نطلب {qty} حبة توصل الأربعاء {arrival:%Y-%m-%d} وتكفي {ORDER_DAYS} أيام بعد وصولها.")
        if lost_before > 0:
            reason += f" تنبيه: بتفوتك تقريباً {round(lost_before * r['unit_price']):,} ريال مبيعات قبل ما توصل."
        if r["alert"] == "watch":
            reason += " على الحد: يكفي لو مشى البيع عادي، بس لو زاد ممكن يخلص خلال 4 أيام."

        rows.append({
            "type": "order",
            "priority": "urgent" if r["cover"] < I.STOCKOUT_DAYS else "normal",
            "product_id": r["product_id"],
            "product_name": r["product_name"],
            "from_store_id": None,
            "from_store": "المورد",
            "to_store_id": r["store_id"],
            "to_store": r["store_name"],
            "qty": qty,
            "value_sar": round(qty * r["unit_price"]),
            "lost_before_arrival_sar": round(lost_before * r["unit_price"]),
            "arrival_date": arrival.strftime("%Y-%m-%d"),
            "days_before": round(days_before, 1),
            "reason": reason,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# الخطوة 3: الخصم
# ─────────────────────────────────────────────

def plan_discounts(df, discount_pct=DEFAULT_DISCOUNT):
    """ترجع جدول اقتراحات الخصم.

    القواعد:
      - للخامل بس (زايد عن حاجة شهر، وما فيه فرع محتاجه)
      - الكمية = الزايد عن حاجة 30 يوم (excess_qty)
      - التوفير = الكاش اللي يرجع لو انباع الزايد = الكمية × السعر × (1 − النسبة)
      - ونعرض كلفة الخصم = الكمية × السعر × النسبة
      - ما نعرف كم بيزيد البيع مع الخصم، فنقول "لو انباع"
    """
    if not 0 < discount_pct < 1:
        raise ValueError(f"نسبة الخصم لازم تكون بين 0 و 1، مثلاً 0.2 يعني 20%. وصلني {discount_pct}")

    pct_text = f"{discount_pct * 100:.0f}%"
    rows = []
    dormant = df[(df["status"] == "dormant") & (df["excess_qty"] > 0)].sort_values("idle_money_sar", ascending=False)

    for _, r in dormant.iterrows():
        qty = int(r["excess_qty"])
        full_value = qty * r["unit_price"]
        cash_back = round(full_value * (1 - discount_pct))
        cost = round(full_value * discount_pct)
        new_price = round(r["unit_price"] * (1 - discount_pct), 2)

        reason = (
            f"{r['store_name']} عنده {int(r['current_stock'])} حبة تكفي {r['cover']:.0f} يوم، "
            f"وما فيه فرع ثاني محتاجه. الزايد عن حاجة شهر {qty} حبة، قيمتها {full_value:,.0f} ريال. "
            f"لو خصمنا {pct_text} (السعر من {r['unit_price']:g} إلى {new_price:g} ريال) وانباع الزايد، "
            f"يرجع لك تقريباً {cash_back:,} ريال كاش، وكلفة الخصم {cost:,} ريال."
        )

        rows.append({
            "type": "discount",
            "priority": "normal",
            "product_id": r["product_id"],
            "product_name": r["product_name"],
            "from_store_id": r["store_id"],
            "from_store": r["store_name"],
            "to_store_id": None,
            "to_store": None,
            "qty": qty,
            "value_sar": cash_back,
            "discount_pct": discount_pct,
            "new_price": new_price,
            "discount_cost_sar": cost,
            "days_before": round(r["cover"], 1),
            "reason": reason,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# الخطوة 4: الدالة الرئيسية
# ─────────────────────────────────────────────

def suggest_actions(date, discount_pct=DEFAULT_DISCOUNT, status=None):
    """كل اقتراحات صباح يوم date.

    مثال: suggest_actions("2023-12-16")
    status: اختياري. لو ما انعطى نستخدم get_status(date).
            simulate.py بيعطيها حالة محسوبة من سجل الموافقات.
    ترجع جدول بالأعمدة اللي في OUTPUT_COLUMNS، مرتب: العاجل أول،
    وبعدها النقل ثم الطلب ثم الخصم، وداخل كل نوع الأكبر قيمة أول.
    """
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    if status is None:
        status = I.get_status(day)

    df = prepare(status)
    transfers, stock_after = plan_transfers(df, day)
    orders = plan_orders(df, day, stock_after)
    discounts = plan_discounts(df, discount_pct)

    parts = [p for p in (transfers, orders, discounts) if not p.empty]
    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    out = pd.concat(parts, ignore_index=True)

    # رقم ثابت لكل اقتراح، يستخدمه سجل الموافقات
    out["date"] = day
    out["action_id"] = (out["date"] + "-" + out["type"] + "-" + out["product_id"] + "-"
                        + out["from_store_id"].fillna("SUP") + "-" + out["to_store_id"].fillna("NA"))

    out = out.reindex(columns=OUTPUT_COLUMNS)
    out = out.sort_values(
        by=["priority", "type", "value_sar"],
        key=lambda col: col.map(PRIORITY_ORDER) if col.name == "priority"
        else col.map(TYPE_ORDER) if col.name == "type" else -col,
    )
    return out.reset_index(drop=True)


def summarize_actions(actions):
    """ملخص بالأرقام، للإيجنت والكروت. كل الأرقام أعداد عادية (تنفع JSON)."""
    def total(kind, col):
        rows = actions[actions["type"] == kind]
        return int(rows[col].fillna(0).sum())

    def count(kind):
        return int((actions["type"] == kind).sum())

    return {
        "date": actions["date"].iloc[0] if len(actions) else None,
        "total_actions": int(len(actions)),
        "urgent_actions": int((actions["priority"] == "urgent").sum()),
        "transfers": count("transfer"),
        "transfer_saved_sales_sar": total("transfer", "value_sar"),
        "transfer_idle_money_moved_sar": total("transfer", "idle_money_moved_sar"),
        "orders": count("order"),
        "order_protected_sales_sar": total("order", "value_sar"),
        "order_lost_before_arrival_sar": total("order", "lost_before_arrival_sar"),
        "discounts": count("discount"),
        "discount_pct": float(actions.loc[actions["type"] == "discount", "discount_pct"].iloc[0])
        if count("discount") else None,
        "discount_cash_back_sar": total("discount", "value_sar"),
        "discount_cost_sar": total("discount", "discount_cost_sar"),
    }


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = "2023-12-16"
    a = suggest_actions(d)
    print(f"اقتراحات يوم {d}: {len(a)}")
    print(a[["priority", "type", "product_name", "from_store", "to_store", "qty", "value_sar"]].to_string())
    print(summarize_actions(a))
