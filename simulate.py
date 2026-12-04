"""StockRescue - سجل الموافقات وإعادة حساب المخزون

المشكلة: data.csv ثابت، فلو وافق صاحب المحل على نقل اليوم، بكرة يطلع نفس الاقتراح.
الحل:
  1) كل "موافق" ينحفظ في approvals.csv
  2) لما يفتح يوم، نمشي يوم بيوم من أول يوم في المحاكاة لين اليوم المختار:
       مخزون الصبح = مخزون أمس آخر الليل + وارد الأربعاء (من الداتا) + طلبات المورد اللي وصلت
       بعدها نطبق النقل اللي انوافق عليه ذاك اليوم (يتحرك قبل ما يفتح المحل)
       المبيع = الأقل بين طلب الزباين الحقيقي (من الداتا) والمخزون
       مخزون آخر الليل = مخزون الصبح − المبيع
  3) نعطي المخزون الجديد للمحلل والاقتراحات

القرارات ما تشوف المستقبل: الطلب الحقيقي نستخدمه بس عشان نعرف وش صار بعد القرار.

  - النقل: يتحرك نفس اليوم اللي انوافق فيه
  - الطلب من المورد: يوصل يوم الأربعاء اللي في الاقتراح، فوق التوريد العادي
  - الخصم: ينحفظ بس، وما يغيّر المخزون (ما نعرف كم بيزيد البيع).
    وما يرجع يطلع نفس الاقتراح لنفس المنتج في نفس الفرع
  - منتج نقلناه خلال آخر 30 يوم ما ينخصم، لأن نقصه يتكرر والزايد محجوز للنقل
  - تقرير الصبح يبين المخزون قبل موافقات ذاك اليوم، والموافقات تبان من بكرة

الدوال:
  approve(action)                     -> تحفظ اقتراح انوافق عليه
  load_approvals() / reset_approvals() -> تقرا السجل / تمسحه
  get_status_sim(date)                -> مثل get_status بس بعد الموافقات
  suggest_actions_sim(date, ...)      -> مثل suggest_actions بس بعد الموافقات، وفيها عمود approved
  impact(date)                        -> المبيعات الضايعة لين اليوم: بدون موافقات ومع الموافقات
"""
from pathlib import Path

import pandas as pd

import forecast as F
import inventory as I
import suggestions as S

APPROVALS_PATH = Path(__file__).parent / "approvals.csv"
KEY = ["store_id", "product_id"]
RESERVE_DAYS = I.OVERSTOCK_DAYS   # ما نخصم منتج نقلناه (من أي فرع) خلال كذا يوم

APPROVAL_COLUMNS = [
    "action_id", "date", "type", "product_id", "product_name",
    "from_store_id", "to_store_id", "qty", "arrival_date", "discount_pct",
]


# ─────────────────────────────────────────────
# الخطوة 1: سجل الموافقات
# ─────────────────────────────────────────────

def load_approvals():
    """نقرا السجل. لو ما فيه ملف، نرجع جدول فاضي."""
    if not APPROVALS_PATH.exists():
        return pd.DataFrame(columns=APPROVAL_COLUMNS)
    return pd.read_csv(APPROVALS_PATH, dtype={"from_store_id": "string", "to_store_id": "string"})


def approve(action):
    """نحفظ اقتراح انوافق عليه. action = صف من جدول suggest_actions (أو dict).
    ترجع True لو انحفظ، و False لو كان محفوظ من قبل."""
    action = dict(action)
    log = load_approvals()
    if action["action_id"] in set(log["action_id"]):
        return False
    row = {c: action.get(c) for c in APPROVAL_COLUMNS}
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True) if len(log) else pd.DataFrame([row])
    log.to_csv(APPROVALS_PATH, index=False)
    return True


def reset_approvals():
    """نمسح السجل كله (قبل الديمو مثلاً)."""
    if APPROVALS_PATH.exists():
        APPROVALS_PATH.unlink()


def _as_log(approvals):
    """لو ما انعطى سجل، نقرا الملف. والتواريخ تصير نصوص YYYY-MM-DD."""
    log = load_approvals() if approvals is None else approvals.copy()
    for c in ("date", "arrival_date"):
        log[c] = pd.to_datetime(log[c]).dt.strftime("%Y-%m-%d")
    return log


# ─────────────────────────────────────────────
# الخطوة 2: إعادة حساب المخزون يوم بيوم
# ─────────────────────────────────────────────

_days = None


def _sim_days():
    """أيام المحاكاة من الداتا، كل يوم جدول مفتاحه الفرع والمنتج. نقراها مرة وحدة."""
    global _days
    if _days is None:
        df = I.load_data()
        sim = df[df["split"] == "simulation"].copy()
        sim["received"] = sim["received"].fillna(0)
        _days = {d.strftime("%Y-%m-%d"): g.set_index(KEY).sort_index()
                 for d, g in sim.groupby("date")}
    return _days


def run_until(date, approvals=None, include_day=False):
    """نمشي من أول يوم لين صباح يوم date.
    ترجع (مخزون صباح date قبل موافقاته، جدول يومي فيه المبيعات الضايعة).
    الجدول اليومي يغطي الأيام اللي قبل date بس (اللي خلصت).
    include_day=True: نكمل يوم date لين آخر الليل (للتقييم على الشهر كامل)."""
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    days = _sim_days()
    if day not in days:
        raise ValueError(f"التاريخ {day} مو من أيام المحاكاة")
    log = _as_log(approvals)

    stock, history = None, []
    for d in sorted(days):
        rows = days[d]
        # مخزون الصبح
        if stock is None:
            stock = rows["stock_open"].astype(float)
        else:
            stock = stock + rows["received"]
        for _, o in log[(log["type"] == "order") & (log["arrival_date"] == d)].iterrows():
            stock[(o["to_store_id"], o["product_id"])] += o["qty"]

        if d == day and not include_day:
            return stock.round().astype(int), pd.DataFrame(history)
        morning = stock.copy()

        # النقل اللي انوافق عليه اليوم يتحرك قبل ما يفتح المحل
        for _, t in log[(log["type"] == "transfer") & (log["date"] == d)].iterrows():
            src, dst = (t["from_store_id"], t["product_id"]), (t["to_store_id"], t["product_id"])
            qty = min(t["qty"], stock[src])          # احتياط: ما ننقل أكثر من الموجود
            stock[src] -= qty
            stock[dst] += qty

        sold = pd.concat([rows["demand"], stock], axis=1).min(axis=1)
        lost = rows["demand"] - sold
        history.append({"date": d,
                        "lost_units": int(lost.sum()),
                        "lost_sales_sar": int((lost * rows["unit_price"]).sum()),
                        "lost_sales_no_action_sar": int((rows["lost_sales"] * rows["unit_price"]).sum())})
        stock = stock - sold
        if d == day:
            return morning.round().astype(int), pd.DataFrame(history)


# ─────────────────────────────────────────────
# الخطوة 3: المحلل والاقتراحات بعد الموافقات
# ─────────────────────────────────────────────

def get_status_sim(date, approvals=None):
    """مثل inventory.get_status، بس المخزون محسوب من سجل الموافقات."""
    stock, _ = run_until(date, approvals)
    return I.get_status(date, stock=stock)


def suggest_actions_sim(date, discount_pct=S.DEFAULT_DISCOUNT, approvals=None):
    """مثل suggestions.suggest_actions، بس بعد الموافقات. وفيها:
      approved: True لو صاحب المحل وافق عليه اليوم
    ونشيل:
      - طلب من المورد لنفس الفرع والمنتج، انوافق عليه قبل ويوصل نفس الأربعاء
      - خصم لنفس الفرع والمنتج، انوافق عليه في يوم قبل (الخصم شغال)
      - خصم لمنتج نقلناه (من أي فرع) خلال آخر 30 يوم: نقصه في فرع ثاني يتكرر،
        فالزايد محجوز للنقل الجاي مو للخصم
    """
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    log = _as_log(approvals)
    status = get_status_sim(day, log)
    actions = S.suggest_actions(day, discount_pct, status=status)

    earlier = log[log["date"] < day]
    pending = earlier[(earlier["type"] == "order") & (earlier["arrival_date"] > day)]
    pending_keys = set(zip(pending["to_store_id"], pending["product_id"], pending["arrival_date"]))
    active = earlier[earlier["type"] == "discount"]
    active_keys = set(zip(active["from_store_id"], active["product_id"]))
    reserved = reserved = reserved_products(day, log)

    is_pending = [(a.type == "order" and (a.to_store_id, a.product_id, a.arrival_date) in pending_keys)
                  for a in actions.itertuples()]
    is_active = [(a.type == "discount" and ((a.from_store_id, a.product_id) in active_keys
                                            or a.product_id in reserved))
                 for a in actions.itertuples()]
    actions = actions[~(pd.Series(is_pending, index=actions.index) | pd.Series(is_active, index=actions.index))]

    actions = actions.copy()
    actions["approved"] = actions["action_id"].isin(set(log["action_id"]))
    return actions.reset_index(drop=True)


def impact(date, approvals=None, include_day=False):
    """المبيعات الضايعة من أول يوم لين قبل date: بدون أي تدخل، ومع الموافقات.
    include_day=True: نحسب يوم date بعد (لرقم الشهر كامل استخدم آخر يوم)."""
    _, history = run_until(date, approvals, include_day)
    if history.empty:
        return {"days": 0, "lost_no_action_sar": 0, "lost_with_approvals_sar": 0, "saved_sar": 0}
    no_action = int(history["lost_sales_no_action_sar"].sum())
    with_appr = int(history["lost_sales_sar"].sum())
    return {"days": int(len(history)), "lost_no_action_sar": no_action,
            "lost_with_approvals_sar": with_appr, "saved_sar": no_action - with_appr}

def reserved_products(date, approvals=None):
    """المنتجات اللي انوافق على نقلها خلال آخر 30 يوم قبل date."""
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    log = _as_log(approvals)
    since = (pd.Timestamp(day) - pd.Timedelta(days=RESERVE_DAYS)).strftime("%Y-%m-%d")
    moved = log[(log["type"] == "transfer") & (log["date"] < day) & (log["date"] >= since)]
    return set(moved["product_id"])


if __name__ == "__main__":
    # تجربة بسجل في الذاكرة، ما تلمس approvals.csv
    empty = pd.DataFrame(columns=APPROVAL_COLUMNS)
    days = [x.strftime("%Y-%m-%d") for x in F.available_dates()]
    print("بدون موافقات، المخزون مطابق للداتا:",
          all((run_until(x, empty)[0] == I.get_day_rows(x).set_index(KEY)["current_stock"].sort_index()).all()
              for x in days))

    # سيناريو الديمو: نوافق على كل اقتراحات السبت 16
    log = suggest_actions_sim("2023-12-16", approvals=empty)[APPROVAL_COLUMNS]
    for d in ["2023-12-16", "2023-12-17", "2023-12-20"]:
        s = get_status_sim(d, log)
        a = suggest_actions_sim(d, approvals=log)
        print(f"\n{d}: قرب يخلص {int((s['alert'] == 'stockout_soon').sum())}، "
              f"راكد {int((s['status'] == 'slow').sum())}، خامل {int((s['status'] == 'dormant').sum())}، "
              f"اقتراحات {len(a)} (منها {int(a['approved'].sum())} موافق عليها)")
        print("  ", impact(d, log))
