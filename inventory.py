"""StockRescue - المكون 3: محلل المخزون

صباح يوم X: نحط كل منتج في كل فرع في قسم، ونحسب كم ريال نايم فيه.

  أيام التغطية = مخزون الصبح ÷ البيع اليومي المتوقع (mid)

  الأقسام:
    thriving (مزدهر) : يكفي 30 يوم أو أقل
    slow     (راكد)  : يكفي أكثر من 30 يوم، وفيه فرع ثاني محتاجه
    dormant  (خامل)  : يكفي أكثر من 30 يوم، وما أحد محتاجه

  العلامات (للمزدهر):
    stockout_soon (قرب يخلص) : يكفي أقل من 4 أيام
    watch (على الحد)         : العادي يقول تمام، بس لو الأسبوع زحمة (high) يكفي أقل من 4

  "محتاجه" = فرع ثاني مخزونه من نفس المنتج ما يكفي أسبوع (التوريد مرة بالأسبوع)
  البضاعة الزايدة (idle_money_sar) = (المخزون − حاجة 30 يوم) × سعر البيع، للراكد والخامل بس

الدالة الرئيسية:
  get_status(date) -> جدول 100 صف (5 فروع × 20 منتج)

يحتاج في نفس المجلد: data.csv و forecast.py و forecasts.csv
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import forecast as F

# ─────────────────────────────────────────────
# الإعدادات
# ─────────────────────────────────────────────

# مكان data.csv: نفس المجلد اللي فيه هذا الملف
DATA_PATH = Path(__file__).parent / "data.csv"

# حدود الأقسام (بالأيام)
STOCKOUT_DAYS = 4     # أقل من كذا = قرب يخلص
OVERSTOCK_DAYS = 30   # أكثر من كذا = زايد (راكد أو خامل)
NEED_DAYS = 7         # أقل من كذا = الفرع محتاج (التوريد مرة بالأسبوع)

# أقل بيع يومي نقسم عليه، عشان ما نقسم على صفر (نفس اللي في notebook التوقع)
MIN_DAILY_SALES = 0.1

# الأعمدة اللي نحتاجها من الداتا
INFO_COLUMNS = [
    "date", "store_id", "store_name", "zone",
    "product_id", "product_name", "category", "unit_price",
    "stock_open",
]

# أعمدة الجدول النهائي، بالترتيب اللي اتفقنا عليه
OUTPUT_COLUMNS = [
    "date", "store_id", "store_name", "zone",
    "product_id", "product_name", "category", "unit_price",
    "current_stock", "expected_daily_sales", "days_of_coverage",
    "status", "alert", "needed_elsewhere",
    "excess_qty", "idle_money_sar",
]


# ─────────────────────────────────────────────
# الخطوة 2: قراءة الداتا
# ─────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_data():
    """نقرا data.csv مرة وحدة بس، ونحفظه في الذاكرة."""
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


def get_day_rows(date):
    """ترجع صفوف يوم واحد من أيام المحاكاة: 100 صف."""
    df = load_data()
    day = pd.Timestamp(date)

    rows = df[(df["date"] == day) & (df["split"] == "simulation")]

    if rows.empty:
        raise ValueError(f"التاريخ {date} مو من أيام المحاكاة (2023-12-03 إلى 2024-01-01)")

    rows = rows[INFO_COLUMNS].rename(columns={"stock_open": "current_stock"})
    return rows.reset_index(drop=True)


# ─────────────────────────────────────────────
# الخطوة 3: ربط التوقع
# ─────────────────────────────────────────────

def get_day_forecast(date):
    """ترجع توقع البيع اليومي لكل منتج في كل فرع: 100 صف."""
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    fc = F.forecast_all(day)

    fc = fc[["store_id", "product_id", "mid", "high"]].rename(columns={
        "mid": "expected_daily_sales",
        "high": "expected_daily_sales_high",
    })
    return fc


def attach_forecast(rows, date):
    """تلصق التوقع جنب المخزون، كل منتج في كل فرع مع توقعه."""
    fc = get_day_forecast(date)

    merged = rows.merge(fc, on=["store_id", "product_id"], how="left", validate="one_to_one")

    if merged["expected_daily_sales"].isna().any():
        raise ValueError(f"فيه منتجات ما لها توقع في {date}")

    return merged


# ─────────────────────────────────────────────
# الخطوة 4: أيام التغطية
# ─────────────────────────────────────────────

def add_coverage(df):
    """تضيف أيام التغطية: كم يوم يكفي المخزون."""
    df = df.copy()

    sales = df["expected_daily_sales"].clip(lower=MIN_DAILY_SALES)
    sales_high = df["expected_daily_sales_high"].clip(lower=MIN_DAILY_SALES)

    df["days_of_coverage"] = df["current_stock"] / sales
    df["days_of_coverage_high"] = df["current_stock"] / sales_high   # النسخة المتشائمة
    return df


# ─────────────────────────────────────────────
# الخطوة 5: الأقسام والعلامات
# ─────────────────────────────────────────────

def add_status(df):
    """تضيف القسم والعلامة، وهل فيه فرع ثاني محتاج نفس المنتج."""
    df = df.copy()
    days = df["days_of_coverage"]
    days_high = df["days_of_coverage_high"]

    # 1) هل فيه فرع ثاني محتاج نفس المنتج؟
    needs = days < NEED_DAYS
    needy_branches = needs.groupby(df["product_id"]).transform("sum")
    df["needed_elsewhere"] = (needy_branches - needs.astype(int)) > 0

    # 2) القسم
    overstock = days > OVERSTOCK_DAYS
    df["status"] = np.select(
        [overstock & df["needed_elsewhere"], overstock],
        ["slow", "dormant"],
        default="thriving",
    )

    # 3) العلامة (للمزدهر بس)
    df["alert"] = np.select(
        [days < STOCKOUT_DAYS, days_high < STOCKOUT_DAYS],
        ["stockout_soon", "watch"],
        default="",
    )
    return df


# ─────────────────────────────────────────────
# الخطوة 6: البضاعة الزايدة
# ─────────────────────────────────────────────

def add_idle_money(df):
    """تضيف الكمية الزايدة عن حاجة الشهر، وقيمتها بسعر البيع."""
    df = df.copy()

    sales = df["expected_daily_sales"].clip(lower=MIN_DAILY_SALES)
    month_need = OVERSTOCK_DAYS * sales                     # حاجة الشهر
    excess = np.floor(df["current_stock"] - month_need)    # الزايد، مقرب لتحت

    is_overstock = df["status"].isin(["slow", "dormant"])
    df["excess_qty"] = np.where(is_overstock, excess, 0).astype(int)
    df["idle_money_sar"] = df["excess_qty"] * df["unit_price"]
    return df


# ─────────────────────────────────────────────
# الخطوة 7: الدالة الرئيسية
# ─────────────────────────────────────────────

def get_status(date, stock=None):
    """حالة كل منتج في كل فرع صباح يوم date.

    مثال: get_status("2023-12-03")
    stock: اختياري. مخزون بديل (Series مفتاحها store_id و product_id)،
           يستخدمه simulate.py بعد تطبيق الموافقات. لو ما انعطى نستخدم stock_open.
    ترجع جدول 100 صف بالأعمدة اللي في OUTPUT_COLUMNS.
    """
    df = get_day_rows(date)
    if stock is not None:
        key = pd.MultiIndex.from_frame(df[["store_id", "product_id"]])
        df["current_stock"] = stock.reindex(key).to_numpy()
        if df["current_stock"].isna().any():
            raise ValueError("المخزون البديل ناقص: لازم يكون فيه كل منتج في كل فرع (100 صف)")
    df = attach_forecast(df, date)
    df = add_coverage(df)
    df = add_status(df)
    df = add_idle_money(df)

    # ترتيب وتنظيف للعرض
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["current_stock"] = df["current_stock"].astype(int)
    df["days_of_coverage"] = df["days_of_coverage"].round(1)

    df = df[OUTPUT_COLUMNS].sort_values(["store_id", "product_id"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    d = F.available_dates()[0]
    s = get_status(d)
    print(f"حالة يوم {d}:")
    print(s["status"].value_counts().to_string())
    print("قرب يخلص:", (s["alert"] == "stockout_soon").sum())
    print("البضاعة الزايدة:", f"{s['idle_money_sar'].sum():,} ريال")
