"""StockRescue - المكون 2: التوقع

يقرا التوقعات الجاهزة من forecasts.csv (يطلعها forecast.ipynb بـ Chronos-Bolt)،
عشان الفريق ما يحتاج يثبّت Chronos ولا torch، والنتيجة ترجع فوراً.

صباح يوم X: نتوقع من X إلى X+6، باستخدام الطلب لين X-1 بس.
  low  = 10% من المرات يجي الطلب أقل منه
  mid  = التوقع
  high = 10% من المرات يجي الطلب أكثر منه

الدوال:
  forecast(store, product, date)  -> 7 أيام لمنتج واحد في فرع واحد
  forecast_all(date)              -> متوسط البيع اليومي المتوقع لكل المنتجات في كل الفروع
  available_dates()               -> الأيام اللي لها توقع
"""
from pathlib import Path
import pandas as pd

_FILE = Path(__file__).parent / "forecasts.csv"
_cache = None


def _load():
    global _cache
    if _cache is None:
        _cache = pd.read_csv(_FILE, parse_dates=["run_date", "target_date"])
    return _cache


def available_dates():
    """الأيام اللي نقدر نطلع لها توقع (أيام المحاكاة)"""
    return sorted(_load()["run_date"].dt.date.unique())


def _check_date(date):
    date = pd.Timestamp(date)
    if date.date() not in available_dates():
        d = available_dates()
        raise ValueError(f"ما فيه توقع ليوم {date.date()}. الأيام المتاحة: {d[0]} إلى {d[-1]}")
    return date


def forecast(store, product, date):
    """توقع 7 أيام لمنتج في فرع، صباح يوم date.

    مثال: forecast("S001", "P0001", "2023-12-03")
    ترجع جدول: target_date, h, low, mid, high  (7 صفوف)
    """
    date = _check_date(date)
    fc = _load()
    out = fc[(fc["run_date"] == date) & (fc["store_id"] == store) & (fc["product_id"] == product)]
    if out.empty:
        raise ValueError(f"ما فيه توقع للفرع {store} والمنتج {product}")
    return out[["target_date", "h", "low", "mid", "high"]].reset_index(drop=True)


def forecast_all(date):
    """متوسط البيع اليومي المتوقع للأسبوع الجاي، لكل المنتجات في كل الفروع (100 صف).

    هذا اللي يحتاجه محلل المخزون:
        أيام التغطية = المخزون ÷ mid
    و spread يقيس الثقة: كل ما كبر، التوقع أقل ثقة.
    ترجع جدول: store_id, product_id, low, mid, high, spread
    """
    date = _check_date(date)
    fc = _load()
    out = (fc[fc["run_date"] == date]
           .groupby(["store_id", "product_id"], as_index=False)[["low", "mid", "high"]]
           .mean())
    out["spread"] = (out["high"] - out["low"]) / out["mid"].clip(lower=0.1)
    return out.round(2)


if __name__ == "__main__":
    d = available_dates()
    print("الأيام:", d[0], "->", d[-1], f"({len(d)} يوم)")
    print(forecast("S001", "P0001", d[0]))
    print(forecast_all(d[0]).head())
