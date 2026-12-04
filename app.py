"""StockRescue - المكون 6: الواجهة (Streamlit)

التشغيل:  py -m streamlit run app.py
القاعدة الذهبية: كل الأرقام تجي من الدوال، والواجهة تعرضها بس.

الشاشتين:
  الرئيسية    : اختيار اليوم، الكروت الثلاثة، تقرير الإيجنت، الاقتراحات + موافق، جدول الحالات
  صفحة المنتج : المخزون والتغطية والحالة، رسم توقع 7 أيام، اقتراح المنتج + موافق
"""
import html
import os

import altair as alt
import pandas as pd
import streamlit as st

# ═════════════════════════════════════════════
# 1. الإعداد
# ═════════════════════════════════════════════
st.set_page_config(page_title="StockRescue · هايبر Sall", page_icon="📦", layout="wide")

# مفتاح Groq: من .streamlit/secrets.toml إلى os.environ (قبل أول تقرير)
try:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass   # ما فيه مفتاح: التقرير يطلع من القالب، وما يطيح شي

import agent as A        # noqa: E402  (بعد المفتاح)
import forecast as F     # noqa: E402
import simulate as M     # noqa: E402

DEMO_DAY = "2023-12-16"
DISCOUNT = 0.20          # المحل يخصم 20% بس

# ألوان الحالة على الخلفية الغامقة (خلفية شفافة + نص فاتح)
BADGE = {
    "red":   ("rgba(217,63,63,.22)",  "#FF8F8F"),
    "edge":  ("rgba(242,166,90,.20)", "#F7C896"),
    "amber": ("rgba(224,161,0,.20)",  "#F5C84C"),
    "green": ("rgba(31,157,99,.22)",  "#62D49E"),
    "gray":  ("rgba(138,143,156,.24)", "#C9CDD6"),
}
TYPE_BADGE = {
    "transfer": ("🚚 نقل بين الفروع", "rgba(123,92,224,.30)", "#D9CCFF"),
    "order":    ("📦 طلب من المورد", "rgba(242,166,90,.20)", "#F7C896"),
    "discount": ("🏷️ خصم 20%",       "rgba(255,255,255,.10)", "#E3D6CC"),
}
OK_LABEL = {"transfer": "موافق، انقل", "order": "موافق، اطلب", "discount": "موافق، اخصم"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap');

.stApp, .stApp p, .stApp div, .stApp label, .stApp button, .stApp input, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp span:not([data-testid="stIconMaterial"]) {
  font-family: 'IBM Plex Sans Arabic', system-ui, sans-serif !important;
}
.stApp {
  direction: rtl;
  background:
    radial-gradient(55% 45% at 100% 0%, rgba(242,166,90,.45), transparent 70%),
    radial-gradient(45% 40% at 72% 0%, rgba(224,87,127,.22), transparent 70%),
    radial-gradient(55% 55% at 0% 100%, rgba(123,92,224,.16), transparent 70%),
    linear-gradient(160deg, #2B1E18 0%, #1C1310 50%, #120C0A 100%);
  background-attachment: fixed;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1376px; padding-top: 1.5rem; padding-bottom: 4rem; }
h2.sec { font-size: 20px; font-weight: 500; margin: 0; }

/* الكروت */
.glass { background: rgba(255,255,255,.06); border-radius: 16px; padding: 20px 22px;
         box-shadow: inset 0 0 0 1px rgba(255,255,255,.10); height: 100%; }
.k-head { display:flex; justify-content:space-between; align-items:center; font-size:15px; color:#C9B8AC; }
.k-num  { font-size: 44px; font-weight: 500; line-height: 1.1; margin-top: 8px; }
.k-sub  { font-size: 14px; color: #C9B8AC; }
.muted  { color: #C9B8AC; font-size: 14px; }
.amber  { color: #F2A65A; font-weight: 600; }
.badge  { display:inline-flex; align-items:center; gap:6px; height:28px; padding:0 12px;
          border-radius:999px; font-size:13px; font-weight:500; white-space:nowrap; }
.dot    { width:8px; height:8px; border-radius:50%; display:inline-block; }

/* تقرير الصباح */
.report { background:
    radial-gradient(110% 85% at 100% 0%, rgba(242,166,90,.45), transparent 55%),
    radial-gradient(70% 70% at 70% 0%, rgba(224,87,127,.28), transparent 60%),
    radial-gradient(80% 80% at 0% 100%, rgba(123,92,224,.22), transparent 60%), #1C1310;
  border-radius: 20px; box-shadow: inset 0 0 0 1px rgba(255,255,255,.12); padding: 26px 28px; }
.report p { margin: 0 0 10px; font-size: 17px; line-height: 1.75; color: #F3E8DF; }
.report .foot { margin-top: 16px; padding-top: 12px; border-top: 1px solid #3A2C24;
                font-size: 12.5px; color: #CDB9AA; }

/* بطاقات الاقتراحات (st.container(border=True)) */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,.06); border-radius: 16px !important;
  border: 1px solid rgba(255,255,255,.10) !important;
}
.s-title  { margin: 8px 0 4px; font-size: 18px; font-weight: 500; line-height: 1.35; }
.s-reason { font-size: 14px; color: #DCCDC2; }
.s-value  { font-size: 14px; color: #DCCDC2; margin-top: 6px; }
.done     { display:inline-flex; align-items:center; height:36px; padding:0 14px; border-radius:999px;
            background: rgba(31,157,99,.22); color:#62D49E; font-size:14px; font-weight:500; }

/* الأزرار */
button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #7B5CE0, #E0577F) !important; border: 0 !important;
  color: #fff !important; border-radius: 12px !important; min-height: 44px; font-weight: 500;
}
button[data-testid="stBaseButton-secondary"] { border-radius: 12px !important; min-height: 44px; }

/* الشعار */
.brand { display:flex; align-items:center; gap:12px; }
.brand-icon { width:44px; height:44px; border-radius:10px; flex:none;
  background: linear-gradient(90deg, #7B5CE0, #E0577F, #F2A65A);
  display:flex; align-items:center; justify-content:center; }
.brand-name { font-weight:500; font-size:20px; direction:ltr; text-align:right; line-height:1.2; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

LOGO = """
<div class="brand">
  <div class="brand-icon">
    <svg width="28" height="28" viewBox="0 0 64 64" fill="none" stroke="#1C1310" stroke-width="5"
         stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M48 30C48 10 16 10 16 27"></path><path d="M10 22l6 7 6-7"></path>
      <rect x="5" y="36" width="22" height="20" rx="3.5"></rect>
      <rect x="37" y="36" width="22" height="20" rx="3.5"></rect>
    </svg>
  </div>
  <div>
    <div class="brand-name">StockRescue</div>
    <div class="muted" style="font-size:12px">ايجنت المخزون · هايبر Sall · 5 فروع</div>
  </div>
</div>
"""


# ═════════════════════════════════════════════
# دوال عرض صغيرة (تنسيق بس، بدون حساب)
# ═════════════════════════════════════════════
def esc(x):
    return html.escape(str(x))


def short(name):
    return A.short(name) or "—"


def badge(text, kind):
    bg, fg = BADGE[kind]
    return (f'<span class="badge" style="background:{bg};color:{fg}">'
            f'<span class="dot" style="background:{fg}"></span>{esc(text)}</span>')


def status_of(row, reserved):
    """الكلمة واللون لكل صف، من status و alert زي ما طلعت من المحلل."""
    if row["alert"] == "stockout_soon":
        return "قرب يخلص", "red"
    if row["alert"] == "watch":
        return "على الحد", "edge"
    if row["status"] == "slow":
        return "راكد", "amber"
    if row["status"] == "dormant":
        if row["product_id"] in reserved:
            return "خامل · محجوز للنقل", "gray"
        return "خامل", "gray"
    return "مزدهر", "green"


def day_label(d):
    lab = A.arabic_date(d)
    return lab + " · يوم التوريد" if pd.Timestamp(d).dayofweek == 2 else lab


# ═════════════════════════════════════════════
# 2. التحميل: كل أرقام اليوم من الدوال
# ═════════════════════════════════════════════
def load_day(day):
    status = M.get_status_sim(day)
    return {
        "status": status,
        "actions": M.suggest_actions_sim(day, discount_pct=DISCOUNT),
        "overview": A.get_morning_overview(day),
        "reserved": M.reserved_products(day),
    }


# حالة الصفحة (تبقى بين الـ reruns)
st.session_state.setdefault("page", "home")
st.session_state.setdefault("prod", None)
st.session_state.setdefault("store", None)
st.session_state.setdefault("tbl", 0)


def open_product(product_id, store_id):
    st.session_state.update(page="product", prod=product_id, store=store_id)


def go_home():
    st.session_state.page = "home"
    st.session_state.tbl += 1          # جدول جديد بدون اختيار قديم


def approve_button(row, key):
    """زر موافق، أو "✅ تمت الموافقة". الضغطة تحفظ في approvals.csv بس."""
    if row["approved"]:
        st.markdown('<span class="done">✅ تمت الموافقة</span>', unsafe_allow_html=True)
    elif st.button(OK_LABEL[row["type"]], key=key, type="primary"):
        M.approve(row)
        st.rerun()


def suggestion_card(row, key):
    label, bg, fg = TYPE_BADGE[row["type"]]
    qty = f"{int(row['qty']):,}"
    if row["type"] == "transfer":
        title = f"انقل {qty} حبة من {short(row['from_store'])} إلى {short(row['to_store'])}"
        value = f'تنقذ مبيعات بـ<span class="amber">{int(row["value_sar"]):,} ريال</span>'
    elif row["type"] == "order":
        title = f"اطلب {qty} حبة لفرع {short(row['to_store'])}"
        value = (f'تحمي مبيعات بـ<span class="amber">{int(row["value_sar"]):,} ريال</span>'
                 f' · بتفوتك تقريباً {int(row["lost_before_arrival_sar"]):,} ريال قبل ما يوصل')
    else:
        title = f"خصم 20% على {qty} حبة في {short(row['from_store'])}"
        value = f'يرجع لك <span class="amber">{int(row["value_sar"]):,} ريال</span> كاش لو انباع'
    urgent = badge("عاجل", "red") if row["priority"] == "urgent" else ""

    with st.container(border=True):
        st.markdown(
            f"""<div class="k-head" style="font-size:13px">
                  <span style="display:flex;gap:6px"><span class="badge" style="background:{bg};color:{fg}">{label}</span>{urgent}</span>
                  <span>{esc(row['product_name'])}</span>
                </div>
                <div class="s-title">{esc(title)}</div>
                <div class="s-reason">{esc(row['reason'])}</div>
                <div class="s-value">{value}</div>""",
            unsafe_allow_html=True,
        )
        approve_button(row, key)


# ═════════════════════════════════════════════
# 3. الشريط العلوي: الشعار + آلة الزمن
# ═════════════════════════════════════════════
days = [d.strftime("%Y-%m-%d") for d in F.available_dates()]
top_right, top_left = st.columns([3, 2], vertical_alignment="center")
with top_right:
    st.markdown(LOGO, unsafe_allow_html=True)
with top_left:
    day = st.selectbox("اليوم (صباح)", days, index=days.index(DEMO_DAY), format_func=day_label)

data = load_day(day)
status, actions, ov, reserved = data["status"], data["actions"], data["overview"], data["reserved"]
st.write("")


# ═════════════════════════════════════════════
# 4. الرئيسية
# ═════════════════════════════════════════════
def home():
    c, ex = ov["counts"], ov["excess_value_sar"]

    # ── الكروت الثلاثة ──
    edge = f' · و{c["on_edge"]} على الحد' if c["on_edge"] else ""
    reserved_line = (f'<br>منها محجوز للنقل {c["dormant_reserved"]} بقيمة {ex["dormant_reserved"]:,} ريال'
                     if c["dormant_reserved"] else "")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f"""<div class="glass"><div class="k-head">مزدهر{badge("يبيع", "green")}</div>
            <div class="k-num">{c["thriving"]}</div>
            <div class="k-sub">منها <b style="color:#FF8F8F">{c["stockout_soon"]} قرب يخلص</b> خلال {ov["stockout_threshold_days"]} أيام{edge}</div>
            </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""<div class="glass"><div class="k-head">راكد{badge("فرع ثاني يحتاجه", "amber")}</div>
            <div class="k-num">{c["slow"]}</div>
            <div class="k-sub">بضاعة زايدة بقيمة <span class="amber">{ex["slow"]:,} ريال</span></div>
            </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""<div class="glass"><div class="k-head">خامل{badge("ما أحد يحتاجه", "gray")}</div>
            <div class="k-num">{c["dormant_for_discount"] + c["dormant_reserved"]}</div>
            <div class="k-sub">بضاعة زايدة للخصم بقيمة <span class="amber">{ex["dormant_for_discount"]:,} ريال</span>{reserved_line}</div>
            </div>""", unsafe_allow_html=True)
    st.write("")

    # ── التقرير (يمين) + الاقتراحات (يسار) ──
    left_report, right_sugs = st.columns([7, 5], gap="medium")
    with left_report:
        with st.spinner("الإيجنت يكتب تقرير الصباح..."):
            rep = A.daily_report(day)
        paras = "".join(f"<p>{esc(line)}</p>" for line in rep["text"].split("\n") if line.strip())
        # علامة صغيرة: ✅ الإيجنت كتب التقرير، أو القالب مع السبب
        if rep["source"] == "template":
            why = esc(rep["problems"][-1])[:160] if rep["problems"] else "ما فيه مفتاح Groq"
            source = ('التقرير من القالب (الإيجنت ما اشتغل)<br>'
                      f'<span style="direction:ltr;unicode-bidi:isolate">السبب: {why}</span>')
        else:
            source = '<span title="الإيجنت كتب التقرير">✅</span>'
        impact = f'فاتتك مبيعات بـ{ov["missed_sales_sar"]:,} ريال في آخر {ov["missed_days"]} يوم'
        if ov["rescued_by_approvals_sar"]:
            impact += f' · موافقاتك أنقذت مبيعات بـ{ov["rescued_by_approvals_sar"]:,} ريال'
        impact = impact + "<br>" if ov["missed_days"] else ""
        st.markdown(f"""<div class="report">
              <div style="font-size:13px;color:#F2A65A;margin-bottom:10px">تقرير الصباح · {esc(A.arabic_date(day))}</div>
              {paras}
              <div class="foot">{impact}{source}</div>
            </div>""", unsafe_allow_html=True)

    with right_sugs:
        n_ok = int(actions["approved"].sum()) if len(actions) else 0
        st.markdown(f'<div class="k-head"><h2 class="sec" style="color:#F6EEE8">الاقتراحات</h2>'
                    f'<span>{len(actions)} اقتراح · {n_ok} تمت الموافقة</span></div>', unsafe_allow_html=True)
        if actions.empty:
            st.markdown('<div class="glass muted">ما فيه اقتراحات جديدة اليوم.</div>', unsafe_allow_html=True)
        else:
            with st.container(height=640, border=False):
                for i, row in actions.iterrows():
                    suggestion_card(row, key=f"ok_{row['action_id']}")

    st.write("")

    # ── جدول حالات المنتجات ──
    h1, h2 = st.columns([2, 3], vertical_alignment="center")
    with h1:
        st.markdown('<h2 class="sec">حالات المنتجات</h2>'
                    '<div class="muted">اضغط على أي صف عشان تفتح صفحة المنتج</div>', unsafe_allow_html=True)
    with h2:
        stores = ["كل الفروع"] + [short(n) for n in status["store_name"].unique()]
        pick = st.segmented_control("الفرع", stores, default="كل الفروع", label_visibility="collapsed",
                                    key="branch")
    view = status if pick in (None, "كل الفروع") else status[status["store_name"].map(short) == pick]

    order = {"red": 0, "edge": 1, "amber": 2, "gray": 3, "green": 4}
    labels = [status_of(r, reserved) for _, r in view.iterrows()]
    dot = {"red": "🔴", "edge": "🟠", "amber": "🟡", "gray": "⚪", "green": "🟢"}
    table = pd.DataFrame({
        "بضاعة زايدة (ريال)": view["idle_money_sar"].values,
        "الحالة": [f"{dot[k]} {t}" for t, k in labels],
        "التغطية (يوم)": view["days_of_coverage"].values,
        "البيع اليومي المتوقع": view["expected_daily_sales"].values,
        "المخزون": view["current_stock"].values,
        "الفرع": view["store_name"].map(short).values,
        "المنتج": view["product_name"].values,
        "_rank": [order[k] for _, k in labels],
        "_pid": view["product_id"].values,
        "_sid": view["store_id"].values,
    }).sort_values(["_rank", "التغطية (يوم)"]).reset_index(drop=True)

    sel = st.dataframe(
        table, hide_index=True, width="stretch", height=460,
        column_order=["بضاعة زايدة (ريال)", "الحالة", "التغطية (يوم)", "البيع اليومي المتوقع",
                      "المخزون", "الفرع", "المنتج"],
        column_config={
            "بضاعة زايدة (ريال)": st.column_config.NumberColumn(format="localized"),
            "التغطية (يوم)": st.column_config.NumberColumn(format="%.1f"),
            "البيع اليومي المتوقع": st.column_config.NumberColumn(format="%.1f"),
            "المخزون": st.column_config.NumberColumn(format="localized"),
        },
        on_select="rerun", selection_mode="single-row", key=f"tbl_{st.session_state.tbl}",
    )
    if sel.selection.rows:
        r = table.iloc[sel.selection.rows[0]]
        open_product(r["_pid"], r["_sid"])
        st.rerun()


# ═════════════════════════════════════════════
# 5. صفحة المنتج
# ═════════════════════════════════════════════
def product_page():
    st.button("→ رجوع للرئيسية", on_click=go_home)

    products = status.drop_duplicates("product_id")[["product_id", "product_name"]]
    names = dict(zip(products["product_id"], products["product_name"]))
    pid = st.session_state.prod or products["product_id"].iloc[0]

    a, b = st.columns([2, 3], vertical_alignment="bottom")
    with a:
        pid = st.selectbox("المنتج", list(names), index=list(names).index(pid), format_func=names.get)
    rows = status[status["product_id"] == pid]
    with b:
        stores = dict(zip(rows["store_id"], rows["store_name"].map(short)))
        dots = {"red": "🔴", "edge": "🟠", "amber": "🟡", "gray": "⚪", "green": "🟢"}
        tags = {r["store_id"]: f"{dots[status_of(r, reserved)[1]]} {stores[r['store_id']]}" for _, r in rows.iterrows()}
        sid = st.session_state.store if st.session_state.store in stores else list(stores)[0]
        sid = st.segmented_control("الفرع", list(stores), default=sid, format_func=tags.get, key=f"seg_{pid}") or sid
    st.session_state.update(prod=pid, store=sid)

    r = rows[rows["store_id"] == sid].iloc[0]
    text, kind = status_of(r, reserved)
    st.markdown(f"""<div style="margin:10px 0 14px">
        <div class="muted">سعر الحبة {int(r["unit_price"]):,} ريال · فرع {esc(short(r["store_name"]))}</div>
        <div style="font-size:40px;font-weight:500;line-height:1.15">{esc(r["product_name"])}</div></div>""",
                unsafe_allow_html=True)

    # ── المربعات الأربعة ──
    money = (f'<div style="font-size:13px;color:#F2A65A;margin-top:6px">بضاعة زايدة بقيمة {int(r["idle_money_sar"]):,} ريال</div>'
             if r["idle_money_sar"] else "")
    boxes = [
        ("المخزون اليوم", f'{int(r["current_stock"]):,} حبة'),
        ("البيع اليومي المتوقع", f'{r["expected_daily_sales"]:,.1f} حبة'),
        ("التغطية", f'{r["days_of_coverage"]:,.1f} يوم'),
    ]
    cols = st.columns(4)
    for col, (lab, val) in zip(cols, boxes):
        col.markdown(f'<div class="glass"><div class="muted">{lab}</div>'
                     f'<div style="font-size:34px;font-weight:500">{val}</div></div>', unsafe_allow_html=True)
    cols[3].markdown(f'<div class="glass"><div class="muted">الحالة</div>'
                     f'<div style="margin-top:10px">{badge(text, kind)}</div>{money}</div>', unsafe_allow_html=True)
    st.write("")

    # ── رسم التوقع + اقتراح المنتج ──
    chart_col, note_col = st.columns([8, 4], gap="medium")
    with chart_col:
        fc = F.forecast(sid, pid, day)
        fc["اليوم"] = [A.arabic_date(d) for d in fc["target_date"]]
        x = alt.X("اليوم:N", sort=list(fc["اليوم"]), title=None, axis=alt.Axis(labelAngle=0))
        band = alt.Chart(fc).mark_area(opacity=.35, color="#A68BFF").encode(
            x=x, y=alt.Y("low:Q", title="حبة باليوم"), y2="high:Q")
        line = alt.Chart(fc).mark_line(color="#B39BFF", strokeWidth=3, point=True).encode(
            x=x, y="mid:Q",
            tooltip=[alt.Tooltip("اليوم:N"), alt.Tooltip("low:Q", title="أقل", format=".1f"),
                     alt.Tooltip("mid:Q", title="التوقع", format=".1f"),
                     alt.Tooltip("high:Q", title="أعلى", format=".1f")])
        chart = (band + line).properties(height=300).configure(background="transparent").configure_axis(
            labelColor="#C9B8AC", titleColor="#C9B8AC", gridColor="rgba(255,255,255,.07)",
            domainColor="rgba(255,255,255,.16)", labelFont="IBM Plex Sans Arabic", titleFont="IBM Plex Sans Arabic")
        st.markdown(f'<h2 class="sec">توقع البيع 7 أيام · فرع {esc(short(r["store_name"]))}</h2>'
                    '<div class="muted">الخط: توقع Chronos · المساحة: من أقل رقم لأعلى رقم متوقع</div>',
                    unsafe_allow_html=True)
        st.altair_chart(chart, width="stretch")

    with note_col:
        mine = actions[(actions["product_id"] == pid) &
                       ((actions["from_store_id"] == sid) | (actions["to_store_id"] == sid))]
        st.markdown('<h2 class="sec">اقتراح هالمنتج</h2>', unsafe_allow_html=True)
        if mine.empty:
            if text == "خامل · محجوز للنقل":
                note = "خامل، بس محجوز للنقل. لا تخصمه لأن الفروع الثانية بتحتاجه."
            else:
                note = f"ما فيه اقتراح اليوم لهالمنتج في هالفرع. المخزون يكفي {r['days_of_coverage']:,.1f} يوم."
            st.markdown(f'<div class="report"><p>{esc(note)}</p></div>', unsafe_allow_html=True)
        else:
            for _, row in mine.iterrows():
                suggestion_card(row, key=f"pp_{row['action_id']}")


if st.session_state.page == "product":
    product_page()
else:
    home()

# ═════════════════════════════════════════════
# قبل الديمو: تصفير الموافقات
# ═════════════════════════════════════════════
st.write("")
with st.expander("إعدادات الديمو"):
    st.caption("يمسح كل الموافقات (approvals.csv) ويرجع التقارير من جديد. استخدمه قبل العرض بس.")
    if st.button("صفّر الموافقات"):
        M.reset_approvals()
        A.clear_cache()
        st.rerun()
