# app.py — final stable version
import os
import inspect
import pandas as pd
import streamlit as st
import yaml
from yaml.loader import SafeLoader
from dotenv import load_dotenv

# Optional: backend & auth
_HAS_BACKEND = True
try:
    from ingest_and_search import semantic_search
except Exception:
    semantic_search = None
    _HAS_BACKEND = False

_HAS_AUTH = True
try:
    import streamlit_authenticator as stauth
except Exception:
    stauth = None
    _HAS_AUTH = False

# ---------- 0) Page & env ----------
st.set_page_config(page_title="Amazon Semantic Search", page_icon="🛍️", layout="wide")
load_dotenv(override=True)
st.markdown("✅ *UI loaded*")  # sentinel so the page is never blank

# ---------- 1) Auth helpers (robust) ----------
# ---------- Auth (robust; never leaves page blank) ----------
import os, inspect
import yaml
from yaml.loader import SafeLoader

try:
    import streamlit_authenticator as stauth
    _HAS_AUTH = True
except Exception:
    stauth, _HAS_AUTH = None, False

@st.cache_resource
def _load_auth_cfg(path: str = "auth_config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=SafeLoader)

def _build_authenticator(cfg):
    if not _HAS_AUTH:
        return None
    # Newer API prefers keyword args; fall back to positional for older versions
    try:
        return stauth.Authenticate(
            credentials=cfg["credentials"],
            cookie_name=cfg["cookie"]["name"],
            key=cfg["cookie"]["key"],
            cookie_expiry_days=cfg["cookie"]["expiry_days"],
            preauthorized=cfg.get("preauthorized", None),
        )
    except TypeError:
        return stauth.Authenticate(
            cfg["credentials"],
            cfg["cookie"]["name"],
            cfg["cookie"]["key"],
            cfg["cookie"]["expiry_days"],
            cfg.get("preauthorized", None),
        )

def login_or_guest():
    """
    Returns a 4-tuple: (state, display_name, authenticator_or_None, msg)
      state ∈ {"AUTHED", "GUEST", "WAITING"}
    """
    # Optional bypass for debugging
    if os.getenv("FORCE_GUEST", "0") == "1":
        return "GUEST", "Guest", None, "Auth bypassed via FORCE_GUEST=1."

    if not _HAS_AUTH:
        return "GUEST", "Guest", None, "Authentication package not installed."

    try:
        cfg = _load_auth_cfg()
    except Exception:
        return "GUEST", "Guest", None, "auth_config.yaml missing or invalid."

    authenticator = _build_authenticator(cfg)

    name = username = None
    auth_status = None
    try:
        sig = inspect.signature(authenticator.login)
        params = sig.parameters
    except Exception:
        params = {}

    try:
        if "fields" in params and "location" in params:
            fields = {"Form name": "Login", "Username": "Username", "Password": "Password"}
            result = authenticator.login(location="main", fields=fields, key="login_v4") \
                     if "key" in params else authenticator.login(location="main", fields=fields)
            if result is None:
                # Form is on screen; do NOT st.stop()
                return "WAITING", None, authenticator, None
            name, auth_status, username = result

        elif len(params) >= 2:
            if "key" in params:
                name, auth_status, username = authenticator.login("main", "Login", key="login_v3")
            else:
                name, auth_status, username = authenticator.login("main", "Login")
            if auth_status is None:
                return "WAITING", None, authenticator, None

        else:
            out = authenticator.login("main")
            if isinstance(out, tuple) and len(out) == 3:
                name, auth_status, username = out
            else:
                auth_status = st.session_state.get("authentication_status", None)
                name = st.session_state.get("name")
                username = st.session_state.get("username")
            if auth_status is None:
                return "WAITING", None, authenticator, None

    except Exception as e:
        return "GUEST", "Guest", None, f"Authenticator error: {e}"

    if auth_status is False:
        # Wrong credentials — keep the form on screen
        st.error("Username/password is incorrect.")
        return "WAITING", None, authenticator, None

    if auth_status is not True:
        # Defensive fallback
        return "GUEST", "Guest", None, "Login did not complete."

    return "AUTHED", (name or username or "User"), authenticator, None


# ---------- Gate ----------
state, user_name, authenticator, msg = login_or_guest()

if msg:
    st.sidebar.warning(msg)

if state == "AUTHED":
    if authenticator:
        try:
            authenticator.logout(button_name="Logout", location="sidebar")
        except TypeError:
            authenticator.logout("Logout", "sidebar")
    st.sidebar.success(f"Logged in as **{user_name}**")

elif state == "GUEST":
    st.sidebar.info("Continuing as **Guest** (UI will render).")

elif state == "WAITING":
    # Login form is visible on the page (drawn by the authenticator above)
    st.info("Please complete the login form above to continue.")
    # IMPORTANT: no st.stop() here — allow rest of page to exist if the lib hiccups

# ---------- Continue with main UI ----------
st.sidebar.success(f"Logged in as **{user_name}**")
st.title("🛍️ Amazon Shopping Semantic Search")

# ---------- 3) Sidebar controls ----------
with st.sidebar:
    st.header("Filters")
    category_input = st.text_input("Category contains", value="",
                                   help='Case-insensitive substring match on a category-like field if present.')
    min_rating = st.slider("Min rating", 0.0, 5.0, 0.0, 0.1)
    price_min, price_max = st.slider("Price range ($)", 0, 1000, (0, 1000))

    st.divider()
    st.header("Retrieval & scoring")
    agg = st.selectbox("Document aggregation", ["max", "topm_avg"], index=0)
    k_doc = st.number_input("Candidate docs (k_doc)", 50, 2000, 400, step=50)
    m = st.number_input("Top-M per ASIN (for topm_avg)", 1, 20, 3, step=1)
    product_w = st.slider("Product weight", 0.0, 1.0, 0.6, 0.05)
    review_w = st.slider("Review weight", 0.0, 1.0, 0.4, 0.05)
    probes = st.number_input("IVFFlat probes", 1, 200, 10, step=1)

    st.divider()
    ui_only = st.toggle("UI-only test mode (skip backend)",
                        value=not _HAS_BACKEND,
                        help="Show sample rows to verify the UI renders.")

# ---------- 4) Query row ----------
c1, c2 = st.columns([4, 1])
with c1:
    query = st.text_input("Search",
                          placeholder="e.g., vitamin C serum for sensitive skin",
                          key="query_box")
with c2:
    top_k = st.number_input("Top-K", min_value=5, max_value=100, value=20, step=5)

go = st.button("🔎 Search", type="primary", use_container_width=True)

# ---------- 5) Helpers ----------
def _product_link(asin, title):
    if not asin or not title:
        return title or "(no title)"
    return f"[{title}](https://www.amazon.com/dp/{asin})"

def _pick_category_column(df: pd.DataFrame):
    for c in ["category", "main_category", "department", "product_category"]:
        if c in df.columns:
            return c
    return None

def _apply_client_filters(df: pd.DataFrame,
                          category_substr: str,
                          min_rating_val: float,
                          pmin: float, pmax: float):
    df = df.copy()
    # Only apply rating filter when rating exists
    if "rating_avg" in df.columns and min_rating_val > 0:
        df = df[df["rating_avg"].fillna(-1) >= float(min_rating_val)]
    # Only apply price filter when price exists and range is narrower than wide-open
    full_span = (pmin <= 0 and pmax >= 1000)
    if "price" in df.columns and not full_span:
        df = df[(df["price"].fillna(-1) >= float(pmin)) & (df["price"].fillna(1e9) <= float(pmax))]
    cat_col = _pick_category_column(df)
    if category_substr and cat_col:
        df = df[df[cat_col].astype(str).str.contains(category_substr, case=False, na=False)]
    return df

def _render_results(df: pd.DataFrame):
    if df.empty:
        st.warning("No results after filtering. Try broadening filters.")
        return
    show_cols = []
    if {'title', 'asin'}.issubset(df.columns):
        df = df.copy()
        df['Product'] = df.apply(lambda r: _product_link(r.get('asin'), r.get('title')), axis=1)
        show_cols.append('Product')
    for c in ['brand', 'price', 'rating_avg', 'rating_count', 'blend', 'best_vec', 'best_ft', 'asin']:
        if c in df.columns:
            show_cols.append(c)
    st.subheader("Results")
    st.caption("Sorted by blended semantic + full-text relevance (where available)")
    st.dataframe(
        df[show_cols].rename(columns={
            'brand': 'Brand', 'price': 'Price',
            'rating_avg': 'Avg Rating', 'rating_count': '# Ratings',
            'blend': 'Score', 'best_vec': 'Vec Score', 'best_ft': 'FT Score', 'asin': 'ASIN'
        }),
        use_container_width=True,
        hide_index=True
    )
    st.markdown("---")
    for _, r in df.head(min(len(df), 8)).iterrows():
        title = r.get('title', '(no title)')
        asin = r.get('asin')
        brand = r.get('brand', '')
        price = r.get('price')
        rating = r.get('rating_avg')
        count = r.get('rating_count')
        colA, colB = st.columns([5, 2], vertical_alignment="center")
        with colA:
            if asin:
                st.markdown(f"**[{title}](https://www.amazon.com/dp/{asin})**")
            else:
                st.markdown(f"**{title}**")
            meta = []
            if brand: meta.append(f"Brand: {brand}")
            if price is not None: meta.append(f"Price: ${price:,.2f}")
            if rating is not None and count is not None:
                meta.append(f"⭐ {rating:.1f} ({int(count)} reviews)")
            st.write(" · ".join(meta))
        with colB:
            if 'blend' in r and pd.notnull(r['blend']):
                st.metric("Relevance", f"{r['blend']:.3f}")

# ---------- 6) Run search ----------
if go:
    if not query.strip():
        st.warning("Please enter a query.")
        st.stop()

    # ---- UI-only mode (no backend) ----
    if ui_only or not _HAS_BACKEND:
        st.info("UI-only mode: showing sample rows (backend skipped).")
        fake = pd.DataFrame([
            dict(title="Vitamin C Face Serum 20%", asin="B00TEST001", brand="GlowCo",
                 price=19.99, rating_avg=4.5, rating_count=1287, blend=0.912, category="Beauty"),
            dict(title="Retinol Night Moisturizer", asin="B00TEST002", brand="SkinLab",
                 price=16.49, rating_avg=4.3, rating_count=842, blend=0.881, category="Beauty"),
            dict(title="Waterproof Liquid Eyeliner", asin="B00TEST003", brand="LineUp",
                 price=11.99, rating_avg=4.2, rating_count=2219, blend=0.869, category="Beauty"),
        ]).head(int(top_k))

        # Toggle filters + counts
        apply_filters = st.sidebar.checkbox("Apply client-side filters", value=True)
        if apply_filters:
            df_view = _apply_client_filters(fake, category_input, min_rating, price_min, price_max)
        else:
            df_view = fake

        st.caption(f"Requested Top-K: {int(top_k)} · Retrieved: {len(fake)} · After filters: {len(df_view)}")
        _render_results(df_view)
        st.stop()

    # ---- Real backend ----
    try:
        with st.spinner("Searching…"):
            results = semantic_search(
                query,
                k_doc=int(k_doc),
                k_final=int(top_k),
                product_weight=float(product_w),
                review_weight=float(review_w),
                agg=agg,
                m=int(m),
                probes=int(probes),
            )

        if not results:
            st.warning("No results found. Try a broader query.")
            st.stop()

        df = pd.DataFrame(results)

        # Toggle filters + counts
        apply_filters = st.sidebar.checkbox("Apply client-side filters", value=True)
        if apply_filters:
            df_view = _apply_client_filters(df, category_input, min_rating, price_min, price_max)
        else:
            df_view = df

        st.caption(f"Requested Top-K: {int(top_k)} · Retrieved: {len(df)} · After filters: {len(df_view)}")
        _render_results(df_view)

    except Exception as e:
        st.error(f"Search failed: {e}")
        st.exception(e)
        st.stop()
else:
    st.info("Enter a query and click **Search**.")
