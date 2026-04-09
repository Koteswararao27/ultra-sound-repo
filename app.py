import io
import zipfile

import streamlit as st
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="UltraClear — Ultrasound Denoising",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
    --bg:#0a0e17; --surface:#111827; --surface2:#1a2235;
    --accent:#00d4ff; --text:#e2e8f0; --muted:#64748b;
    --border:rgba(0,212,255,0.15);
}
.stApp { background-color:var(--bg); color:var(--text); }
section[data-testid="stSidebar"] {
    background:var(--surface) !important;
    border-right:1px solid var(--border) !important;
}
.hero {
    text-align:center; padding:2rem 1rem 1.5rem;
    background:linear-gradient(135deg,#0a0e17,#0d1b2e,#0a0e17);
    border-bottom:1px solid var(--border); margin-bottom:1.5rem;
}
.hero h1 {
    font-size:2.4rem; font-weight:700; margin:0 0 .3rem;
    background:linear-gradient(90deg,#00d4ff,#0066ff);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.hero p { color:var(--muted); font-size:1rem; margin:0; }
.card {
    background:var(--surface); border:1px solid var(--border);
    border-radius:12px; padding:1rem; text-align:center; margin-bottom:.8rem;
}
.card .lbl {
    font-size:.68rem; color:var(--muted); text-transform:uppercase;
    letter-spacing:1.5px; margin-bottom:.3rem;
}
.card .val { font-size:1.5rem; font-weight:700; color:var(--accent); }
.cap {
    text-align:center; font-size:.7rem; color:var(--muted);
    text-transform:uppercase; letter-spacing:1px; margin-top:.3rem;
}
.ok {
    background:rgba(16,185,129,.08); border:1px solid rgba(16,185,129,.3);
    border-radius:8px; padding:.7rem 1rem; color:#10b981;
    font-size:.85rem; margin:.8rem 0;
}
.stDownloadButton>button {
    background:var(--surface2) !important; color:var(--accent) !important;
    border:1px solid var(--border) !important; border-radius:8px !important;
    width:100% !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🔬 UltraClear</h1>
  <p>Speckle Noise Reduction for Ultrasound Images</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DENOISING FUNCTIONS — opencv + numpy ONLY. No skimage. No scipy. No pywt.
# ══════════════════════════════════════════════════════════════════════════════

def do_gaussian(img, ksize, sigma):
    ksize = int(ksize) | 1
    return cv2.GaussianBlur(img, (ksize, ksize), float(sigma))

def do_median(img, ksize):
    ksize = int(ksize) | 1
    return cv2.medianBlur(img, ksize)

def do_bilateral(img, d, sc, ss):
    d = max(5, int(d) | 1)
    return cv2.bilateralFilter(img, d, float(sc), float(ss))

def do_nlm(img, h, tw, sw):
    tw = max(5, int(tw) | 1)
    sw = max(tw + 6, int(sw) | 1)
    return cv2.fastNlMeansDenoising(img, None,
                                    h=float(h),
                                    templateWindowSize=tw,
                                    searchWindowSize=sw)

def do_anisotropic(img, iters, kappa, gamma):
    a = img.astype(np.float64)
    k = float(kappa) + 1e-8
    g = float(gamma)
    for _ in range(int(iters)):
        n = np.roll(a,-1,0)-a; s = np.roll(a,1,0)-a
        e = np.roll(a,-1,1)-a; w = np.roll(a,1,1)-a
        a += g*(np.exp(-(n/k)**2)*n + np.exp(-(s/k)**2)*s +
                np.exp(-(e/k)**2)*e + np.exp(-(w/k)**2)*w)
    return np.clip(a, 0, 255).astype(np.uint8)

def do_dct(img, thresh):
    f = img.astype(np.float32)
    h, w = f.shape
    ph, pw = (8-h%8)%8, (8-w%8)%8
    p = np.pad(f, ((0,ph),(0,pw)), mode='reflect')
    d = cv2.dct(p)
    d[np.abs(d) < float(thresh)] = 0.0
    return np.clip(cv2.idct(d)[:h,:w], 0, 255).astype(np.uint8)

def do_tv(img, weight, iters):
    u  = img.astype(np.float64) / 255.0
    f  = u.copy()
    px = np.zeros_like(u); py = np.zeros_like(u)
    bx = np.zeros_like(u); by = np.zeros_like(u)
    lam = max(float(weight) * 2, 1e-6)
    for _ in range(int(iters)):
        u   = (f + lam*((px - np.roll(px,1,1)) + (py - np.roll(py,1,0)))) / (1 + 1e-6)
        ux  = np.roll(u,-1,1) - u + bx
        uy  = np.roll(u,-1,0) - u + by
        nr  = np.sqrt(ux**2 + uy**2 + 1e-8)
        t   = np.maximum(nr - float(weight)/lam, 0.0) / nr
        px  = t*ux; py = t*uy
        bx += np.roll(u,-1,1) - u - px
        by += np.roll(u,-1,0) - u - py
    return np.clip(u*255, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
# METRICS — opencv + numpy ONLY. No skimage. No scipy. No pywt.
# ══════════════════════════════════════════════════════════════════════════════

def noise_level(img):
    lap = cv2.Laplacian(img.astype(np.uint8), cv2.CV_64F)
    return round(float(np.std(lap)) / (np.sqrt(2) * 255 + 1e-8) * 100, 2)

def calc_snr(orig, den):
    sig  = float(np.mean(den.astype(np.float64))) + 1e-8
    nois = float(np.std(orig.astype(np.float64) - den.astype(np.float64))) + 1e-8
    return round(20 * np.log10(sig / nois), 2)

def calc_psnr(orig, den):
    mse = float(np.mean((orig.astype(np.float64) - den.astype(np.float64))**2))
    return 99.9 if mse < 1e-10 else round(10 * np.log10(255**2 / mse), 2)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

METHODS = [
    "Non-Local Means (NLM)",
    "Anisotropic Diffusion",
    "Bilateral Filter",
    "Wavelet / DCT",
    "Total Variation (TV)",
    "Gaussian Blur",
    "Median Filter",
]

with st.sidebar:
    st.markdown("### ⚙️ Method")
    method = st.selectbox("Method", METHODS, label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### 🎛️ Parameters")

    # Always initialise every param so nothing is ever undefined
    p_h=10; p_tw=7; p_sw=21
    p_iters=15; p_kappa=50; p_gamma=0.10
    p_d=9; p_sc=75; p_ss=75
    p_thresh=10.0
    p_weight=0.1; p_tv_iter=100
    p_ksize=5; p_sigma=1.5
    p_msize=5

    if method == "Non-Local Means (NLM)":
        p_h   = st.slider("Filter Strength (h)", 3, 30, 10)
        p_tw  = st.slider("Template Window", 5, 13, 7, step=2)
        p_sw  = st.slider("Search Window",  15, 35, 21, step=2)
    elif method == "Anisotropic Diffusion":
        p_iters = st.slider("Iterations", 5, 50, 15)
        p_kappa = st.slider("Kappa", 10, 150, 50)
        p_gamma = st.slider("Gamma", 0.05, 0.25, 0.10, step=0.01)
    elif method == "Bilateral Filter":
        p_d  = st.slider("Diameter", 5, 19, 9, step=2)
        p_sc = st.slider("Sigma Color", 10, 150, 75)
        p_ss = st.slider("Sigma Space", 10, 150, 75)
    elif method == "Wavelet / DCT":
        p_thresh = st.slider("Threshold", 1.0, 80.0, 10.0, step=0.5)
    elif method == "Total Variation (TV)":
        p_weight  = st.slider("Weight", 0.01, 0.5, 0.1, step=0.01)
        p_tv_iter = st.slider("Iterations", 20, 200, 100, step=10)
    elif method == "Gaussian Blur":
        p_ksize = st.slider("Kernel Size", 3, 15, 5, step=2)
        p_sigma = st.slider("Sigma", 0.5, 5.0, 1.5, step=0.1)
    elif method == "Median Filter":
        p_msize = st.slider("Kernel Size", 3, 11, 5, step=2)

    st.markdown("---")
    st.markdown("### 🖼️ Display")
    show_diff = st.checkbox("Show Noise Map", value=True)
    show_hist = st.checkbox("Show Histogram", value=False)


# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

uploaded_files = st.file_uploader(
    "📤 Upload ultrasound images (PNG / JPG / BMP / TIFF)",
    type=["png", "jpg", "jpeg", "bmp", "tiff"],
    accept_multiple_files=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# DISPATCH
# ══════════════════════════════════════════════════════════════════════════════

def run(img):
    try:
        if method == "Non-Local Means (NLM)":      return do_nlm(img, p_h, p_tw, p_sw)
        if method == "Anisotropic Diffusion":       return do_anisotropic(img, p_iters, p_kappa, p_gamma)
        if method == "Bilateral Filter":            return do_bilateral(img, p_d, p_sc, p_ss)
        if method == "Wavelet / DCT":               return do_dct(img, p_thresh)
        if method == "Total Variation (TV)":        return do_tv(img, p_weight, p_tv_iter)
        if method == "Gaussian Blur":               return do_gaussian(img, p_ksize, p_sigma)
        if method == "Median Filter":               return do_median(img, p_msize)
    except Exception as e:
        st.error(f"Processing error: {e}")
    return img.copy()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

if uploaded_files:
    outputs = []

    for i, f in enumerate(uploaded_files):
        st.markdown("---")
        st.markdown(f"**Image {i+1} — {f.name}**")

        try:
            arr = np.array(Image.open(f).convert("L"), dtype=np.uint8)
        except Exception as e:
            st.error(f"Cannot open {f.name}: {e}")
            continue

        with st.spinner("Denoising…"):
            den = run(arr)

        nb = noise_level(arr)
        na = noise_level(den)
        sv = calc_snr(arr, den)
        pv = calc_psnr(arr, den)

        ncols = 3 if show_diff else 2
        cols  = st.columns(ncols)
        with cols[0]:
            st.image(arr, use_container_width=True, clamp=True)
            st.markdown('<div class="cap">Original</div>', unsafe_allow_html=True)
        with cols[1]:
            st.image(den, use_container_width=True, clamp=True)
            st.markdown('<div class="cap">Denoised</div>', unsafe_allow_html=True)
        if show_diff:
            dm = cv2.convertScaleAbs(cv2.absdiff(arr, den), alpha=4.0)
            with cols[2]:
                st.image(dm, use_container_width=True, clamp=True)
                st.markdown('<div class="cap">Noise Map ×4</div>', unsafe_allow_html=True)

        for col, lbl, val in zip(
            st.columns(4),
            ["Noise Before", "Noise After", "SNR dB", "PSNR dB"],
            [f"{nb}%", f"{na}%", str(sv), str(pv)],
        ):
            col.markdown(
                f'<div class="card"><div class="lbl">{lbl}</div>'
                f'<div class="val">{val}</div></div>',
                unsafe_allow_html=True)

        if show_hist:
            fig, axes = plt.subplots(1, 2, figsize=(10, 2.5))
            fig.patch.set_facecolor("#111827")
            for ax, data, title, color in zip(
                axes, [arr, den], ["Original", "Denoised"], ["#00d4ff", "#0066ff"]
            ):
                ax.hist(data.ravel(), bins=64, color=color, alpha=0.85, edgecolor="none")
                ax.set_title(title, color="#94a3b8", fontsize=9)
                ax.set_facecolor("#1a2235")
                ax.tick_params(colors="#64748b", labelsize=7)
                for sp in ax.spines.values(): sp.set_edgecolor("#1e3a5f")
            plt.tight_layout(pad=1.2)
            st.pyplot(fig)
            plt.close(fig)

        buf = io.BytesIO()
        Image.fromarray(den).save(buf, format="PNG")
        buf.seek(0)
        st.download_button(
            f"⬇ Download denoised — {f.name}",
            data=buf, file_name=f"denoised_{f.name}",
            mime="image/png", key=f"dl_{i}"
        )
        outputs.append((f"denoised_{f.name}", den))

    if len(outputs) > 1:
        st.markdown("---")
        zb = io.BytesIO()
        with zipfile.ZipFile(zb, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, arr in outputs:
                ib = io.BytesIO()
                Image.fromarray(arr).save(ib, format="PNG")
                zf.writestr(fname, ib.getvalue())
        zb.seek(0)
        st.download_button(
            f"⬇ Download all {len(outputs)} images as ZIP",
            data=zb, file_name="ultraclear_denoised.zip",
            mime="application/zip"
        )
        st.markdown(
            f'<div class="ok">✓ {len(outputs)} images processed with {method}</div>',
            unsafe_allow_html=True)

else:
    st.info("👆 Upload one or more ultrasound images above to get started.")
