import streamlit as st
import numpy as np
from PIL import Image
import cv2
import io
import zipfile
from skimage.restoration import denoise_nl_means, estimate_sigma, denoise_wavelet, denoise_tv_chambolle
from skimage import img_as_float, img_as_ubyte
import matplotlib.pyplot as plt

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UltraClear — Ultrasound Denoising",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg: #0a0e17;
    --surface: #111827;
    --surface2: #1a2235;
    --accent: #00d4ff;
    --accent2: #0066ff;
    --text: #e2e8f0;
    --muted: #64748b;
    --success: #10b981;
    --border: rgba(0, 212, 255, 0.15);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp { background-color: var(--bg); }

/* Header */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, #0a0e17 0%, #0d1b2e 50%, #0a0e17 100%);
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00d4ff, #0066ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    margin-bottom: 0.3rem;
}
.hero p {
    color: var(--muted);
    font-size: 1rem;
    font-weight: 300;
    letter-spacing: 0.5px;
}

/* Cards */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    margin-bottom: 1rem;
}
.metric-card .label {
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-family: 'Space Mono', monospace;
    margin-bottom: 0.3rem;
}
.metric-card .value {
    font-size: 1.6rem;
    font-weight: 600;
    color: var(--accent);
    font-family: 'Space Mono', monospace;
}

/* Section headers */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--accent);
    margin-bottom: 0.6rem;
    padding-left: 0.2rem;
}

/* Badges */
.badge {
    display: inline-block;
    background: rgba(0,212,255,0.1);
    border: 1px solid rgba(0,212,255,0.3);
    color: var(--accent);
    font-size: 0.7rem;
    font-family: 'Space Mono', monospace;
    padding: 0.15rem 0.55rem;
    border-radius: 4px;
    margin-right: 0.4rem;
    margin-bottom: 0.4rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00d4ff, #0066ff) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    padding: 0.6rem 1.5rem !important;
    width: 100% !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}

/* Download button */
.stDownloadButton > button {
    background: var(--surface2) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    width: 100% !important;
}

/* Divider */
hr { border-color: var(--border) !important; opacity: 0.5; }

/* Sliders, selectbox */
.stSlider > div > div > div > div { background: var(--accent) !important; }
.stSelectbox > div > div { background: var(--surface2) !important; border-color: var(--border) !important; }

/* Image captions */
.img-caption {
    text-align: center;
    font-size: 0.72rem;
    font-family: 'Space Mono', monospace;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.4rem;
}

/* Status box */
.status-box {
    background: rgba(16,185,129,0.08);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    color: #10b981;
    font-size: 0.85rem;
    font-family: 'Space Mono', monospace;
    margin: 0.8rem 0;
}

/* Noise/quality info */
.info-row {
    display: flex;
    justify-content: space-between;
    padding: 0.4rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.82rem;
}
.info-row:last-child { border-bottom: none; }
.info-key { color: var(--muted); }
.info-val { color: var(--text); font-family: 'Space Mono', monospace; }
</style>
""", unsafe_allow_html=True)

# ─── Hero Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🔬 UltraClear</h1>
    <p>Advanced Speckle Noise Reduction for Ultrasound Imaging</p>
</div>
""", unsafe_allow_html=True)

# ─── Denoising Functions ─────────────────────────────────────────────────────────

def apply_gaussian_blur(image_array, kernel_size=5, sigma=1.0):
    ksize = int(kernel_size) | 1  # ensure odd
    return cv2.GaussianBlur(image_array, (ksize, ksize), sigma)

def apply_median_filter(image_array, kernel_size=5):
    ksize = int(kernel_size) | 1
    return cv2.medianBlur(image_array, ksize)

def apply_bilateral_filter(image_array, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(image_array, d, sigma_color, sigma_space)

def apply_nlm_denoising(image_array, h=10, template_window=7, search_window=21):
    return cv2.fastNlMeansDenoising(image_array, None, h=h,
                                    templateWindowSize=template_window,
                                    searchWindowSize=search_window)

def apply_wavelet_denoising(image_array, sigma=None, wavelet='db1', mode='soft'):
    img_f = img_as_float(image_array)
    if sigma is None:
        sigma = estimate_sigma(img_f)
    denoised = denoise_wavelet(img_f, sigma=sigma, wavelet=wavelet,
                               mode=mode, rescale_sigma=True)
    return img_as_ubyte(np.clip(denoised, 0, 1))

def apply_tv_denoising(image_array, weight=0.1):
    img_f = img_as_float(image_array)
    denoised = denoise_tv_chambolle(img_f, weight=weight)
    return img_as_ubyte(np.clip(denoised, 0, 1))

def apply_anisotropic_diffusion(image_array, iterations=10, kappa=50, gamma=0.1):
    """Perona-Malik anisotropic diffusion for speckle reduction."""
    img = image_array.astype(np.float64)
    for _ in range(iterations):
        # Compute gradients
        north = np.roll(img, -1, axis=0) - img
        south = np.roll(img,  1, axis=0) - img
        east  = np.roll(img, -1, axis=1) - img
        west  = np.roll(img,  1, axis=1) - img
        # Conduction coefficients
        cN = np.exp(-(north/kappa)**2)
        cS = np.exp(-(south/kappa)**2)
        cE = np.exp(-(east/kappa)**2)
        cW = np.exp(-(west/kappa)**2)
        img = img + gamma * (cN*north + cS*south + cE*east + cW*west)
    return np.clip(img, 0, 255).astype(np.uint8)

def compute_snr(original, denoised):
    """Estimate SNR improvement."""
    signal = np.mean(denoised.astype(float))
    noise  = np.std((original.astype(float) - denoised.astype(float)))
    if noise < 1e-6:
        return 99.9
    return round(20 * np.log10(signal / (noise + 1e-6)), 2)

def estimate_noise_level(image_array):
    """Estimate speckle noise level."""
    img_f = img_as_float(image_array)
    sigma = estimate_sigma(img_f)
    return round(float(sigma) * 100, 2)

# ─── Sidebar Controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-label">⚙ Configuration</div>', unsafe_allow_html=True)

    method = st.selectbox("Denoising Method", [
        "Non-Local Means (NLM)",
        "Anisotropic Diffusion",
        "Bilateral Filter",
        "Wavelet Denoising",
        "TV Chambolle",
        "Gaussian Blur",
        "Median Filter",
    ])

    st.markdown("---")
    st.markdown('<div class="section-label">🎛 Parameters</div>', unsafe_allow_html=True)

    if method == "Non-Local Means (NLM)":
        h = st.slider("Filter Strength (h)", 3, 30, 10)
        template_win = st.slider("Template Window", 5, 15, 7, step=2)
        search_win   = st.slider("Search Window",   15, 35, 21, step=2)
    elif method == "Anisotropic Diffusion":
        iterations = st.slider("Iterations",  5, 50, 15)
        kappa      = st.slider("Kappa (edge sensitivity)", 10, 100, 50)
        gamma      = st.slider("Gamma (step size)", 0.05, 0.25, 0.10, step=0.01)
    elif method == "Bilateral Filter":
        d           = st.slider("Diameter", 5, 20, 9)
        sigma_color = st.slider("Sigma Color", 10, 150, 75)
        sigma_space = st.slider("Sigma Space", 10, 150, 75)
    elif method == "Wavelet Denoising":
        wavelet = st.selectbox("Wavelet", ["db1", "db2", "haar", "sym2", "coif1"])
        w_mode  = st.selectbox("Thresholding", ["soft", "hard"])
        w_sigma = st.slider("Sigma (0=auto)", 0.0, 0.5, 0.0, step=0.01)
    elif method == "TV Chambolle":
        tv_weight = st.slider("Regularization Weight", 0.01, 0.5, 0.1, step=0.01)
    elif method == "Gaussian Blur":
        kernel_size = st.slider("Kernel Size", 3, 15, 5, step=2)
        sigma_g     = st.slider("Sigma", 0.5, 5.0, 1.5, step=0.1)
    elif method == "Median Filter":
        med_kernel = st.slider("Kernel Size", 3, 11, 5, step=2)

    st.markdown("---")
    st.markdown('<div class="section-label">🖼 Display</div>', unsafe_allow_html=True)
    show_diff     = st.checkbox("Show Difference Map", value=True)
    show_histogram = st.checkbox("Show Histogram", value=False)

# ─── Main Upload Area ────────────────────────────────────────────────────────────
col_upload, col_info = st.columns([2, 1])

with col_upload:
    st.markdown('<div class="section-label">📤 Upload Images</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop ultrasound images here",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

with col_info:
    st.markdown("""
    <div class="metric-card">
        <div class="label">Supported Methods</div>
        <div style="margin-top:0.5rem">
            <span class="badge">NLM</span>
            <span class="badge">Anisotropic</span>
            <span class="badge">Bilateral</span>
            <span class="badge">Wavelet</span>
            <span class="badge">TV</span>
            <span class="badge">Gaussian</span>
            <span class="badge">Median</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Process & Display ───────────────────────────────────────────────────────────
if uploaded_files:
    denoised_images = []

    for i, file in enumerate(uploaded_files):
        st.markdown(f"---")
        st.markdown(f'<div class="section-label">📷 Image {i+1} — {file.name}</div>', unsafe_allow_html=True)

        # Load image
        pil_img = Image.open(file).convert("L")
        img_array = np.array(pil_img, dtype=np.uint8)

        # Apply denoising
        with st.spinner(f"Denoising with {method}..."):
            if method == "Non-Local Means (NLM)":
                denoised = apply_nlm_denoising(img_array, h, template_win, search_win)
            elif method == "Anisotropic Diffusion":
                denoised = apply_anisotropic_diffusion(img_array, iterations, kappa, gamma)
            elif method == "Bilateral Filter":
                denoised = apply_bilateral_filter(img_array, d, sigma_color, sigma_space)
            elif method == "Wavelet Denoising":
                s = None if w_sigma == 0.0 else w_sigma
                denoised = apply_wavelet_denoising(img_array, sigma=s, wavelet=wavelet, mode=w_mode)
            elif method == "TV Chambolle":
                denoised = apply_tv_denoising(img_array, tv_weight)
            elif method == "Gaussian Blur":
                denoised = apply_gaussian_blur(img_array, kernel_size, sigma_g)
            elif method == "Median Filter":
                denoised = apply_median_filter(img_array, med_kernel)

        # Metrics
        noise_before = estimate_noise_level(img_array)
        noise_after  = estimate_noise_level(denoised)
        snr          = compute_snr(img_array, denoised)
        reduction    = round(((noise_before - noise_after) / (noise_before + 1e-6)) * 100, 1)

        # Layout: Original | Denoised | [Diff]
        cols = st.columns(3 if show_diff else 2)

        with cols[0]:
            st.image(img_array, use_container_width=True, clamp=True)
            st.markdown('<div class="img-caption">Original</div>', unsafe_allow_html=True)

        with cols[1]:
            st.image(denoised, use_container_width=True, clamp=True)
            st.markdown('<div class="img-caption">Denoised</div>', unsafe_allow_html=True)

        if show_diff and len(cols) > 2:
            diff = cv2.absdiff(img_array, denoised)
            diff_enhanced = cv2.convertScaleAbs(diff, alpha=4.0)
            with cols[2]:
                st.image(diff_enhanced, use_container_width=True, clamp=True)
                st.markdown('<div class="img-caption">Noise Map (4×)</div>', unsafe_allow_html=True)

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="label">Noise Before</div><div class="value">{noise_before}%</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="label">Noise After</div><div class="value">{noise_after}%</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="label">SNR (dB)</div><div class="value">{snr}</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="label">Reduction</div><div class="value">{reduction}%</div></div>', unsafe_allow_html=True)

        # Histogram
        if show_histogram:
            fig, axes = plt.subplots(1, 2, figsize=(10, 2.5), facecolor='#111827')
            for ax, data, title, color in zip(
                axes,
                [img_array, denoised],
                ["Original Histogram", "Denoised Histogram"],
                ["#00d4ff", "#0066ff"]
            ):
                ax.hist(data.ravel(), bins=64, color=color, alpha=0.85, edgecolor='none')
                ax.set_title(title, color='#94a3b8', fontsize=9)
                ax.set_facecolor('#1a2235')
                ax.tick_params(colors='#64748b', labelsize=7)
                for spine in ax.spines.values():
                    spine.set_edgecolor('#1e3a5f')
            plt.tight_layout(pad=1.2)
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Download single image
        denoised_pil = Image.fromarray(denoised)
        buf = io.BytesIO()
        denoised_pil.save(buf, format="PNG")
        st.download_button(
            label=f"⬇ Download Denoised — {file.name}",
            data=buf.getvalue(),
            file_name=f"denoised_{file.name}",
            mime="image/png",
            key=f"dl_{i}"
        )

        denoised_images.append((f"denoised_{file.name}", denoised))

    # ── Batch Download ───────────────────────────────────────────────────────────
    if len(denoised_images) > 1:
        st.markdown("---")
        st.markdown('<div class="section-label">📦 Batch Export</div>', unsafe_allow_html=True)
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, arr in denoised_images:
                img_buf = io.BytesIO()
                Image.fromarray(arr).save(img_buf, format="PNG")
                zf.writestr(fname, img_buf.getvalue())
        st.download_button(
            label=f"⬇ Download All {len(denoised_images)} Denoised Images (.zip)",
            data=zip_buf.getvalue(),
            file_name="ultraclear_denoised.zip",
            mime="application/zip",
        )
        st.markdown(f'<div class="status-box">✓ {len(denoised_images)} images processed successfully using {method}</div>', unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding:3rem 1rem; color:#475569;">
        <div style="font-size:3rem; margin-bottom:1rem;">🩻</div>
        <div style="font-family:'Space Mono',monospace; font-size:0.85rem; letter-spacing:1px; text-transform:uppercase;">
            Upload ultrasound images to begin denoising
        </div>
        <div style="font-size:0.78rem; margin-top:0.5rem; color:#334155;">
            Supports PNG, JPG, BMP, TIFF — single or batch processing
        </div>
    </div>
    """, unsafe_allow_html=True)
