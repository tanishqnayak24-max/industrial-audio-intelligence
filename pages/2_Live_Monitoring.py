"""Page 2 — Live Audio Monitoring (file upload + live microphone)."""
from __future__ import annotations

import numpy as np
import streamlit as st

import config
from utils import app_state, theme, plots

st.set_page_config(page_title="Live Monitoring", page_icon="🎙️", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Live Audio Monitoring")

if not app_state.models_trained():
    st.warning("No trained models yet. Go to **Home** and run the demo pipeline.")
    st.stop()

ss = st.session_state
engine = app_state.get_engine(st, ss.selected_classifier, ss.selected_anomaly)


def show_result(seg: np.ndarray, result: dict):
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plots.waveform_fig(seg, config.SAMPLE_RATE),
                        use_container_width=True)
    with c2:
        from audio.feature_extraction import mel_spectrogram_db
        from audio.preprocessing import preprocess_segment
        st.plotly_chart(plots.mel_fig(mel_spectrogram_db(preprocess_segment(seg))),
                        use_container_width=True)
    cls = result["classification"]
    an = result["anomaly"]
    cmb = result["combined"]
    m = st.columns(4)
    with m[0]:
        theme.metric_card(st, "Prediction", cls["predicted"])
    with m[1]:
        theme.metric_card(st, "Confidence", f'{cls["confidence"]:.0%}')
    with m[2]:
        theme.metric_card(st, "Anomaly score",
                          f'{an["anomaly_score"]:.3f}', f'thr {an["threshold"]:.3f}')
    with m[3]:
        theme.metric_card(st, "Latency", f'{result["latency_ms"]:.0f} ms')
    kind = "bad" if cmb["alert"] else ("warn" if "noise" in cmb["status"].lower()
                                       else "good")
    st.markdown(theme.pill(cmb["status"], kind), unsafe_allow_html=True)
    st.caption(cmb["explanation"])


tab_upload, tab_live = st.tabs(["📁 Upload WAV", "🎙️ Live microphone"])

# ------------------------------------------------------------------ Upload
with tab_upload:
    st.caption("The always-available path — works with zero extra setup.")
    up = st.file_uploader("Upload a WAV recording", type=["wav"])
    if up is not None:
        import librosa
        y, _ = librosa.load(up, sr=config.SAMPLE_RATE, mono=True)
        st.audio(up)
        results = engine.predict_audio(y.astype(np.float32))
        st.success(f"Analysed {len(results)} segment(s).")
        for i, r in enumerate(results):
            app_state.record_prediction(st, r, source="upload")
        st.markdown(f"#### Segment 1 of {len(results)}")
        seg = y[:config.SEGMENT_SAMPLES]
        show_result(seg.astype(np.float32), results[0])

# ------------------------------------------------------------------ Live
with tab_live:
    st.markdown("**Browser microphone (recommended — works when deployed):**")
    try:
        from streamlit_webrtc import webrtc_streamer, WebRtcMode
        from audio.live_audio import browser_audio_processor_factory

        q = ss.live_queue
        Processor = browser_audio_processor_factory(q)
        ctx = webrtc_streamer(
            key="iais-live",
            mode=WebRtcMode.SENDONLY,
            audio_processor_factory=lambda: Processor(),
            media_stream_constraints={"audio": True, "video": False},
            async_processing=True,
        )
        ss.monitoring = bool(getattr(ctx, "state", None) and ctx.state.playing)

        if st.button("Process buffered audio"):
            processed = 0
            while not q.empty():
                _, seg = q.get()
                r = engine.predict_segment(seg)
                app_state.record_prediction(st, r, source="live")
                processed += 1
                last = (seg, r)
            if processed:
                st.success(f"Processed {processed} live segment(s).")
                show_result(last[0], last[1])
            else:
                st.info("No buffered audio yet — start the stream and speak/play sound.")
    except Exception as e:
        st.info("`streamlit-webrtc` is not installed, so browser capture is "
                "unavailable. Install it with `pip install streamlit-webrtc` "
                f"to enable live browser monitoring. ({e})")

    st.markdown("---")
    with st.expander("🖥️ Local server microphone (sounddevice) — local runs only"):
        st.markdown(theme.pill("LOCAL ONLY", "warn"), unsafe_allow_html=True)
        st.caption("Reads the microphone of the machine **running** Streamlit. This "
                   "will not work on a remote deployment — use the browser mic above "
                   "for that.")
        c1, c2 = st.columns(2)
        if c1.button("▶ Start local mic"):
            from audio.live_audio import ServerMic
            mic = ServerMic(ss.live_queue)
            mic.start()
            ss.server_mic = mic
            ss.monitoring = True
            st.success("Local capture started.")
        if c2.button("⏹ Stop local mic"):
            if ss.server_mic:
                ss.server_mic.stop()
                ss.server_mic = None
            ss.monitoring = False
            st.info("Local capture stopped.")
