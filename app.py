"""Run with python -m streamlit run app.py."""
import json

import streamlit as st

from lab.images import decode, sample, variants
from lab.model import SHA256, analyze, decision, load, overlay

st.set_page_config(page_title="Görüntü Laboratuvarı", page_icon="🔬", layout="wide")
st.markdown(":green[**GÖRÜNTÜ LABORATUVARI**]　 /　 CNN · 01")
st.title("Bir görüntü, dört deney")
st.write("Görüntüyü değiştirin, skoru karşılaştırın ve karar eşiğinin etkisini inceleyin.")
st.info("Bu model bir kişinin cinsiyet kimliğini belirleyemez. Etiketler eski uygulamadan "
        "gelir. Yalnızca kullanım izniniz olan görselleri yükleyin.")

with st.sidebar:
    st.header("Deney ayarları")
    file = st.file_uploader("PNG veya JPEG · 12 MP sınırı", type=["png", "jpg", "jpeg"])
    st.caption("Dosya seçmezseniz geometrik örnek kullanılır. Yüklenen görsel Streamlit "
               "sunucusunda işlenir. Uygulama görseli diske kaydetmez.")
    threshold = st.slider("Karar eşiği", 0.0, 1.0, 0.5, 0.01)
    st.caption("Skor eşiği aşarsa Erkek, diğer durumlarda Kadın etiketi seçilir. "
               "Eşik skoru değiştirmez.")


@st.cache_resource
def get_probe():
    return load()


try:
    img = decode(file.getvalue()) if file is not None else sample()
    images = variants(img)
    with st.spinner("Model çalışıyor…"):
        scores, cam = analyze(get_probe(), images)
except (ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

score = scores["original"]
label = decision(score, threshold)
if file is None:
    st.warning("Kontrol deneyi · Bu manzarada insan yok. Ağ yine de bir etiket seçiyor. "
               "Modelin yüz algılama veya “bilmiyorum” seçeneği bulunmuyor.")

left, center, right = st.columns([1, 1, 1.25], gap="large")
with left:
    st.subheader("Model girdisi")
    st.image(img, width="stretch", caption="250 × 250 · RGB")
with center:
    st.subheader("İşaretli Grad-CAM")
    st.image(overlay(img, cam), width="stretch", caption=f"Hedef · {decision(score, 0.5)} (sabit eşik)")
    if not cam.any():
        st.caption("Bu hedef için aktivasyon bulunamadı.")
with right:
    st.subheader("Karar")
    st.metric("Seçilen model etiketi", label)
    st.progress(score, text=f"Sigmoid skoru  {score:.5f}")
    st.caption(f"Eşik {threshold:.2f}　·　Skor − eşik {score - threshold:+.5f}")
    st.write("Skor, tahminin doğru olma olasılığını göstermez.")

with st.expander("Renkli bölgeler nasıl okunur?"):
    st.write("İşaretli Grad-CAM, son evrişim katmanındaki özellikleri hedefe ait gradyanlarla "
             "ağırlıklandırır. Turuncu hedefi destekleyen, mor ise ters yönde katkı veren bölgeleri "
             "vurgular. Harita kaba bir yaklaşımdır ve nedensellik göstermez. Eşiği "
             "değiştirdiğinizde karşılaştırma için hedef sabit kalır.")

st.divider()
st.subheader("Hangi değişiklik kararı etkiledi?")
names = ["Özgün", "Yatay yansıma", "Gri tonlar", "Bulanıklık · 3 px"]
for col, name, (key, value) in zip(st.columns(4), names, scores.items(), strict=True):
    with col:
        st.image(images[key], width="stretch")
        st.metric(name, f"{value:.5f}", f"{value - score:+.5f}", delta_color="off")
        current = decision(value, threshold)
        st.caption(current if current == label else f"{current} · Etiket değişti")
st.caption("Farklar özgün skora göredir. Tek görüntüdeki sonuçlar modelin genel başarısını ölçmez.")
report = {"model_sha256": SHA256, "source": "upload" if file else "synthetic",
          "threshold": threshold, "scores": scores,
          "labels": {k: decision(v, threshold) for k, v in scores.items()},
          "gradcam_target": decision(score, 0.5)}
st.download_button("Deney raporunu indir · JSON", json.dumps(report, indent=2, ensure_ascii=False),
                   "experiment.json", "application/json", type="primary")
