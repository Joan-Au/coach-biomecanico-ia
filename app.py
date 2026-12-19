import base64
import io
import os
import tempfile
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import streamlit as st

st.set_page_config(page_title="Coach Biomecánico con IA", layout="centered")
st.title("Coach Biomecánico con IA")
st.write(
    "Análisis de técnica deportiva y detección de degradación postural por fatiga "
    "mediante visión por computadora (MediaPipe Pose)."
)
st.info(
    "Privacidad y alcance: el video se procesa de forma temporal y se elimina "
    "automáticamente al terminar el análisis. Esta herramienta es de apoyo preventivo "
    "y no reemplaza una evaluación médica o fisioterapéutica."
)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def calcular_angulo(a, b, c):
    """Calcula el ángulo en grados con vértice en b (rodilla)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    coseno = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(coseno, -1.0, 1.0))))


def mostrar_imagen_base64(datos_bytes, mime_type, pie_de_foto=""):
    """Muestra una imagen incrustada en Base64 para evitar bloqueos en modo incógnito."""
    b64 = base64.b64encode(datos_bytes).decode("utf-8")
    caption_html = (
        f'<p style="text-align:center; color:#6c757d; font-size:0.85rem; margin-top:6px;">{pie_de_foto}</p>'
        if pie_de_foto
        else ""
    )
    st.markdown(
        f'<div style="text-align:center; margin:12px 0;">'
        f'<img src="data:{mime_type};base64,{b64}" style="max-width:100%; height:auto; border-radius:8px;" />'
        f"{caption_html}</div>",
        unsafe_allow_html=True,
    )


def analizar_video(ruta_video):
    cap = cv2.VideoCapture(ruta_video)
    angulos_rodilla = []
    frame_muestra = None

    with mp_pose.Pose(
        min_detection_confidence=0.6, min_tracking_confidence=0.6
    ) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            alto, ancho = frame.shape[:2]
            if ancho > 640:
                escala = 640.0 / ancho
                frame = cv2.resize(frame, (640, int(alto * escala)))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)

            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                cadera = [lm[24].x, lm[24].y]
                rodilla = [lm[26].x, lm[26].y]
                tobillo = [lm[28].x, lm[28].y]
                angulo = calcular_angulo(cadera, rodilla, tobillo)
                angulos_rodilla.append(angulo)

                if frame_muestra is None and len(angulos_rodilla) == 15:
                    anotado = rgb.copy()
                    mp_drawing.draw_landmarks(
                        anotado, res.pose_landmarks, mp_pose.POSE_CONNECTIONS
                    )
                    frame_muestra = anotado

    cap.release()
    return angulos_rodilla, frame_muestra


with st.expander("Guía rápida para grabar tu video de prueba"):
    st.markdown(
        "- Graba entre **15 y 60 segundos** en formato `.mp4`.\n"
        "- Ubica la cámara en **plano lateral** con buena iluminación y cuerpo completo visible.\n"
        "- Evita ropa demasiado holgada o personas cruzando frente a la cámara."
    )

archivo = st.file_uploader("Sube tu video de entrenamiento (.mp4)", type=["mp4", "mov", "avi"])

if archivo is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(archivo.getvalue())
        ruta_temporal = tmp.name

    try:
        with st.spinner("Analizando 33 puntos clave anatómicos cuadro por cuadro..."):
            angulos, muestra = analizar_video(ruta_temporal)
    finally:
        if os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)

    if len(angulos) < 20:
        st.error(
            "Video demasiado corto o pose no detectada con claridad (se requieren al menos "
            "20 fotogramas válidos con el cuerpo visible)."
        )
    else:
        mitad = len(angulos) // 2
        inicio_std = float(np.std(angulos[:mitad]))
        final_std = float(np.std(angulos[mitad:]))
        variacion_pct = ((final_std - inicio_std) / (inicio_std + 1e-8)) * 100.0

        col1, col2, col3 = st.columns(3)
        col1.metric("Estabilidad inicial (DE)", f"{inicio_std:.2f}°")
        col2.metric("Estabilidad final (DE)", f"{final_std:.2f}°")
        col3.metric("Variación de dispersión", f"{variacion_pct:+.1f}%")

        if final_std > inicio_std * 1.25:
            st.warning(
                "Alerta: degradación técnica por fatiga detectada en la segunda mitad de la sesión."
            )
        else:
            st.success("Técnica estable durante toda la sesión analizada.")

        if muestra is not None:
            exito, buffer_img = cv2.imencode(
                ".jpg",
                cv2.cvtColor(muestra, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 85],
            )
            if exito:
                mostrar_imagen_base64(
                    buffer_img.tobytes(),
                    "image/jpeg",
                    "Detección de esqueleto (33 puntos clave - MediaPipe Pose)",
                )

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(angulos, color="#1f77b4", linewidth=1.5, label="Ángulo rodilla derecha (°)")
        ax.axvline(mitad, color="#d62728", linestyle="--", label="Mitad de sesión (línea base vs. fatiga)")
        ax.set_xlabel("Fotograma válido")
        ax.set_ylabel("Ángulo (grados)")
        ax.set_title("Evolución del ángulo de rodilla durante el entrenamiento")
        ax.legend()
        ax.grid(alpha=0.3)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        mostrar_imagen_base64(buf.getvalue(), "image/png")
