import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from src.predict import load_model, predict_image
from src.transforms import CLASSES

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLES_DIR = PROJECT_ROOT / "sample_images"

PRETRAINED_CKPT = MODELS_DIR / "pretrained_best.pth"
CUSTOM_CKPT = MODELS_DIR / "custom_cnn_best.pth"
CONFIDENCE_THRESHOLD = 0.60

FLOWER_INFO = {
    "daisy": {
        "ua": "Ромашка",
        "emoji": "🌼",
        "desc": "Класична польова квітка з білими пелюстками та яскраво-жовтою серединкою.",
    },
    "dandelion": {
        "ua": "Кульбаба",
        "emoji": "🌿",
        "desc": "Поширена лугова рослина з яскраво-жовтими суцвіттями або білою пухнастою кулькою насіння.",
    },
    "roses": {
        "ua": "Троянда",
        "emoji": "🌹",
        "desc": "Декоративна багатопелюсткова квітка насичених червоних, рожевих, білих або жовтих відтінків.",
    },
    "sunflowers": {
        "ua": "Соняшник",
        "emoji": "🌻",
        "desc": "Велика сонцеподібна квітка з яскравими жовтими пелюстками та великим темно-коричневим центром.",
    },
    "tulips": {
        "ua": "Тюльпан",
        "emoji": "🌷",
        "desc": "Елегантна весняна квітка чашоподібної форми з гладкими яскравими пелюстками.",
    },
}


st.set_page_config(
    page_title="Класифікатор квітів — Deep Learning",
    page_icon="🌸",
    layout="wide",
)


@st.cache_resource
def get_models():
    models = {}
    if PRETRAINED_CKPT.is_file():
        models["mobilenet_v2"] = load_model(
            PRETRAINED_CKPT, model_name="mobilenet_v2", device="cpu"
        )
    if CUSTOM_CKPT.is_file():
        models["custom_cnn"] = load_model(
            CUSTOM_CKPT, model_name="custom_cnn", device="cpu"
        )
    return models


@st.cache_data
def load_reports():
    reports = {}
    custom_path = REPORTS_DIR / "custom_cnn_metrics.json"
    pretrained_path = REPORTS_DIR / "pretrained_metrics.json"
    if custom_path.is_file():
        reports["custom_cnn"] = json.loads(custom_path.read_text(encoding="utf-8"))
    if pretrained_path.is_file():
        reports["mobilenet_v2"] = json.loads(pretrained_path.read_text(encoding="utf-8"))
    return reports


def plot_probabilities(probabilities: dict[str, float], accent_color: str = "#2f855a"):
    items = sorted(probabilities.items(), key=lambda kv: kv[1])
    labels = [f"{FLOWER_INFO[k]['ua']} ({k})" for k, _ in items]
    values = [v * 100.0 for _, v in items]

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    colors = [accent_color if i == len(values) - 1 else "#cbd5e0" for i in range(len(values))]
    bars = ax.barh(labels, values, color=colors, height=0.6)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Ймовірність (%)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
            fontweight="bold" if val == max(values) else "normal",
        )

    plt.tight_layout()
    return fig


def render_prediction_card(
    title: str,
    subtitle: str,
    result: dict,
    elapsed_ms: float,
    accent_color: str,
):
    pred_cls = result["predicted_class"]
    conf = result["confidence"]
    info = FLOWER_INFO[pred_cls]

    st.subheader(title)
    st.caption(subtitle)

    c1, c2 = st.columns([1.5, 1])
    c1.metric("Розпізнана квітка", f"{info['emoji']} {info['ua']}")
    c2.metric("Впевненість", f"{conf * 100:.1f}%", delta=f"{elapsed_ms:.0f} мс", delta_color="off")

    if conf < CONFIDENCE_THRESHOLD:
        st.warning(
            f"Низька впевненість моделі ({conf * 100:.1f}% < {int(CONFIDENCE_THRESHOLD * 100)}%). "
            "Можливо, на фото інший вид квітки, складний ракурс або не квітка."
        )

    fig = plot_probabilities(result["probabilities"], accent_color=accent_color)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def run_timed_prediction(image: Image.Image, model) -> tuple[dict, float]:
    t0 = time.perf_counter()
    result = predict_image(image, model, device="cpu")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


def main():
    st.title("🌸 Сервіс розпізнавання видів квітів")
    st.markdown(
        "Завантажте фото квітки або оберіть готовий приклад нижче — нейромережа визначить вид "
        "серед **5 категорій** (*ромашка, кульбаба, троянда, соняшник, тюльпан*) та покаже впевненість прогнозу."
    )

    models = get_models()
    reports = load_reports()

    if not models:
        st.error(
            "Не знайдено файлів ваг у папці `models/`. Переконайтеся, що файли "
            "`models/pretrained_best.pth` та `models/custom_cnn_best.pth` присутні."
        )
        return

    with st.sidebar:
        st.header("⚙️ Налаштування")
        mode_options = []
        if "mobilenet_v2" in models and "custom_cnn" in models:
            mode_options.append("Порівняти обидві моделі")
        if "mobilenet_v2" in models:
            mode_options.append("MobileNetV2 (Основна — 95.8%)")
        if "custom_cnn" in models:
            mode_options.append("CustomFlowerCNN (Власна — 72.4%)")

        mode = st.radio("Режим роботи:", mode_options, index=0)

        st.divider()
        st.markdown("**Підтримувані види квітів:**")
        for cls in CLASSES:
            info = FLOWER_INFO[cls]
            st.markdown(f"- {info['emoji']} **{info['ua']}** (`{cls}`)")

        st.divider()
        st.caption(
            "Проєкт із дисципліни «Глибинне навчання» (ІПЗ-43). "
            "Дані: Kaggle Flowers Dataset (3 666 унікальних фото після дедуплікації)."
        )

    tab_demo, tab_compare = st.tabs(
        ["🔍 Розпізнавання квітки", "📊 Порівняння моделей (Custom CNN vs MobileNetV2)"]
    )

    with tab_demo:
        if "selected_sample" not in st.session_state:
            st.session_state["selected_sample"] = None
        if "active_source" not in st.session_state:
            st.session_state["active_source"] = None
        if "last_upload_id" not in st.session_state:
            st.session_state["last_upload_id"] = None

        uploaded_file = st.file_uploader(
            "Завантажте зображення квітки (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_file is not None:
            upload_id = (uploaded_file.name, uploaded_file.size)
            if st.session_state["last_upload_id"] != upload_id:
                st.session_state["last_upload_id"] = upload_id
                st.session_state["active_source"] = "upload"
        elif st.session_state["active_source"] == "upload":
            st.session_state["last_upload_id"] = None
            st.session_state["active_source"] = "sample" if st.session_state["selected_sample"] else None

        st.markdown("**Або оберіть готовий приклад із тестової вибірки:**")
        sample_cols = st.columns(len(CLASSES))
        for col, cls in zip(sample_cols, CLASSES):
            sample_path = SAMPLES_DIR / f"{cls}.jpg"
            info = FLOWER_INFO[cls]
            if sample_path.is_file():
                if col.button(
                    f"{info['emoji']} {info['ua']}",
                    use_container_width=True,
                    key=f"sample_{cls}",
                ):
                    st.session_state["selected_sample"] = str(sample_path)
                    st.session_state["active_source"] = "sample"

        image = None
        image_caption = ""
        if st.session_state["active_source"] == "upload" and uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            image_caption = f"Завантажене фото: {uploaded_file.name} ({image.width}×{image.height} px)"
        elif st.session_state["active_source"] == "sample" and st.session_state["selected_sample"] is not None:
            sample_p = Path(st.session_state["selected_sample"])
            if sample_p.is_file():
                image = Image.open(sample_p).convert("RGB")
                cls_key = sample_p.stem
                ua_name = FLOWER_INFO.get(cls_key, {}).get("ua", cls_key)
                image_caption = f"Тестовий приклад: {ua_name} ({image.width}×{image.height} px)"

        if image is None:
            st.info("👆 Завантажте власне фото або натисніть будь-яку кнопку прикладу вище, щоб почати.")
        else:
            st.divider()
            img_col, info_col = st.columns([1, 2])
            with img_col:
                st.image(image, caption=image_caption, use_container_width=True)

            with info_col:
                if mode == "Порівняти обидві моделі":
                    res_pre, ms_pre = run_timed_prediction(image, models["mobilenet_v2"])
                    res_cus, ms_cus = run_timed_prediction(image, models["custom_cnn"])

                    if res_pre["predicted_class"] == res_cus["predicted_class"]:
                        cls_ua = FLOWER_INFO[res_pre["predicted_class"]]["ua"]
                        st.success(
                            f"Обидві моделі погодилися: **{cls_ua}** "
                            f"(MobileNetV2: {res_pre['confidence']*100:.1f}% vs CustomFlowerCNN: {res_cus['confidence']*100:.1f}%)."
                        )
                    else:
                        pre_ua = FLOWER_INFO[res_pre["predicted_class"]]["ua"]
                        cus_ua = FLOWER_INFO[res_cus["predicted_class"]]["ua"]
                        st.warning(
                            f"Моделі розійшлися в прогнозі: **MobileNetV2** обрала **{pre_ua}** "
                            f"({res_pre['confidence']*100:.1f}%), тоді як **CustomFlowerCNN** — **{cus_ua}** "
                            f"({res_cus['confidence']*100:.1f}%)."
                        )

                    main_info = FLOWER_INFO[res_pre["predicted_class"]]
                    st.markdown(
                        f"**Коротко про квітку ({main_info['emoji']} {main_info['ua']}):** {main_info['desc']}"
                    )

                    col_a, col_b = st.columns(2)
                    with col_a:
                        render_prediction_card(
                            "MobileNetV2 (Transfer Learning)",
                            "Готова предобучена модель (точність на тесті 95.8%)",
                            res_pre,
                            ms_pre,
                            accent_color="#2f855a",
                        )
                    with col_b:
                        render_prediction_card(
                            "CustomFlowerCNN (Власна модель)",
                            "Згорткова мережа, навчена з нуля (точність на тесті 72.4%)",
                            res_cus,
                            ms_cus,
                            accent_color="#3182ce",
                        )

                elif mode.startswith("MobileNetV2"):
                    res_pre, ms_pre = run_timed_prediction(image, models["mobilenet_v2"])
                    main_info = FLOWER_INFO[res_pre["predicted_class"]]
                    st.markdown(
                        f"**Коротко про квітку ({main_info['emoji']} {main_info['ua']}):** {main_info['desc']}"
                    )
                    render_prediction_card(
                        "MobileNetV2 (Transfer Learning)",
                        "Основна модель сервісу — предобучена на ImageNet та донавчена на квітах",
                        res_pre,
                        ms_pre,
                        accent_color="#2f855a",
                    )

                else:
                    res_cus, ms_cus = run_timed_prediction(image, models["custom_cnn"])
                    main_info = FLOWER_INFO[res_cus["predicted_class"]]
                    st.markdown(
                        f"**Коротко про квітку ({main_info['emoji']} {main_info['ua']}):** {main_info['desc']}"
                    )
                    render_prediction_card(
                        "CustomFlowerCNN (Власна модель)",
                        "Базова 4-блокова CNN, навчена з нуля на 2 566 фото",
                        res_cus,
                        ms_cus,
                        accent_color="#3182ce",
                    )

    with tab_compare:
        st.subheader("Порівняння власної моделі та предобученої моделі")
        st.markdown(
            "Обидві моделі навчалися та тестувалися на **абсолютно однакових даних** "
            "(2 566 фото для навчання, 550 для валідації, 550 для незалежного тестування після видалення дублікатів)."
        )

        if "custom_cnn" in reports and "mobilenet_v2" in reports:
            c_rep = reports["custom_cnn"]
            p_rep = reports["mobilenet_v2"]

            acc_diff = (p_rep["test_accuracy"] - c_rep["test_accuracy"]) * 100
            f1_diff = (p_rep["test_macro_f1"] - c_rep["test_macro_f1"]) * 100
            c_err = round((1.0 - c_rep["test_accuracy"]) * c_rep["num_test_samples"])
            p_err = round((1.0 - p_rep["test_accuracy"]) * p_rep["num_test_samples"])

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Точність MobileNetV2",
                f"{p_rep['test_accuracy']*100:.2f}%",
                delta=f"+{acc_diff:.2f}% vs Custom CNN",
            )
            k2.metric(
                "Macro F1 (MobileNetV2)",
                f"{p_rep['test_macro_f1']*100:.2f}%",
                delta=f"+{f1_diff:.2f}% vs Custom CNN",
            )
            k3.metric(
                "Помилок на 550 фото",
                f"{p_err}",
                delta=f"-{c_err - p_err} помилок (було {c_err})",
                delta_color="inverse",
            )
            k4.metric(
                "Розмір ваг MobileNetV2",
                f"{p_rep['checkpoint_size_mb']} МБ",
                delta=f"Custom CNN: {c_rep['checkpoint_size_mb']} МБ",
                delta_color="off",
            )

            summary_df = pd.DataFrame(
                [
                    {
                        "Модель": "CustomFlowerCNN (з нуля)",
                        "Test Accuracy": f"{c_rep['test_accuracy']*100:.2f}%",
                        "Macro F1": f"{c_rep['test_macro_f1']*100:.2f}%",
                        "Test Loss": f"{c_rep['test_loss']:.4f}",
                        "Параметри": f"{c_rep['num_parameters']:,}",
                        "Розмір (МБ)": c_rep["checkpoint_size_mb"],
                    },
                    {
                        "Модель": "MobileNetV2 (Transfer Learning)",
                        "Test Accuracy": f"{p_rep['test_accuracy']*100:.2f}%",
                        "Macro F1": f"{p_rep['test_macro_f1']*100:.2f}%",
                        "Test Loss": f"{p_rep['test_loss']:.4f}",
                        "Параметри": f"{p_rep['num_parameters']:,}",
                        "Розмір (МБ)": p_rep["checkpoint_size_mb"],
                    },
                ]
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # Графік F1 по класах
            f1_fig, ax = plt.subplots(figsize=(8.8, 4.0))
            x = range(len(CLASSES))
            width = 0.36
            c_f1s = [c_rep["per_class"][cls]["f1"] * 100 for cls in CLASSES]
            p_f1s = [p_rep["per_class"][cls]["f1"] * 100 for cls in CLASSES]
            x_labels = [f"{FLOWER_INFO[cls]['ua']}\n({cls})" for cls in CLASSES]

            b1 = ax.bar([i - width / 2 for i in x], c_f1s, width, label="CustomFlowerCNN (з нуля)", color="#4299e1")
            b2 = ax.bar([i + width / 2 for i in x], p_f1s, width, label="MobileNetV2 (Transfer Learning)", color="#38a169")

            ax.set_xticks(list(x))
            ax.set_xticklabels(x_labels)
            ax.set_ylim(0, 114)
            ax.set_ylabel("F1-score (%)")
            ax.set_title("Якість розпізнавання кожного виду квітів на тестовій вибірці", pad=28)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
            ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=8.5)
            ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=8.5)
            plt.tight_layout()
            st.pyplot(f1_fig, use_container_width=True)
            plt.close(f1_fig)

            st.info(
                "**Чому різниця настільки помітна?** Власна модель навчалася розпізнавати форми й кольори з нуля "
                "лише на 2 566 фото, тому часто плутала схожі троянди та тюльпани. Предобучена модель `MobileNetV2` "
                "уже мала візуальний «досвід» після мільйонів зображень, тому після швидкого донавчання зменшила "
                "кількість помилок майже в **7 разів** (зі 152 до 23 на 550 фото)."
            )
        else:
            st.warning("Звіти з метриками у папці `reports/` не знайдені.")


if __name__ == "__main__":
    main()
