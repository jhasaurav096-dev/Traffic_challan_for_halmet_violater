import os
import io
import glob
import uuid
import tempfile
from datetime import datetime, timedelta
import cv2
import torch
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO
import gc

st.set_page_config(page_title="AI Traffic Enforcement & E-Challan Portal", layout="wide")
st.title("Smart Traffic Enforcement & Automated E-Challan System")
st.caption("Real-Time Helmet Compliance Monitoring under Motor Vehicles Act, 1988 (Section 129 / 194D)")

if "challan_records" not in st.session_state:
    st.session_state.challan_records = []


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

def find_model_path() -> str:
    onnx_models = glob.glob("**/best.onnx", recursive=True)
    if onnx_models:
        return onnx_models[0]
    best_models = glob.glob("**/best.pt", recursive=True)
    if best_models:
        return best_models[0]
    return "yolov8n.pt"

@st.cache_resource



def predict_fixed(model, img, **kwargs):
    res = model.predict(img, **kwargs)
    names = dict(res[0].names)
    if len(names) == 2:
        names[0], names[1] = names[1], names[0]
    res[0].names = names
    return res
def predict_fixed(model, img, conf, imgsz, device):
    res = predict_fixed(model, img, conf=conf, imgsz=imgsz, device=device, verbose=False)
    names = dict(res[0].names)
    if len(names) == 2:
        names[0], names[1] = names[1], names[0]
    res[0].names = names
    return res
def generate_evidence_card(
    crop_img: np.ndarray,
    challan_id: str,
    vehicle_no: str,
    location: str,
    timestamp: str,
    fine: int,
    offense_label: str,
) -> bytes:
    """Generates a downloadable PNG evidence card combining violator photo and challan details."""
    pil_crop = Image.fromarray(crop_img).resize((320, 320))
    card = Image.new("RGB", (740, 360), color=(255, 255, 255))
    card.paste(pil_crop, (20, 20))

    draw = ImageDraw.Draw(card)
    draw.rectangle([(360, 20), (720, 60)], fill=(180, 0, 0))
    draw.text((378, 34), "OFFICIAL TRAFFIC VIOLATION EVIDENCE", fill=(255, 255, 255))

    details = [
        f"Challan ID    : {challan_id}",
        f"Vehicle Reg.  : {vehicle_no}",
        f"Offense       : Riding Without Helmet",
        f"Category      : {offense_label}",
        f"Act Section   : MV Act Sec 129 / 194D",
        f"Location      : {location[:28]}",
        f"Timestamp     : {timestamp}",
        f"Penalty Due   : INR {fine}/- (UNPAID)",
    ]
    y_offset = 78
    for line in details:
        draw.text((365, y_offset), line, fill=(20, 20, 20))
        y_offset += 32

    buf = io.BytesIO()
    card.save(buf, format="PNG")
    return buf.getvalue()


model_path = find_model_path()
device = get_device()
model = load_model(model_path)

# Sidebar Controls
st.sidebar.header("Traffic Control Room")
camera_id = st.sidebar.text_input("CCTV Camera ID", "CAM-IND-042")
location = st.sidebar.text_input("Junction / Sector Location", "MG Road Crossing, Sector 18")
offense_type = st.sidebar.selectbox(
    "Offense Category",
    ["First-Time Offense (INR 1,000)", "Repeat Offense (INR 2,000 + License Action)"],
)
base_fine = 1000 if "First-Time" in offense_type else 2000
short_category = "First-Time" if "First-Time" in offense_type else "Repeat Offender"
conf_threshold = st.sidebar.slider("AI Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

st.sidebar.divider()
st.sidebar.caption(f"Active Model: `{model_path}` | Compute: `{device.upper()}`")

tab1, tab2 = st.tabs(["Live Violation Detection", "E-Challan Records & Analytics"])

with tab1:
    option = st.radio(
        "Select Surveillance Feed Mode:",
        ["Image Capture Analysis", "CCTV Video Stream Analysis"],
        horizontal=True,
    )

    if option == "Image Capture Analysis":
        uploaded_file = st.file_uploader("Upload Traffic Camera Snapshot", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            img_np = np.array(image)

            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption=f"Raw Surveillance Feed ({camera_id})", use_container_width=True)

            with st.spinner("Analyzing rider helmet compliance..."):
             # Resize large image to prevent Render 512MB RAM crash
             image.thumbnail((800, 800))
             img_np = np.array(image)
             results = predict_fixed(model, img_np, conf=conf_threshold, imgsz=640, device=device, verbose=False)
             
             annotated = results[0].plot()
             annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
             gc.collect()
             
            with col2:
                st.image(annotated_rgb, caption="AI Detection Output", use_container_width=True)

            boxes = results[0].boxes
            violator_crops = []
            with_helmet_count = 0
            without_helmet_count = 0

            for box in boxes:
                cls_id = int(box.cls[0])
                label = results[0].names[cls_id].lower()
                if "no" in label or "without" in label:
                    without_helmet_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crop = img_np[max(0, y1):y2, max(0, x1):x2]
                    if crop.size > 0:
                        violator_crops.append(crop)
                else:
                    with_helmet_count += 1

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Compliant Riders", with_helmet_count)
            m2.metric("Helmet Violations", without_helmet_count)
            m3.metric("Fine Per Violation", f"INR {base_fine}")
            m4.metric("Total Penalty Issued", f"INR {without_helmet_count * base_fine}")

            if without_helmet_count > 0:
                st.error(f"VIOLATION ALERT: {without_helmet_count} rider(s) detected without protective headgear.")

                st.subheader("E-Challan Verification & Issuance")
                v_col1, v_col2 = st.columns(2)
                with v_col1:
                    vehicle_number = st.text_input(
                        "Enter Vehicle Registration Number (ANPR / Manual)", "DL01 AB 1234"
                    ).upper()
                with v_col2:
                    officer_id = st.text_input("Issuing Officer / Operator ID", "TRF-OFF-108")

                ev_col, slip_col = st.columns([1, 2])
                with ev_col:
                    for idx, crop_img in enumerate(violator_crops):
                        st.image(crop_img, caption=f"Evidence Proof #{idx + 1}", width=240)

                with slip_col:
                    challan_id = f"ECH-{datetime.now().strftime('%Y%m')}-{uuid.uuid4().hex[:6].upper()}"
                    now = datetime.now()
                    timestamp = now.strftime("%d-%b-%Y %I:%M:%S %p")
                    due_date = (now + timedelta(days=15)).strftime("%d-%b-%Y")
                    total_fine = without_helmet_count * base_fine
                    remarks = (
                        "3-Month License Disqualification Recommended"
                        if base_fine > 1000
                        else "Standard Statutory Penalty"
                    )

                    receipt_text = f"""============================================================
           DIRECTORATE OF TRAFFIC POLICE - E-CHALLAN
============================================================
Challan Number   : {challan_id}
Vehicle Reg. No. : {vehicle_number}
Date & Time      : {timestamp}
Camera ID        : {camera_id}
Location         : {location}
Issuing Officer  : {officer_id}
------------------------------------------------------------
Violation        : Riding Two-Wheeler Without Helmet
Offense Category : {short_category}
Applicable Law   : Motor Vehicles Act, Sec 129 r/w Sec 194D
Violators Count  : {without_helmet_count}
Penalty Amount   : INR {total_fine}/-
Remarks          : {remarks}
Payment Due Date : {due_date}
Payment Status   : UNPAID
============================================================
Note: Pay online at echallan.parivahan.gov.in within 15 days.
"""
                    st.code(receipt_text, language="text")

                    btn_col1, btn_col2, btn_col3 = st.columns(3)
                    with btn_col1:
                        st.download_button(
                            label="Download Text Receipt",
                            data=receipt_text,
                            file_name=f"{challan_id}.txt",
                            mime="text/plain",
                        )
                    with btn_col2:
                        if violator_crops:
                            card_bytes = generate_evidence_card(
                                violator_crops[0],
                                challan_id,
                                vehicle_number,
                                location,
                                timestamp,
                                total_fine,
                                short_category,
                            )
                            st.download_button(
                                label="Download Evidence Card (PNG)",
                                data=card_bytes,
                                file_name=f"{challan_id}_evidence.png",
                                mime="image/png",
                            )
                    with btn_col3:
                        if st.button("Log & Issue E-Challan"):
                            st.session_state.challan_records.append(
                                {
                                    "Challan ID": challan_id,
                                    "Vehicle No.": vehicle_number,
                                    "Date & Time": timestamp,
                                    "Location": location,
                                    "Camera ID": camera_id,
                                    "Violators": without_helmet_count,
                                    "Fine (INR)": total_fine,
                                    "Due Date": due_date,
                                    "Status": "Unpaid",
                                }
                            )
                            st.success(f"E-Challan {challan_id} officially logged for {vehicle_number}!")

            elif with_helmet_count > 0:
                st.success("Compliance Verified: All detected riders are wearing protective helmets.")
            else:
                st.info("No two-wheeler riders detected in this frame. Try adjusting the confidence threshold.")

    elif option == "CCTV Video Stream Analysis":
        uploaded_video = st.file_uploader("Upload Traffic Surveillance Video", type=["mp4", "mov", "avi"])
        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())

            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()
            alert_box = st.empty()
            violation_frames = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                results = predict_fixed(model, frame, conf=conf_threshold, device=device, verbose=False)
                annotated_frame = results[0].plot()
                annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                stframe.image(annotated_rgb, use_container_width=True)

                labels = [results[0].names[int(c)].lower() for c in results[0].boxes.cls]
                if any("no" in l or "without" in l for l in labels):
                    violation_frames += 1
                    alert_box.error(f"LIVE ALERT: Helmet Violation Detected! (Flagged Frames: {violation_frames})")

            cap.release()
            st.success(f"Surveillance video scan completed. Total violation frames flagged: {violation_frames}")

with tab2:
    st.subheader("Issued E-Challan Database & Enforcement Analytics")
    if st.session_state.challan_records:
        df = pd.DataFrame(st.session_state.challan_records)

        paid_amount = int(df[df["Status"] == "Paid"]["Fine (INR)"].sum())
        unpaid_amount = int(df[df["Status"] == "Unpaid"]["Fine (INR)"].sum())

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Total Challans Issued", len(df))
        a2.metric("Total Violators Flagged", int(df["Violators"].sum()))
        a3.metric("Collected Revenue", f"INR {paid_amount:,}")
        a4.metric("Pending Dues", f"INR {unpaid_amount:,}")

        st.dataframe(df, use_container_width=True)

        st.divider()
        st.subheader("Update Challan Payment Status")
        u_col1, u_col2 = st.columns([2, 1])
        with u_col1:
            selected_challan = st.selectbox("Select Challan ID to Mark as Paid", df["Challan ID"].tolist())
        with u_col2:
            st.write("")
            st.write("")
            if st.button("Mark Selected Challan as Paid"):
                for rec in st.session_state.challan_records:
                    if rec["Challan ID"] == selected_challan:
                        rec["Status"] = "Paid"
                st.rerun()

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Enforcement Report (CSV)",
            data=csv_data,
            file_name="traffic_enforcement_report.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "No challans recorded yet. Scan a traffic snapshot in the 'Live Violation Detection' tab and click 'Log & Issue E-Challan'."
        )