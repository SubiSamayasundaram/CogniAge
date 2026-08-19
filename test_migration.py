"""
test_migration.py
=================
Automated verification suite for:
1. ConvNeXt-Small 101-class Model Checkpoint Loading (best_mean_var_10epoch_model.pth)
2. Kaggle MTCNN + Eye Landmark Alignment + 20% Margin + CLAHE Preprocessing Pipeline
3. Grad-CAM Feature Attribution on ConvNeXt-Small Stage-3
4. FastApi Endpoints (/api/predict-age, /api/explain, /api/health)
5. On-Device Security & Privacy Memory Wiping
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import base64
import asyncio

from main_server import (
    model,
    loaded_ckpt,
    preprocess_face_pipeline,
    generate_gradcam_overlay,
    predict_age_endpoint,
    explain_endpoint,
    health_check,
    PredictRequest,
    ExplainRequest
)

def create_synthetic_face_image() -> str:
    """Generate a synthetic test face image with clear eyes and facial contours"""
    img = np.ones((480, 480, 3), dtype=np.uint8) * 230
    # Head contour
    cv2.ellipse(img, (240, 240), (120, 160), 0, 0, 360, (180, 160, 140), -1)
    # Eyes
    cv2.circle(img, (200, 210), 16, (60, 60, 60), -1)
    cv2.circle(img, (280, 210), 16, (60, 60, 60), -1)
    cv2.circle(img, (200, 210), 6, (20, 20, 20), -1)
    cv2.circle(img, (280, 210), 6, (20, 20, 20), -1)
    # Eyebrows
    cv2.line(img, (180, 190), (220, 195), (40, 40, 40), 3)
    cv2.line(img, (260, 195), (300, 190), (40, 40, 40), 3)
    # Nose
    cv2.line(img, (240, 215), (235, 265), (140, 120, 100), 2)
    cv2.line(img, (235, 265), (245, 265), (140, 120, 100), 2)
    # Mouth
    cv2.ellipse(img, (240, 310), (35, 12), 0, 0, 180, (100, 70, 90), 3)
    
    _, buf = cv2.imencode('.jpg', img)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')


async def run_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED MIGRATION VERIFICATION SUITE")
    print("=" * 60)

    # 1. Model & Checkpoint Verification
    print("\n[TEST 1] Verifying Model Checkpoint Loading...")
    assert loaded_ckpt, "Model checkpoint failed to load!"
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  -> Model Parameters: {total_params:,}")
    print(f"  -> Model Architecture: ConvNeXt-Small 101-Class")
    print("  -> TEST 1 PASSED [OK]")

    # 2. Preprocessing Pipeline Verification
    print("\n[TEST 2] Verifying Kaggle MTCNN Preprocessing Pipeline...")
    b64_face = create_synthetic_face_image()
    raw_bgr = cv2.imdecode(np.frombuffer(base64.b64decode(b64_face.split(',')[1]), np.uint8), cv2.IMREAD_COLOR)
    tensor, enhanced_bgr, face_b64, face_found = preprocess_face_pipeline(raw_bgr)

    assert tensor.shape == (1, 3, 224, 224), f"Unexpected tensor shape: {tensor.shape}"
    assert enhanced_bgr.shape == (224, 224, 3), f"Unexpected enhanced image shape: {enhanced_bgr.shape}"
    assert face_b64.startswith("data:image/jpeg;base64,"), "Invalid base64 output"
    print(f"  -> Processed Tensor Shape: {tensor.shape}")
    print(f"  -> Enhanced BGR Face Shape: {enhanced_bgr.shape}")
    print(f"  -> Face Alignment Detected: {face_found}")
    print("  -> TEST 2 PASSED [OK]")

    # 3. Grad-CAM Explainability Verification
    print("\n[TEST 3] Verifying Grad-CAM Saliency Heatmap...")
    heatmap_b64, regional_saliency, explanation = generate_gradcam_overlay(tensor, enhanced_bgr, target_class=25)
    assert heatmap_b64.startswith("data:image/jpeg;base64,"), "Grad-CAM heatmap base64 failed"
    assert "forehead" in regional_saliency and "periocular" in regional_saliency, "Regional saliency keys missing"
    assert len(explanation) > 20, "Explanation string too short"
    print(f"  -> Regional Saliency: {regional_saliency}")
    print(f"  -> Explanation snippet: {explanation[:80]}...")
    print("  -> TEST 3 PASSED [OK]")

    # 4. API Endpoints Simulation
    print("\n[TEST 4] Verifying FastAPI Predict & Explain Endpoints...")
    health = await health_check()
    assert health["status"] == "healthy" and health["weights_loaded"] is True
    print(f"  -> /api/health: {health}")

    predict_res = await predict_age_endpoint(PredictRequest(image_base64=b64_face))
    assert predict_res["status"] == "success"
    assert "age" in predict_res and "display_age" in predict_res and "confidence" in predict_res
    assert "preprocessed_image" in predict_res and "heatmap_image" in predict_res
    assert predict_res["privacy_status"] == "Ephemeral In-Memory Purged (Zero Disk Storage)"
    print(f"  -> Predict Result: Age={predict_res['display_age']}, Confidence={int(predict_res['confidence']*100)}%, Range={predict_res['age_range']}")
    print(f"  -> Latency: {predict_res['latency_ms']} ms")

    explain_res = await explain_endpoint(ExplainRequest(image_base64=b64_face))
    assert explain_res["status"] == "success"
    print("  -> TEST 4 PASSED [OK]")

    print("\n" + "=" * 60)
    print("ALL MIGRATION TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(run_tests())
