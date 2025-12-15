from fastapi import FastAPI
from deepface import DeepFace
import base64, tempfile, cv2, numpy as np

app = FastAPI()

def base64_to_image(data):
    data = data.split(",")[-1]
    img = base64.b64decode(data)
    np_arr = np.frombuffer(img, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
@app.get("/")
def root():
    return {"status": "DeepFace running"}
    
@app.post("/verify")
def verify(payload: dict):
    img1 = base64_to_image(payload["img1"])
    img2 = base64_to_image(payload["img2"])
    
    f1 = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    f2 = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    
    cv2.imwrite(f1.name, img1)
    cv2.imwrite(f2.name, img2)
    
    result = DeepFace.verify(
        img1_path=f1.name,
        img2_path=f2.name,
        model_name="ArcFace",
        detector_backend="retinaface",
        enforce_detection=False
    )
    
    return result