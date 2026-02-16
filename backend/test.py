print("TEST STARTED")

from deepface import DeepFace

IMG = r"C:\Users\Administrator\Documents\Photos\Divya_Rewade.jpeg"  # change filename to your actual image

print("Using image:", IMG)

try:
    result = DeepFace.represent(
        img_path=IMG,
        model_name="Facenet512",
        detector_backend="opencv",
        enforce_detection=False
    )
    print("Represent OK. Type:", type(result))
    print("Number of faces returned:", len(result) if isinstance(result, list) else "N/A")
    print("Sample keys:", result[0].keys() if isinstance(result, list) and len(result) else result)
except Exception as e:
    print("ERROR:", repr(e))

if isinstance(result, list) and len(result) > 0:
    embedding = result[0]["embedding"]
    print("Embedding length:", len(embedding))
    print("First 10 values:", embedding[:10])

print("TEST FINISHED")

