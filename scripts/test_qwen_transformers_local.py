from gradio_client import Client, handle_file

client = Client("https://36e1aa563deee6cd16.gradio.live")

result = client.predict(
    handle_file(r"C:\Users\hamza\Desktop\cadastria\outputs\ocr_debug\right_02_none_vlm_crop.png"),
    api_name="/predict",
)

print(result)