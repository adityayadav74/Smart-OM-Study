"""Local-only Gradio web demo for the supplied OralCancer model checkpoint."""
from pathlib import Path
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from oral_open_set_pipeline import load_demo, demo_predict_image

ROOT = Path(__file__).resolve().parent
BUNDLE = load_demo(ROOT / "smart_four_class", device="cpu")

def analyze(image):
    if image is None:
        return {}, "Please upload an oral image to analyze."
    try:
        return demo_predict_image(image, BUNDLE)
    except Exception as exc:
        return {}, "Could not analyze this image. Please upload a valid JPG or PNG file. (" + type(exc).__name__ + ")"

with gr.Blocks(title="OralCancer — Research Demo") as demo:
    gr.Markdown("# OralCancer — AI Research Demo")
    gr.Markdown("Upload an oral photograph to explore the model's four-class classification scores and its experimental unknown-case flag. **For academic demonstration only; not a diagnosis or medical advice.**")
    with gr.Row():
        with gr.Column():
            oral_image = gr.Image(type="pil", label="Upload oral photograph (JPG/PNG)", sources=["upload"])
            analyze_button = gr.Button("Analyze Image", variant="primary")
        with gr.Column():
            class_scores = gr.Label(label="Known-class scores", num_top_classes=4)
            flag = gr.Markdown()
    analyze_button.click(analyze, inputs=[oral_image], outputs=[class_scores, flag])
    oral_image.clear(lambda: ({}, ""), outputs=[class_scores, flag])
    gr.Markdown("**Important:** The UNKNOWN/UNCERTAIN flag has not been validated on unseen clinical diagnoses. A model-assigned Normal result does not rule out disease. Use only authorized sample images; do not use this system for healthcare decisions.")

if __name__ == "__main__":
    print("Opening local demo at http://127.0.0.1:7860", flush=True)
    print("Keep this terminal window open; press Ctrl+C to stop.", flush=True)
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False,
                inbrowser=True, show_error=True, prevent_thread_lock=False)
