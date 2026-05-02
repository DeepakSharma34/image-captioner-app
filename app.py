import streamlit as st
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# 1. Page Configuration
st.set_page_config(
    page_title="AI Image Captioner",
    page_icon="📸",
    layout="centered"
)

# 2. Optimized Model Loader (Hugging Face Version)
@st.cache_resource
def load_blip_model():
    # This links directly to the model you just uploaded to Hugging Face
    model_id = "deepaksharma7532/my-blip-captioner" 
    
    # Downloads and loads the model into the server's memory
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    processor = BlipProcessor.from_pretrained(model_id)
    
    # Automatically uses CPU for Streamlit Cloud (safe and stable)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    return model, processor, device

# Initialize the model
model, processor, device = load_blip_model()

# 3. User Interface (The Front-end)
st.title("📸 AI Image Caption Generator")
st.markdown("""
    Upload any image, and my fine-tuned **BLIP model** will describe it!
    *Note: The first generation may take a moment while the model loads.*
""")

# File Uploader component
uploaded_file = st.file_uploader("Choose a picture (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and display the image the user uploaded
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # 4. Generate Button and AI Logic
    if st.button('✨ Generate Caption'):
        with st.spinner('AI is analyzing the image...'):
            try:
                # Prepare the image for the AI
                inputs = processor(images=image, return_tensors="pt").to(device)
                
                # Use Beam Search for high-quality captions
                outputs = model.generate(
                    **inputs, 
                    num_beams=5, 
                    max_length=50, 
                    no_repeat_ngram_size=2
                )
                
                # Convert AI tokens into human-readable text
                caption = processor.decode(outputs[0], skip_special_tokens=True)
                
                # Show the final result in a nice box
                st.subheader("AI Prediction:")
                st.success(caption)
                
            except Exception as e:
                st.error(f"Error: {e}")

else:
    st.info("Please upload an image to start.")

# 5. Bottom Footer
st.divider()
st.caption("Model hosted on Hugging Face | App deployed via Streamlit Cloud")