import streamlit as st
from PIL import Image
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="Image Recognition",
    page_icon="🖼️",
    layout="centered"
)

# Application title
st.title("🖼️ Image Recognition System")
st.write("Upload an image to recognize objects using AI.")

# Load pretrained model
@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="google/vit-base-patch16-224"
    )

# Load classifier
classifier = load_model()

# Upload image
uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Recognition button
    if st.button("Recognize Image"):

        with st.spinner("Processing image..."):

            results = classifier(image)

        # Display results
        st.subheader("Recognition Results")

        for result in results[:5]:
            label = result["label"]
            confidence = result["score"] * 100

            st.write(f"**{label}**")
            st.progress(float(result["score"]))
            st.write(f"Confidence: {confidence:.2f}%")

        st.success("Image recognition completed!")

else:
    st.info("Please upload an image.")

# Footer
st.markdown("---")
st.caption("Developed using Python, Streamlit and Hugging Face.")
