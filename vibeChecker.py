import streamlit as st
from transformers import pipeline

#title creates Big header for the app
st.title("The vibe Checker")
#Streamlit tool that show text,df and markdown
st.write("Enter any text below, and I will use AI to tell you if its  **Positive** or **Negative**.")

#Button click will load AI Model. but if we load everytime button clicks uses time and memory and app will run very slowly. To solve this, we use special decorator
#@st.cache_resource -runs the function once to load the model and keep it in memory. The model only reloads if app restarts
@st.cache_resource
def load_model():
    #pipeline(“sentiment-analysis”) function downloads a model called distilbert-base-uncased-finetuned-sst-2-english,which is light weight(260MB),accurate and runs on CPU (dont need GPU)
    return pipeline("sentiment-analysis")

#Load the model instantly
with st.spinner("Loading AI Brain..."):
    classifier = load_model()

#UI Users to interact with the model, with text area for input
user_text = st.text_area("What's on your mind?", placeholder ="Type something like:'I love coding with Python!,yet dont like typing'")

#Connect input to the model and add a button to start analysis
if st.button("Analyze Vibe"):
    if user_text.strip(): #check text is not empty
        #Pass text to model
        result = classifier(user_text)

        #The model returns a list like [{'label':'POSITIVE','score':0.99}]
        label = result[0]['label']
        score = result[0]['score']

        #Display the result
        if label == "POSITIVE":
            st.success(f"**Positive Vibe Detected!** (Confidence:{score: .2f})")
            st.balloons() #for fun animation
        else:
            st.error(f"**Negative Vibe Detected.**(Confidence:{score:.2f})")
    else:
        st.warning("Please enter some text first!")
    
