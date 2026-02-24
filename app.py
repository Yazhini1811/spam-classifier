import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.title("📩 Spam Message Classifier")

st.write("Enter a message to check whether it is Spam or Not Spam.")

# Dataset
data = {
    "message": [
        "Congratulations! You won a lottery",
        "Call me when you are free",
        "Free entry in a contest",
        "Let us meet tomorrow",
        "Win cash prizes now",
        "Are you coming to class?"
    ],
    "label": ["spam", "ham", "spam", "ham", "spam", "ham"]
}

df = pd.DataFrame(data)

df["label_num"] = df.label.map({"ham": 0, "spam": 1})

X = df["message"]
y = df["label_num"]

# Vectorization
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Model
model = MultinomialNB()
model.fit(X_vectorized, y)

# User Input
message = st.text_input("Enter your message")

if st.button("Check Message"):

    test = vectorizer.transform([message])
    prediction = model.predict(test)

    if prediction[0] == 1:
        st.error("🚨 This is a SPAM message")
    else:
        st.success("✅ This is NOT a spam message")

# Show Dataset
st.subheader("Training Dataset")
st.dataframe(df)
