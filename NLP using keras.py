import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
vocab_size = 10000   # top 10,000 words
max_len = 200  
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

X_train = pad_sequences(X_train, maxlen=max_len)
X_test = pad_sequences(X_test, maxlen=max_len)
model = Sequential([
    Embedding(vocab_size, 128, input_length=max_len),
    LSTM(64),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)
word_index = imdb.get_word_index()

def encode_review(text):
    encoded = []
    for word in text.lower().split():
        encoded.append(word_index.get(word, 2))
    return pad_sequences([encoded], maxlen=max_len)
review = "The movie was emotional and beautifully directed"
encoded_review = encode_review(review)

prediction = model.predict(encoded_review)

if prediction > 0.5:
    print("Positive Sentiment")
else:
    print("Negative Sentiment")
 
 