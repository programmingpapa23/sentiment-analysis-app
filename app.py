from flask import Flask, render_template, request, redirect, url_for
import pickle

app = Flask(__name__)

# Load your model files
try:
    model = pickle.load(open('sentiment_model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
except FileNotFoundError:
    print("Error: Model files not found. Run train_model.py first!")

@app.route('/')
def home():
    return render_template('index.html')

# --- THE FIX IS HERE ---
# We added 'GET' to the methods list
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    # If user clicked the button (POST) -> Predict
    if request.method == 'POST':
        try:
            message = request.form['message']
            data = [message]
            vect = vectorizer.transform(data).toarray()
            prediction = model.predict(vect)
            
            # Logic: 1=Positive, 0=Negative
            if prediction[0] == 1:
                result = 'Positive 😊'
            else:
                result = 'Negative 😔'
                
            return render_template('index.html', prediction=result)
        except:
            return redirect(url_for('home'))

    # If user refreshed the page (GET) -> Go Home
    else:
        return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)