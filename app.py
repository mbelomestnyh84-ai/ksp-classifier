from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Загрузка моделей
try:
    model = joblib.load('best_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    encoder = joblib.load('label_encoder.pkl')
    worktype_dict = joblib.load('description_to_worktype.pkl')
    print("✅ Модели загружены")
except Exception as e:
    print(f"❌ Ошибка загрузки: {e}")
    model = vectorizer = encoder = worktype_dict = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Модель не загружена'}), 500
    
    try:
        data = request.json
        name_op = data.get('name_op', '').strip()
        unit = data.get('unit', '').strip()
        
        if not name_op or not unit:
            return jsonify({'error': 'Укажите название и единицы измерения'}), 400
        
        # Предсказание
        input_text = f"{name_op} {unit}"
        features = vectorizer.transform([input_text])
        pred_code = model.predict(features)[0]
        prediction = encoder.inverse_transform([pred_code])[0]
        work_type = worktype_dict.get(prediction, "Не найдено")
        
        # Уверенность
        confidence = None
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(features)[0]
            confidence = float(probs[pred_code])
        
        return jsonify({
            'prediction': prediction,
            'work_type': work_type,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_form', methods=['POST'])
def predict_form():
    if not model:
        return "Модель не загружена", 500
    
    try:
        name_op = request.form.get('name_op', '').strip()
        unit = request.form.get('unit', '').strip()
        
        if not name_op or not unit:
            return render_template('index.html', error='Заполните все поля')
        
        # Предсказание
        input_text = f"{name_op} {unit}"
        features = vectorizer.transform([input_text])
        pred_code = model.predict(features)[0]
        prediction = encoder.inverse_transform([pred_code])[0]
        work_type = worktype_dict.get(prediction, "Не найдено")
        
        # Уверенность
        confidence = None
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(features)[0]
            confidence = float(probs[pred_code])
        
        return render_template('index.html',
                             prediction=prediction,
                             work_type=work_type,
                             confidence=confidence,
                             name_op=name_op,
                             unit=unit)
        
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
