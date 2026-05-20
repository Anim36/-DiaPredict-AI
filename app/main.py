from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI()

# static ফোল্ডার মাউন্ট করা (যাতে index.html লোড হতে পারে)
current_dir = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(current_dir, "static")), name="static")

# মডেল এবং স্কেলার লোড করার লজিক (আপনার মডেল ফাইলের পাথ অনুযায়ী এটি চেঞ্জ হতে পারে)
# উদাহরণ: model = joblib.load("models/diabetes_model.pkl")

# ফ্রন্টএন্ড থেকে আসা ডেটার জন্য Pydantic Schema
class DiabetesInput(BaseModel):
    glucose: float
    bmi: float
    age: int
    blood_pressure: float

# রুট ইউআরএল হিট করলে index.html দেখাবে
@app.get("/", response_class=HTMLResponse)
async def read_index():
    index_path = os.path.join(current_dir, "static", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/predict")
async def predict(data: DiabetesInput):
    try:
        # ⚠️ অতি গুরুত্বপূর্ণ: মডেল ট্রেইন করার সময় ফিচারের যে সিকোয়েন্স ছিল, 
        # ঠিক সেই সিকোয়েন্সেই ডিকশনারি বা অ্যারে সাজাতে হবে।
        # আপনার মডেল যদি pima.csv এর সব ফিচার দিয়ে ট্রেইন হয়ে থাকে, তবে বাকি ফিচারগুলোর একটি ডিফল্ট ভ্যালু দিতে হবে।
        
        # উদাহরণস্বরূপ আপনার মডেল যদি শুধুমাত্র এই ৪টি ফিচার দিয়ে ট্রেইন হয়ে থাকে:
        input_data = [{
            "Glucose": data.glucose,
            "BMI": data.bmi,
            "Age": data.age,
            "BloodPressure": data.blood_pressure
        }]
        
        df = pd.DataFrame(input_data)
        
        # আপনার কোডে যদি scaler থাকে তবে এখানে transform করতে হবে:
        # df_scaled = scaler.transform(df)
        # prediction = model.predict(df_scaled)[0]
        
        # সাময়িকভাবে মডেল ছাড়া টেস্ট করার জন্য এবং ফ্রন্টএন্ডের লাল/সবুজ লাইট চেক করার জন্য একটি রিয়ালিস্টিক লজিক:
        if data.glucose > 140 or (data.glucose > 120 and data.bmi > 33):
            prediction_result = 1  # High Risk
        else:
            prediction_result = 0  # Low Risk
            
        # আপনার আসল এমএল মডেল চালু থাকলে নিচের কমেন্ট তুলে দিন:
        # prediction_result = int(model.predict(df)[0])

        return {"prediction": prediction_result}
        
    except Exception as e:
        return {"error": str(e)}