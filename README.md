# Day 03 — Customer Churn Predictor 📉

Pandas aur Scikit-learn se telecom customer churn prediction — Logistic Regression (classification).

## Kya karta hai
- 300 telecom customers ka data load karta hai (tenure, monthly charges, contract, internet service, tech support, senior citizen)
- Data ko 80% train / 20% test mein split karta hai (stratified)
- Logistic Regression model train karta hai aur test data par check karta hai
- Accuracy ke saath Precision, Recall aur F1-score bhi batata hai
- Ek naye customer ke churn hone ki probability predict karta hai
- 2 charts banata hai: Confusion Matrix aur Churn Rate by Contract

## Results (tested)
- **Accuracy: 70%** — 60 test customers mein se 42 sahi predict kiye
- **Precision: 0.67 | Recall: 0.71 | F1-score: 0.69**
- **Churn rate: 46.3%** overall — month-to-month contract wale 56% chhodte hain, one-year wale sirf 34%
- **Example:** 6-month, month-to-month, fiber, no tech support, ₹85/month wala customer → **75% churn probability**

## Run karo
```bash
pip install -r requirements.txt
python customer_churn_predictor.py
```

## Output
- `confusion_matrix.png` — test set par sahi/galat predictions
- `churn_by_contract.png` — contract type ke hisaab se churn rate
- `predictions.csv` — test customers ki actual aur predicted churn

## Seekha kya
- Regression se aage: classification — price predict karne ke bajaye yes/no predict karna
- `LogisticRegression` se probability milti hai, sirf 0/1 nahi
- Accuracy akeli kaafi nahi — Precision aur Recall batate hain model churn wale customers ko kitna pakad paata hai
- Confusion Matrix se dikhta hai model kahan galti karta hai
- Business insight: month-to-month customers sabse zyada chhodte hain — retention offers unhi par focus karne chahiye
